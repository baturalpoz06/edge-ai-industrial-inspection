"""One inspection worker with cooperative replay and bounded result history."""

from collections import OrderedDict, deque
import copy
from datetime import UTC, datetime
import hashlib
import io
import math
import secrets
import statistics
import threading
import time


class ControlError(ValueError):
    def __init__(self, message, status=409):
        super().__init__(message)
        self.status = status


def service_factory(category, *, diagnostics=False):
    from dashboard.runtime import DashboardRuntime
    return DashboardRuntime(category, diagnostics=diagnostics)


def check_fps(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not .1 <= value <= 30:
        raise ControlError('Requested FPS must be finite and within 0.1..30', 400)
    return float(value)


def timing_summary(values):
    if not values:
        return {'count': 0, 'median_ms': None, 'p95_ms': None}
    ordered = sorted(values)
    index = .95 * (len(ordered) - 1)
    lower, upper = math.floor(index), math.ceil(index)
    p95 = ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])
    return {'count': len(ordered), 'median_ms': statistics.median(ordered), 'p95_ms': p95}


class Controller:
    def __init__(self, catalog, factory=service_factory, warmup=10, lease=60., clock=time.monotonic):
        if not 0 <= warmup <= 20 or not .05 <= lease <= 300:
            raise ValueError('Invalid worker limits')
        self.catalog = catalog
        self.factory = factory
        self.warmup = warmup
        self.lease = lease
        self.clock = clock
        self.cv = threading.Condition()
        self.server_id = secrets.token_hex(16)
        self.sid = None
        self.state = 'IDLE'
        self.pending = None
        self.shutdown = False
        self.last_seen = clock()
        self.cache = OrderedDict()
        self.native_lock = threading.Lock()
        self.history = deque(maxlen=60)
        self._reset()
        self.category, self.source, self.fps = 'bottle', 'demo', 5.

        self.thread = threading.Thread(target=self._worker, name='dashboard-inference', daemon=False)
        self.thread.start()

    def _reset(self):
        self.in_flight = False
        self.operation = self.error = self.reason = self.identity = self.latest = None
        self.count = self.total = self.warmups = 0
        self.init_ms = self.first_ms = self.started = self.ended = self.cleanup = None
        self.step_pending = self.diagnostics = self.evaluation = self.single = False
        self.cache.clear()
        self.history.clear()

    def touch(self):
        with self.cv:
            self.last_seen = self.clock()
            self.cv.notify_all()

    def _guard(self, sid):
        if self.shutdown:
            raise ControlError('Server is shutting down', 503)
        if sid != self.sid:
            raise ControlError('Stale session. Refresh current status.')

    def _guard_start(self, sid):
        self._guard(sid)
        if self.pending is not None or self.state not in ('IDLE', 'STOPPED', 'ERROR'):
            raise ControlError('Stop the current inspection and wait for resource release.')

    def _begin(self, sid, category, source, paths, fps, *, paused=False, single=False,
               evaluation=False, diagnostics=False, upload=None):
        self._guard_start(sid)
        self._reset()
        self.last_seen = self.clock()
        self.sid = secrets.token_hex(16)
        self.category, self.source, self.fps = category, source, fps
        self.single, self.evaluation, self.diagnostics = single, evaluation, diagnostics
        self.state = 'LOADING'
        self.total = len(paths)
        self.pending = {'category': category, 'paths': paths, 'paused': paused, 'upload': upload}
        self.cv.notify_all()
        return self._snapshot()

    def upload(self, sid, category, payload, diagnostics):
        from inspection.service import decode
        from PIL.Image import DecompressionBombError

        try:
            self.catalog.frames(category, 'test')
        except ValueError as error:
            raise ControlError(str(error), 400) from error
        with self.cv:
            self._guard_start(sid)
        start = time.perf_counter()
        try:
            rgb = decode(io.BytesIO(payload))
        except (OSError, ValueError, DecompressionBombError) as error:
            raise ControlError('Cannot decode image. Use PNG, JPEG, BMP or TIFF up to 16 megapixels.', 400) from error
        decoded_ms = (time.perf_counter() - start) * 1000
        row = {'name': 'Local image', 'sha256': hashlib.sha256(payload).hexdigest()}
        with self.cv:
            return self._begin(sid, category, 'upload', [row], self.fps, single=True,
                               diagnostics=diagnostics, upload=(rgb, decoded_ms, payload))

    def command(self, data):
        if not isinstance(data, dict) or 'session_id' not in data:
            raise ControlError('Invalid control schema', 400)
        action = data.get('action')
        sid = data['session_id']
        if action in ('start', 'inspect'):
            single = action == 'inspect'
            allowed = {'action', 'session_id', 'category', 'source', 'evaluation', 'diagnostics'}
            allowed.update(('sample',) if single else ('fps', 'paused'))
            if set(data) - allowed:
                raise ControlError('Unexpected control fields', 400)
            category, source = data.get('category', 'bottle'), data.get('source', 'demo')
            if not isinstance(category, str) or not isinstance(source, str):
                raise ControlError('Invalid source/category', 400)
            flags = {name: data.get(name, False) for name in ('evaluation', 'diagnostics', 'paused')}
            if any(type(value) is not bool for value in flags.values()):
                raise ControlError('Evaluation, diagnostics and paused must be boolean', 400)
            try:
                paths = self.catalog.frames(category, source)
            except ValueError as error:
                raise ControlError(str(error), 400) from error
            if single:
                index = data.get('sample')
                if type(index) is not int or not 0 <= index < len(paths):
                    raise ControlError('Choose an approved sample', 400)
                paths = [paths[index]]
            fps = check_fps(data.get('fps', 5.))
            with self.cv:
                return self._begin(sid, category, source, paths, fps, single=single, **flags)

        if action not in ('pause', 'resume', 'step', 'stop', 'rate'):
            raise ControlError('Unknown control action', 400)
        allowed = {'action', 'session_id', 'fps'} if action == 'rate' else {'action', 'session_id'}
        if set(data) - allowed:
            raise ControlError('Unexpected control fields', 400)
        with self.cv:
            self._guard(sid)
            self.last_seen = self.clock()
            if action == 'stop':
                if self.pending is not None:
                    self.state = 'STOPPING'
                    self.reason = 'User requested stop'
            elif self.single:
                raise ControlError('This control is available during replay')
            elif action == 'pause':
                if self.state != 'RUNNING':
                    raise ControlError('Pause requires RUNNING')
                self.state, self.step_pending = 'PAUSED', False
            elif action == 'resume':
                if self.state != 'PAUSED':
                    raise ControlError('Resume requires PAUSED')
                self.state, self.step_pending = 'RUNNING', False
            elif action == 'step':
                if self.state not in ('RUNNING', 'PAUSED') or self.in_flight or self.step_pending:
                    raise ControlError('A loaded replay must be ready for a frame')
                self.state, self.step_pending = 'PAUSED', True
            elif action == 'rate':
                self.fps = check_fps(data.get('fps'))
            self.cv.notify_all()
            return self._snapshot()

    def _snapshot(self):
        now = self.ended if self.ended is not None else self.clock()
        duration = max(0., now - self.started) if self.started is not None else None
        inspection = [r['timing']['frame_processing_ms'] for r in self.history]
        work = [r['timing']['dashboard_work_ms'] for r in self.history]
        active_ms = sum(work)
        return {
            'server_id': self.server_id, 'session_id': self.sid, 'state': self.state,
            'in_flight': self.in_flight, 'operation': self.operation,
            'can_start': self.pending is None and not self.shutdown,
            'category': self.category, 'source': self.source, 'requested_fps': self.fps,
            'single': self.single, 'evaluation': self.evaluation, 'diagnostics': self.diagnostics,
            'frames': self.count, 'total_frames': self.total, 'error': self.error, 'reason': self.reason,
            'model_initialization_ms': self.init_ms, 'identity': copy.deepcopy(self.identity),
            'first_frame_processing_ms': self.first_ms, 'warmup_calls': self.warmups,
            'warmup_target': 0 if self.single else self.warmup,
            'rolling_inspection': timing_summary(inspection),
            'processing_fps': 1000 * len(work) / active_ms if active_ms else None,
            'observed_replay_fps': self.count / duration if not self.single and duration else None,
            'replay_elapsed_seconds': None if self.single else duration,
            'latest': copy.deepcopy(self.latest), 'history': copy.deepcopy(list(self.history)),
            'cleanup': copy.deepcopy(self.cleanup),
            'limits': {'frame_cache': 3, 'history': 60, 'paths': 1000, 'client_lease_seconds': self.lease},
        }

    def snapshot(self):
        with self.cv:
            return self._snapshot()

    def asset(self, sid, sequence, name):
        with self.cv:
            if sid != self.sid:
                raise ControlError('Stale image session', 409)
            if sequence not in self.cache:
                raise ControlError('Frame expired. Request current status.', 410)
            assets = self.cache[sequence]
            if name != 'source-rgb.png':
                if name.startswith('_') or name not in assets:
                    raise ControlError('Unknown frame asset', 404)
                return assets[name]
            category, row, payload = assets['_native']
        return self._native_asset(category, row, payload)

    def _native_asset(self, category, row, payload):
        from dashboard.render import png
        from inspection.service import decode

        if not self.native_lock.acquire(blocking=False):
            raise ControlError('Another source image is being prepared. Try again.', 503)
        try:
            source = self.catalog.checked_path(row, category) if payload is None else io.BytesIO(payload)
            return png(decode(source)[..., ::-1])
        except (OSError, ValueError) as error:
            raise ControlError('Original source image unavailable.', 410) from error
        finally:
            self.native_lock.release()

    def _worker(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.pending is not None or self.shutdown)
                if self.shutdown:
                    return
                work = self.pending
            self._session(work)

    def _next(self, last_start, remaining, has_rgb):
        with self.cv:
            while True:
                if self.shutdown or self.state == 'STOPPING' or self.count >= self.total:
                    return None
                if self.clock() - self.last_seen > self.lease:
                    self.state = 'STOPPING'
                    self.reason = 'Browser lease expired. Replay stopped.'
                    return None
                if self.state == 'PAUSED' and not self.step_pending:
                    self.cv.wait(.1)
                    continue
                warm = remaining > 0 and has_rgb and self.state == 'RUNNING'
                delay = last_start + 1 / self.fps - self.clock() if last_start is not None else 0.
                if not warm and self.state == 'RUNNING' and delay > 0:
                    self.cv.wait(min(delay, .1))
                    continue
                self.in_flight = True
                self.operation = 'warmup' if warm else 'frame'
                self.step_pending = False
                return warm, self.count, self.sid, self.clock()

    def _inspect(self, work, service, identity, row, index, sid, remaining):
        from dashboard.render import encode_frame, evaluate_masks
        from inspection.service import decode

        start = time.perf_counter()
        if work['upload'] is None:
            path = self.catalog.checked_path(row, work['category'])
            admitted = time.perf_counter()
            rgb = decode(path)
            decode_ms = (time.perf_counter() - admitted) * 1000
        else:
            rgb, decode_ms, _ = work['upload']
            admitted = start
        inference_start = time.perf_counter()
        result = service.predict(rgb)
        processed = time.perf_counter()
        gt = None
        gt_status = None
        annotation_start = time.perf_counter()
        if self.evaluation:
            try:
                gt = self.catalog.ground_truth(row, work['category'])
                gt_status = 'AVAILABLE' if gt is not None else 'NO_DEFECT_ANNOTATION'
            except (OSError, ValueError):
                gt_status = 'UNAVAILABLE'
        evaluation = evaluate_masks(gt, result['mask']) if gt is not None else None
        render_start = time.perf_counter()
        assets = encode_frame(rgb, result, identity, ground_truth=gt)
        encoded = time.perf_counter()
        hashes = {key: hashlib.sha256(value).hexdigest() for key, value in assets.items()}
        hashed = time.perf_counter()
        assets['_native'] = (work['category'], row, work['upload'][2] if work['upload'] else None)
        thresholds = identity.get('thresholds', {})
        runtime_ms = (processed - inference_start) * 1000
        pixel_count = int(result['mask'].sum())
        timing = {
            **result['timing'], 'decode_ms': decode_ms,
            'runtime_call_ms': runtime_ms, 'frame_processing_ms': decode_ms + runtime_ms,
            'render_encode_ms': (encoded - render_start) * 1000,
            'annotation_ms': (render_start - annotation_start) * 1000,
            'asset_hash_ms': (hashed - encoded) * 1000,
            'admission_ms': (admitted - start) * 1000,
            'dashboard_work_ms': (hashed - start) * 1000 + (decode_ms if work['upload'] is not None else 0.),
        }
        record = {
            'sequence': index + 1, 'session_id': sid, 'category': work['category'],
            'image_id': row['name'], 'input_sha256': row['sha256'],
            'timestamp_utc': datetime.now(UTC).isoformat(),
            'backend': identity.get('backend'), 'score': result['score'], 'decision': result['decision'],
            'image_threshold': result.get('image_threshold', thresholds.get('image')),
            'pixel_threshold': result.get('pixel_threshold', thresholds.get('pixel')),
            'localized_pixels': pixel_count, 'area_percent': 100 * pixel_count / result['mask'].size,
            'timing': timing, 'memory': result.get('memory'), 'quality': result.get('quality'),
            'ground_truth': gt_status, 'evaluation': evaluation,
            'source_width': rgb.shape[1], 'source_height': rgb.shape[0],
            'phase': 'first_frame' if index == 0 else ('warmed' if remaining == 0 else 'before_warmup_complete'),
            'asset_sha256': hashes,
        }
        return rgb, record, assets

    def _session(self, work):
        service = last_rgb = last_start = None
        remaining = 0 if self.single else self.warmup
        try:
            with self.cv:
                if self.shutdown or self.state == 'STOPPING':
                    return
            start = time.perf_counter()
            service = (self.factory(work['category'], diagnostics=True) if self.diagnostics
                       else self.factory(work['category']))
            identity = dict(service.identity)
            if identity['category'] != work['category']:
                raise RuntimeError('Service category identity mismatch')
            project = getattr(self.catalog, 'project', None)
            if project and (identity.get('backend') != project['backend'] or identity.get('memory_bank_sha256')
                            != self.catalog.categories[work['category']]['memory_bank_sha256']):
                raise RuntimeError('Service backend or memory bank identity mismatch')
            with self.cv:
                self.identity = identity
                self.init_ms = (time.perf_counter() - start) * 1000
                self.started = self.clock()
                if self.state != 'STOPPING':
                    self.state = 'PAUSED' if work['paused'] else 'RUNNING'
                self.cv.notify_all()

            while (job := self._next(last_start, remaining, last_rgb is not None)) is not None:
                warm, index, sid, frame_start = job
                if warm:
                    service.predict(last_rgb)
                    with self.cv:
                        self.warmups += 1
                        remaining -= 1
                        self.in_flight, self.operation = False, None
                        self.cv.notify_all()
                    continue
                row = work['paths'][index]
                last_rgb, record, assets = self._inspect(work, service, identity, row, index, sid, remaining)
                with self.cv:
                    if self.sid == sid and self.state != 'STOPPING' and not self.shutdown:
                        self.count += 1
                        self.latest = record
                        self.history.append(record)
                        self.cache[index + 1] = assets
                        while len(self.cache) > 3:
                            self.cache.popitem(last=False)
                        if self.first_ms is None:
                            self.first_ms = record['timing']['frame_processing_ms']
                    self.in_flight, self.operation = False, None
                    last_start = frame_start
                    self.cv.notify_all()
        except Exception as error:
            with self.cv:
                self.state = 'ERROR'
                self.error = f'{type(error).__name__}: {error}'[:1000]
                self.cv.notify_all()
        finally:
            cleanup = {'ok': True, 'model_released': True}
            ended = self.clock()
            if service is not None:
                try:
                    cleanup = service.close()
                except Exception as error:
                    cleanup = {'ok': False, 'error': str(error)}
            with self.cv:
                self.cleanup = cleanup
                if not cleanup.get('ok', False):
                    self.state = 'ERROR'
                    self.error = (self.error or '') + ' Cleanup failed: ' + cleanup.get('error', 'unknown')
                elif self.state != 'ERROR':
                    self.state = 'STOPPED'
                self.in_flight, self.operation, self.pending = False, None, None
                self.ended = ended
                self.cv.notify_all()

    def close(self):
        with self.cv:
            self.shutdown = True
            if self.pending is not None:
                self.state = 'STOPPING'
            self.cv.notify_all()
        self.thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
