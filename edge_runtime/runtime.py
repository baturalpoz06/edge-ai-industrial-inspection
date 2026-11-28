"""Headless single-frame inspection with explicit CUDA backend selection."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image

from baseline.data import preprocess
from dashboard.lease import BackendLease
from high_resolution_patchcore.protocol import CARDINALITY, CATEGORIES, ROOT as TASK015
from high_resolution_patchcore.runtime import SOURCE, configure_cuda, pc, torch
from inspection.artifacts import BACKBONE_METADATA_PATH, category_entry, load_manifest, verify_file
from inspection.service import decode, validate_rgb
from quality_supervisor.corruption import prepare512
from quality_supervisor.protocol import read
from quality_supervisor.quality import measure_selected, risks

from edge_runtime import DEFAULT_BACKEND


REFERENCE = 'pytorch-cuda-reference'
COMMON = 'pytorch-cuda-common'
CACHED = 'pytorch-cuda-cached-norms'
CHANNELS = 'pytorch-cuda-channels-last'
AMP = 'pytorch-cuda-backbone-fp16'
BACKENDS = (REFERENCE, COMMON, CACHED, CHANNELS, AMP)
# Historical research location of the backbone; operational inspection reads
# the configured artifact bundle instead (inspection.artifacts).
CHECKPOINT = SOURCE / 'weights/wide_resnet50_2-95faca4d.pth'
CHECKPOINT_SHA256 = '95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8'
SIZE = 512
GRID = 256
CHUNK_SIZE = 1024
DEVICE = 'cuda:0'
LAYERS = ('layer2', 'layer3')


class RuntimeInitializationError(RuntimeError):
    """The selected backend could not initialize."""


@dataclass(frozen=True)
class RuntimeIdentity:
    backend: str
    category: str
    device: str
    backbone_precision: str
    scoring_precision: str
    model: str
    model_sha256: str
    memory_bank_sha256: str


@dataclass(frozen=True)
class Inspection:
    identity: RuntimeIdentity
    anomaly_score: float
    image_threshold: float
    pixel_threshold: float
    image_decision: str
    score_map: np.ndarray
    binary_mask: np.ndarray
    timing_ms: dict
    quality: dict | None

    def as_dict(self):
        """Serialize scalars; the common-grid arrays are available on the result."""
        return {
            'schema_version': 1,
            **vars(self.identity),
            'anomaly_score': self.anomaly_score,
            'image_threshold': self.image_threshold,
            'pixel_threshold': self.pixel_threshold,
            'image_decision': self.image_decision,
            'score_map_shape': list(self.score_map.shape),
            'binary_mask_pixels': int(np.count_nonzero(self.binary_mask)),
            'quality': self.quality,
            'timing_ms': self.timing_ms,
        }


def now_ms():
    return time.perf_counter() * 1000


def classify(score, grid, thresholds):
    if (grid.shape != (GRID, GRID) or grid.dtype != np.float32
            or not np.isfinite(grid).all() or not np.isfinite(score)):
        raise ValueError('Malformed or nonfinite PatchCore prediction')
    return ('ANOMALY' if score > thresholds['image'] else 'NORMAL',
            grid > thresholds['common'])


def quality_diagnostic(frame, profile, threshold):
    try:
        values = measure_selected(prepare512(frame), profile, prepared=True)
        score, directions = risks(values, profile)
    except (FloatingPointError, ValueError):
        return {'status': 'INVALID', 'threshold': threshold,
                'reason_codes': ['QUALITY_MEASUREMENT_INVALID']}
    return {
        'status': 'WOULD_REJECT' if score > threshold else 'WOULD_ACCEPT',
        'score': score, 'threshold': threshold, 'measurements': values,
        'directional_risks': directions,
        'reason_codes': sorted(name for name, value in directions.items() if value > threshold),
    }


def cached_search(embedding, bank, norms):
    """Full-bank search in the frozen query chunks and FP32 operation order."""
    values, indices = [], []
    for part in embedding.split(CHUNK_SIZE):
        x_norm = part.pow(2).sum(dim=-1, keepdim=True)
        distance = torch.matmul(part, bank.transpose(-2, -1))
        distance.mul_(-2)
        distance.add_(x_norm)
        distance.add_(norms.transpose(-2, -1))
        # The clamp handles cancellation. Ranking after sqrt retains rounded
        # ties and torch.min's first-index rule, including at exact zero.
        scores, locations = distance.clamp_min_(0).sqrt_().min(1)
        values.append(scores)
        indices.append(locations)
        del distance
    return torch.cat(values), torch.cat(indices)


class CudaTimings:
    def __init__(self):
        first = torch.cuda.Event(enable_timing=True)
        first.record()
        self.events = [(None, first)]

    def mark(self, name):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((name, event))

    def elapsed(self):
        return {name: before.elapsed_time(after)
                for (_, before), (name, after) in zip(self.events, self.events[1:])}


class PatchCoreRuntime:
    """One category, one caller at a time, with a resident immutable memory bank."""

    def __init__(self, category, backend, *, diagnostics=False):
        if category not in CATEGORIES:
            raise ValueError(f'Unknown category: {category}')
        if backend not in BACKENDS:
            raise ValueError(f'Unknown runtime backend: {backend}')
        self._lock = threading.Lock()
        self._hook = None
        self._model = None
        self._norms = None
        self._grid = None
        start = now_ms()
        bundle = load_manifest()
        root = Path(bundle['_root'])
        entry = category_entry(bundle, category)
        case = entry['config']
        if (case['image_size'], case['device'], case['precision'], tuple(case['layers']),
            case['backbone'], case['num_neighbors'], case['batch_size']) != (
                SIZE, DEVICE, 'float32', LAYERS, 'wide_resnet50_2', 9, 1):
            raise ValueError('Unexpected frozen PatchCore configuration')
        weight_info = read(root / BACKBONE_METADATA_PATH)
        if weight_info['sha256'] != CHECKPOINT_SHA256:
            raise ValueError('Unexpected frozen backbone identity')
        thresholds = {k: entry['thresholds'][k] for k in ('image', 'common')}
        if any(not np.isfinite(thresholds[k]) for k in ('image', 'common')):
            raise ValueError('Invalid frozen thresholds')
        self._thresholds = thresholds
        files_checked = now_ms()
        self._model = pc.build_model(root, case)
        if backend == CHANNELS:
            self._model.feature_extractor.to(memory_format=torch.channels_last)
        torch.cuda.synchronize()
        model_loaded = now_ms()
        bank_record = bundle['files'][entry['memory_bank']['path']]
        bank_path = verify_file(root, entry['memory_bank']['path'], bank_record)
        bank_hash = bank_record['sha256']
        bank = torch.load(bank_path, map_location='cpu', weights_only=True)['memory_bank']
        if (bank_hash != entry['calibration_bank_sha256'] or bank.shape != (CARDINALITY[category], 1536)
                or bank.dtype != torch.float32 or not bank.is_contiguous()
                or not torch.isfinite(bank).all()):
            raise ValueError('Invalid frozen memory bank')
        self._model.memory_bank = bank.to(DEVICE)
        torch.cuda.synchronize()
        bank_loaded = now_ms()
        if backend == CACHED:
            self._norms = self._model.memory_bank.pow(2).sum(-1, keepdim=True)
        if backend == REFERENCE:
            self._hook = self._model.anomaly_map_generator.register_forward_pre_hook(self._capture_grid)
        self._quality = None
        if diagnostics:
            quality = entry.get('quality_diagnostics')
            if quality is None:
                raise ValueError('Optional quality diagnostics are not present in the artifact bundle')
            self._quality = (quality['profile'], quality['threshold'])
        if self._quality is not None:
            profile, quality_threshold = self._quality
            if not profile['indicators'] or not np.isfinite(quality_threshold) or quality_threshold < 0:
                raise ValueError('Invalid frozen diagnostic profile')
        torch.cuda.synchronize()
        ready = now_ms()
        self.initialization_ms = {
            'configuration_and_thresholds': files_checked - start,
            'model': model_loaded - files_checked,
            'memory_bank': bank_loaded - model_loaded,
            'backend_setup': ready - bank_loaded,
            'total': ready - start,
        }
        self.identity = RuntimeIdentity(
            backend, category, DEVICE, 'fp16-autocast' if backend == AMP else 'fp32',
            'fp32', 'PatchCore 512 / Wide ResNet50-2 IMAGENET1K_V1',
            CHECKPOINT_SHA256, bank_hash,
        )

    def _capture_grid(self, _module, args):
        self._grid = args[0]

    def _diagnosable_forward(self, x, clock, detailed, trace):
        model = self._model
        backend = self.identity.backend
        if backend == REFERENCE and not torch.isfinite(x).all():
            raise ValueError('Nonfinite model input')
        context = torch.autocast('cuda', dtype=torch.float16) if backend == AMP else nullcontext()
        with context:
            raw = model.feature_extractor(x)
        if detailed:
            clock.mark('backbone_ms')
        features = {layer: model.feature_pooler(raw[layer].float()) for layer in LAYERS}
        if detailed:
            aligned = torch.nn.functional.interpolate(
                features['layer3'], size=features['layer2'].shape[-2:], mode='bilinear',
            )
            clock.mark('pooling_alignment_ms')
            embedding = model.reshape_embedding(torch.cat((features['layer2'], aligned), 1))
            clock.mark('concatenation_reshape_ms')
        else:
            embedding = model.reshape_embedding(model.generate_embedding(features))
        if self._norms is None:
            distances, locations = model.nearest_neighbors(embedding, 1)
        else:
            distances, locations = cached_search(embedding, model.memory_bank, self._norms)
        if detailed:
            clock.mark('nearest_neighbor_ms')
        score = model.compute_anomaly_score(distances.reshape(1, -1), locations.reshape(1, -1), embedding)
        grid = distances.reshape(1, 1, SIZE // 8, SIZE // 8)
        if detailed:
            clock.mark('image_reweighting_ms')
        if backend == REFERENCE:
            native = model.anomaly_map_generator(grid, (SIZE, SIZE))
            if not torch.isfinite(score).all() or not torch.isfinite(native).all():
                raise ValueError('Nonfinite reference prediction')
            if detailed:
                clock.mark('unused_native_map_and_validation_ms')
        if trace is not None:
            trace.update(raw, embedding=embedding, distances=distances, indices=locations)
        return score, grid

    def inspect(self, rgb):
        """Inspect one HWC uint8 RGB frame. End-to-end timing starts at validation."""
        return self._inspect(rgb, from_path=False)

    def inspect_file(self, path):
        """Decode and inspect one file with the frozen RGB/bilinear preprocessing."""
        return self._inspect(path, from_path=True)

    @torch.inference_mode()
    def _inspect(self, source, *, from_path, detailed=False, trace=None):
        with self._lock:
            if self._model is None:
                raise RuntimeError('PatchCore runtime is closed')
            torch.cuda.synchronize()
            start = now_ms()
            frame = decode(source) if from_path else source
            decoded = now_ms()
            validate_rgb(frame)
            cpu = torch.from_numpy(preprocess(Image.fromarray(frame), SIZE)).unsqueeze(0)
            prepared = now_ms()
            clock = CudaTimings()
            layout = torch.channels_last if self.identity.backend == CHANNELS else torch.contiguous_format
            x = cpu.to(DEVICE, memory_format=layout, non_blocking=self.identity.backend != REFERENCE)
            clock.mark('h2d_cuda_ms')
            if self.identity.backend == REFERENCE:
                torch.cuda.synchronize()
            if self.identity.backend == REFERENCE and not detailed:
                prediction = pc.prediction(self._model, x, SIZE)
                score, grid = prediction.pred_score, self._grid
                self._grid = None
                if grid is None or grid.shape != (1, 1, SIZE // 8, SIZE // 8):
                    raise ValueError('Malformed reference patch grid')
            else:
                score, grid = self._diagnosable_forward(x, clock, detailed, trace)
            if detailed:
                resized = torch.nn.functional.interpolate(grid, size=(GRID, GRID))
                clock.mark('common_resampling_ms')
                common = self._model.anomaly_map_generator.blur(resized)
                clock.mark('gaussian_smoothing_ms')
            else:
                clock.mark('patchcore_scoring_cuda_ms')
                common = self._model.anomaly_map_generator.compute_anomaly_map(grid, (GRID, GRID))
                clock.mark('common_map_cuda_ms')
            torch.cuda.synchronize()
            inferred = now_ms()
            score_map = common[0, 0].cpu().numpy()
            value = float(score.item())
            transferred = now_ms()
            decision, mask = classify(value, score_map, self._thresholds)
            classified = now_ms()
            quality = quality_diagnostic(frame, *self._quality) if self._quality is not None else None
            measured = now_ms()
            timings = {
                'decoding_ms': decoded - start,
                'preprocessing_ms': prepared - decoded,
                'cuda_processing_wall_ms': inferred - prepared,
                'output_transfer_materialization_ms': transferred - inferred,
                'thresholding_validation_ms': classified - transferred,
                'quality_diagnostics_ms': measured - classified if self._quality is not None else 0.,
                **clock.elapsed(),
            }
            timings['end_to_end_ms'] = now_ms() - start
            return Inspection(self.identity, value, self._thresholds['image'],
                              self._thresholds['common'], decision, score_map, mask, timings, quality)

    def close(self):
        with self._lock:
            if self._hook is not None:
                self._hook.remove()
                self._hook = None
            self._model = self._norms = self._grid = None


@contextmanager
def open_runtime(category, *, backend=DEFAULT_BACKEND, diagnostics=False):
    """Acquire the shared GPU lease and yield a checked runtime. Fail explicitly."""
    if category not in CATEGORIES:
        raise ValueError(f'Unknown category: {category}')
    if backend not in BACKENDS:
        raise ValueError(f'Unknown runtime backend: {backend}')
    with BackendLease():
        try:
            configure_cuda()
            runtime = PatchCoreRuntime(category, backend, diagnostics=diagnostics)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            raise RuntimeInitializationError(
                f'Could not initialize {backend} for {category}: {error}',
            ) from error
        try:
            yield runtime
        finally:
            runtime.close()
            torch.cuda.empty_cache()
