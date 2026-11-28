"""CLI replay, measured CUDA processing and durable research demonstration records."""
import argparse
from collections import deque
import datetime
import json
import importlib.metadata
import shutil
import math
import os
from pathlib import Path
import select
import sys
import time
import cv2
import numpy as np
from multicategory.state import atomic_json, atomic_file, digest, seal, inspect_stage
from inspection.registry import REPO, SOURCE, available_categories
from inspection.service import InspectionService, decode
from inspection.replay import Replay, select_frames, replay_delay
from inspection.display import gui_available, probe_gui, panel


def distribution(values):
    a = np.asarray(values, dtype=float)
    if not a.size:
        return None
    return {'n': len(a), 'mean': float(a.mean()), 'median': float(np.median(a)),
            'p95': float(np.quantile(a,.95)), 'min': float(a.min()), 'max': float(a.max())}


def source_identities():
    return {str(p.relative_to(REPO)): digest(p) for p in sorted((REPO/'inspection').glob('*.py'))}


def runtime_environment():
    import torch
    return {'python':sys.version,'executable':sys.executable,
            'dependencies':{k:importlib.metadata.version(k) for k in ['torch','torchvision','anomalib','numpy','pillow','opencv-python-headless']},
            'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,
            'cudnn':torch.backends.cudnn.version(),'cpu_threads':torch.get_num_threads(),
            'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
            'matmul_precision':torch.backends.cuda.matmul.fp32_precision,
            'cudnn_conv_precision':torch.backends.cudnn.conv.fp32_precision,
            'network_namespace':os.readlink('/proc/self/ns/net'),
            'interfaces':Path('/proc/net/dev').read_text(),
            'display':{k:os.environ.get(k) for k in ['DISPLAY','WAYLAND_DISPLAY','XDG_RUNTIME_DIR']},
            'opencv_gui':gui_available()[1]}


def verify_run(root):
    root = Path(root)
    receipt = inspect_stage(root)
    if receipt is None or receipt.get('kind') != 'inspection replay':
        raise ValueError('Missing completed replay receipt')
    summary = json.loads((root/'summary.json').read_text())
    if receipt['manifest_sha256'] != digest(root/'manifest.json'):
        raise ValueError('Replay manifest mismatch')
    return summary


def png(path, bgr):
    ok, data = cv2.imencode('.png', bgr)
    if not ok:
        raise RuntimeError('PNG encoding failed')
    atomic_file(path, lambda f: f.write(data.tobytes()))


def run(args):
    replay_delay(0,0,args.fps)
    if not 0 <= args.warmup <= 100 or not 1 <= args.cycles <= 100 or not 0 <= args.save_panels <= 64:
        raise ValueError('warmup 0..100; cycles 1..100; save-panels 0..64')
    paths = select_frames(args.category, args.image, args.folder, args.demo)
    if args.limit is not None:
        if not 1 <= args.limit <= 10000:
            raise ValueError('limit must be in 1..10000')
        paths = paths[:args.limit]
    if len(paths)*args.cycles>10000:
        raise ValueError('At most 10000 frame references per invocation')
    paths = paths*args.cycles
    root = Path(args.output) if args.output else REPO/'outputs/task009'/datetime.datetime.now(datetime.UTC).strftime('replay-%Y%m%dT%H%M%S.%fZ')
    # Keep application outputs in the approved ignored task directory. Resolve
    # symlinks and '..' before admission; never overwrite prior evidence.
    if not root.resolve().is_relative_to((REPO/'outputs/task009').resolve()):
        raise ValueError('Output must be under ignored outputs/task009/')
    root.mkdir(parents=True,exist_ok=False)
    rows = []
    service = None
    use_gui = False
    window = 'Industrial inspection research demo'
    start = time.perf_counter()
    try:
        ready, reason = gui_available() if args.headless else probe_gui()
        if args.headless:
            reason = 'Explicit headless mode; '+reason
        elif ready:
            # Backend/display failure has already been checked in a bounded child.
            try:
                cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE)
                use_gui = True
            except cv2.error as error:
                reason = 'OpenCV window unavailable; headless fallback: '+str(error)
        print(reason,flush=True)
        service = InspectionService(args.category)
        identity = service.identity
        setup_seconds = time.perf_counter()-start
        validation = json.loads((SOURCE/'dataset-validation.json').read_text())
        known = {str((SOURCE/'dataset'/r['path']).resolve()):r['sha256'] for r in validation['files']}
        inputs = []
        for path in dict.fromkeys(paths):
            sha = digest(path)
            if str(path.resolve()) in known and sha != known[str(path.resolve())]:
                raise ValueError('Original replay image changed: '+str(path))
            inputs.append({'path':str(path.resolve()),'sha256':sha})
        manifest = {'schema':1,'created_at_utc':datetime.datetime.now(datetime.UTC).isoformat(),
                    'identity':identity,'sources':source_identities(),'argv':sys.argv,
                    'inputs':inputs,'paths':[str(p.resolve()) for p in paths],
                    'replay_fps':args.fps,'warmup_after_first_frame':args.warmup,
                    'environment':runtime_environment(),
                    'gui':use_gui,'gui_status':reason,'selection':'sorted first two from each of good, broken_small, broken_large, contamination' if args.demo else 'sorted supplied source',
                    'decision_inputs':'RGB pixels, verified fixed model and frozen thresholds only; no labels or masks',
                    'heatmap_scale':'0..2*frozen pixel threshold across all frames',
                    'license':'MVTec AD Copyright 2019 MVTec Software GmbH; Bergmann et al. CVPR 2019 / IJCV 2021; CC BY-NC-SA 4.0; local noncommercial research demo',
                    'safety':'Research prototype; no certified safety decision or camera-to-actuator timing'}
        atomic_json(root/'manifest.json',manifest)
        for name in manifest['sources']:
            destination = root/'source'/Path(name).name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO/name, destination)
        expected = {r['path']:r['sha256'] for r in inputs}
        replay = Replay(paths)
        rolling = deque(maxlen=30)
        cadence_start = time.perf_counter()
        warmup_seconds = 0.
        shown = None
        while not replay.done:
            if args.interactive and select.select([sys.stdin],[],[],0)[0]:
                command = sys.stdin.readline()
                if command == '':
                    raise ValueError('Interactive stdin closed; stop instead of spinning')
                replay.control(command.strip())
            if use_gui:
                key = cv2.waitKey(1)&0xff
                if key != 255:
                    replay.control(chr(key))
                if cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                    replay.control('q')
            path = replay.take()
            if path is None:
                time.sleep(.01)
                continue
            frame_start = time.perf_counter()
            # Hash check is integrity admission outside frame latency.
            if digest(path) != expected[str(path.resolve())]:
                raise ValueError('Replay input changed after admission: '+str(path))
            processing_start = time.perf_counter()
            rgb = decode(path)
            decoded = time.perf_counter()
            result = service.predict(rgb)
            processed = time.perf_counter()
            t = result['timing']
            t['decode_ms'] = (decoded-processing_start)*1000
            t['frame_processing_ms'] = (processed-processing_start)*1000
            rolling.append(t['frame_processing_ms'])
            rolling_fps = 1000*len(rolling)/sum(rolling)
            render_start = time.perf_counter()
            shown = panel(rgb,result,identity,rolling_fps,path.name)
            t['render_ms'] = (time.perf_counter()-render_start)*1000
            display_start = time.perf_counter()
            if use_gui:
                cv2.imshow(window,shown)
                # Event pumping and configured pacing are measured separately;
                # this host call is not monitor presentation latency.
                key = cv2.waitKey(1)&0xff
                if key != 255:
                    replay.control(chr(key))
            t['display_call_ms'] = (time.perf_counter()-display_start)*1000 if use_gui else None
            index = len(rows)
            record = {'index':index,'path':str(path.resolve()),'input_sha256':expected[str(path.resolve())],
                      'phase':'first_frame_before_warmup' if index==0 else 'after_warmup',
                      'score':result['score'],'decision':result['decision'],
                      'localized_pixels':int(result['mask'].sum()),'timing':t,
                      'memory':result['memory'],'rolling_processing_fps':rolling_fps}
            atomic_file(root/f'frames/{index:05d}.npz',lambda f:np.savez_compressed(f,score=result['score'],anomaly_map=result['anomaly_map'],mask=result['mask']))
            if index<args.save_panels:
                png(root/f'panels/{index:05d}.png',shown)
            record['timing']['diagnostic_write_ms'] = (time.perf_counter()-processed)*1000-t['render_ms']-(t['display_call_ms'] or 0.)
            atomic_json(root/f'frames/{index:05d}.json',record)
            rows.append(record)
            atomic_json(root/'progress.json',{'status':'running','completed_frames':len(rows),'planned_frames':len(paths)})
            print(f"{index:04d} {path.name} {result['decision']} score={result['score']:.6f} processing={t['frame_processing_ms']:.3f}ms",flush=True)
            if index==0:
                warm_start = time.perf_counter()
                for _ in range(args.warmup):
                    service.predict(rgb)
                warmup_seconds = time.perf_counter()-warm_start
            # Deadline is per frame: slow processing never creates a catch-up queue.
            time.sleep(replay_delay(frame_start,time.perf_counter(),args.fps))
        replay_seconds = time.perf_counter()-cadence_start
        steady = rows[1:]
        summaries = {k:distribution([r['timing'][k] for r in steady if r['timing'][k] is not None]) for k in rows[0]['timing']} if rows else {}
        summary = {'status':'stopped' if replay.stopped else 'completed','frames':len(rows),
                   'planned_frames':len(paths),'setup_seconds':setup_seconds,
                   'warmup_frames':args.warmup if rows else 0,'warmup_seconds':warmup_seconds,
                   'first_frame':rows[0] if rows else None,'steady_state':summaries,
                   'processing_fps':1000/np.mean([r['timing']['frame_processing_ms'] for r in steady]) if steady else None,
                   'replay_wall_seconds':replay_seconds,'observed_replay_fps':len(rows)/replay_seconds,
                   'replay_wall_scope':'includes warmup, processing, rendering, diagnostic writes, controls, pacing; excludes setup',
                   'steady_state_scope':'all displayed frames after first, with configured warmup; no real-time deadline or camera latency guarantee',
                   'memory':rows[-1]['memory'] if rows else None,
                   'memory_scope':'PyTorch allocator bytes at last displayed-frame processing; peaks since model load through that snapshot; includes only preceding warmup calls; not total driver memory',
                   'diagnostic_write_scope':'NPZ and optional PNG payload work plus record construction; excludes subsequent frame/progress JSON and printing',
                   'gui_demonstrated':use_gui,'gui_status':reason,'identity':identity}
        cleanup = service.close()
        atomic_json(root/'cleanup.json',cleanup)
        if not cleanup['ok']:
            raise RuntimeError('CUDA cleanup failed: '+cleanup['error'])
        atomic_json(root/'summary.json',summary)
        atomic_json(root/'progress.json',{'status':summary['status'],'completed_frames':len(rows)})
        seal(root,{'kind':'inspection replay','manifest_sha256':digest(root/'manifest.json')})
        print(json.dumps({'output':str(root),'summary':summary},indent=2),flush=True)
        return root
    except BaseException as error:
        atomic_json(root/'error.json',{'type':type(error).__name__,'message':str(error),'completed_frames':len(rows),'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed'})
        raise
    finally:
        if service is not None:
            cleanup = service.close()
            if not cleanup['ok']:
                print('CLEANUP ERROR: '+cleanup['error'],file=sys.stderr)
        if use_gui:
            cv2.destroyAllWindows()


def parser():
    p = argparse.ArgumentParser(description='Research-only PatchCore RGB inspection; existing artifacts, CUDA required.')
    p.add_argument('--category',default='bottle')
    src = p.add_mutually_exclusive_group()
    src.add_argument('--image',type=Path)
    src.add_argument('--folder',type=Path)
    src.add_argument('--demo',action='store_true')
    p.add_argument('--headless',action='store_true')
    p.add_argument('--interactive',action='store_true',help='stdin commands p/r/n/q followed by Enter')
    p.add_argument('--fps',type=float,default=10.)
    p.add_argument('--warmup',type=int,default=10)
    p.add_argument('--cycles',type=int,default=1)
    p.add_argument('--limit',type=int)
    p.add_argument('--save-panels',type=int,default=8)
    p.add_argument('--output',type=Path)
    p.add_argument('--list-categories',action='store_true')
    p.add_argument('--verify-run',type=Path,help='Verify sealed saved output without inference')
    return p


def main():
    args = parser().parse_args()
    try:
        if args.list_categories:
            print(json.dumps(available_categories(),indent=2))
        elif args.verify_run:
            print(json.dumps(verify_run(args.verify_run),indent=2))
        else:
            run(args)
    except KeyboardInterrupt:
        print('Inspection interrupted; partial evidence retained, resources released',file=sys.stderr)
        return 130
    except Exception as error:
        print(f'INSPECTION ERROR: {type(error).__name__}: {error}',file=sys.stderr)
        return 1
    return 0
