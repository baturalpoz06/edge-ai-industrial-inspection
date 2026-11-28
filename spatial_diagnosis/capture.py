"""Isolated CUDA capture of frozen PatchCore scores and controlled map variants."""

import datetime as dt
import json
import shutil
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from dashboard.lease import BackendLease
from inspection.registry import SOURCE, TASK, read
from inspection.service import InspectionService, decode
from multicategory.state import atomic_file, atomic_json, digest, inspect_stage, publish, seal, tree_bytes
from spatial_diagnosis.protocol import (
    CATEGORIES, DISTANCE_EDGES, ROOT, SELECTION, SIZE_EDGES, STORAGE_LIMIT, VARIANTS, resize,
)
from supersimple.comparison import retained

REFERENCE = Path('outputs/task013/manifest.json')
EXPECTED_MANIFEST = '3801da669a2fbf68eb3dc63b178326615146e4c1af0b6dddcd1d0b78b22143cf'
UNIQUE_VARIANTS = tuple(name for name in VARIANTS if name != 'nearest')


def variant_map(grid, mode, sigma, blurs):
    upsampled = resize(grid, mode)
    return blurs[sigma](upsampled) if sigma else upsampled


def calibration_maxima(grids, blurs):
    return {name: [float(variant_map(grid, mode, sigma, blurs).max()) for grid in grids]
            for name, (mode, sigma) in VARIANTS.items() if name != 'nearest'}


def timing(torch, grids, blurs, thresholds):
    result = {}
    # Ten measured interleaved rounds, ten calibration grids per variant.
    names = list(UNIQUE_VARIANTS)
    for name in names:
        result[name] = []
        for grid in grids[:10]:
            mode, sigma = VARIANTS[name]
            _ = variant_map(grid, mode, sigma, blurs) > thresholds[name]
    torch.cuda.synchronize()
    for round_number in range(10):
        order = names[round_number % len(names):] + names[:round_number % len(names)]
        for grid in grids[:10]:
            for name in order:
                mode, sigma = VARIANTS[name]
                start = time.perf_counter()
                _ = variant_map(grid, mode, sigma, blurs) > thresholds[name]
                torch.cuda.synchronize()
                result[name].append((time.perf_counter() - start) * 1000)
    return result


def validate_source(manifest, name):
    path = SOURCE/'dataset'/name
    if digest(path) != manifest['inputs'][str(path)]:
        raise ValueError(f'Frozen input changed: {name}')
    return path


def record_category(manifest, category, owner, destination):
    import torch
    from anomalib.models.components.filters.blur import GaussianBlur2d

    start_time = time.perf_counter()
    split = manifest['categories'][category]
    paths, scores, original_maps, masks, thresholds = retained(manifest, category, 'patchcore')
    if paths != split['test'] or set(paths) & set(split['calibration']):
        raise ValueError('Frozen test/calibration split mismatch')
    expected = read(TASK/'experiments'/category/'patchcore/calibration/result.json')
    if expected['paths'] != split['calibration'] or any('/train/good/' not in path for path in expected['paths']):
        raise ValueError('Non-normal or mismatched calibration input')
    captured = {}
    layer_shapes = {}
    with InspectionService(category) as service, torch.inference_mode(), ExitStack() as hooks:
        if service.identity['thresholds'] != thresholds:
            raise ValueError('Frozen threshold mismatch')
        model = service.model
        generator = model.anomaly_map_generator

        def save_grid(_module, args):
            captured['grid'] = args[0].detach()

        def save_upsampled(_module, args):
            captured['upsampled'] = args[0].detach()

        def save_layers(_module, _args, output):
            layer_shapes.update({name:list(t.shape) for name,t in output.items()})

        for hook in (generator.register_forward_pre_hook(save_grid),
                     generator.blur.register_forward_pre_hook(save_upsampled),
                     model.feature_extractor.register_forward_hook(save_layers)):
            hooks.callback(hook.remove)
        blurs = {s:GaussianBlur2d(kernel_size=8*s+1,sigma=(s,s),channels=1).cuda() for s in (1,2)}
        blurs[4] = generator.blur
        calibration_grids, calibration_scores, calibration_baseline_maxima = [], [], []
        for name in split['calibration']:
            captured.clear()
            out = service.predict(decode(validate_source(manifest, name)))
            calibration_grids.append(captured['grid'].clone())
            calibration_scores.append(out['score'])
            calibration_baseline_maxima.append(float(out['anomaly_map'].max()))
        maxima = calibration_maxima(calibration_grids, blurs)
        cuts = {name:float(np.quantile(values, .95, method='higher')) for name,values in maxima.items()}
        if cuts['baseline'] != thresholds['pixel'] or maxima['baseline'] != calibration_baseline_maxima:
            raise ValueError('Baseline calibration cutoff or replay mismatch')
        calibration_error = {
            'image_score_max_abs':float(np.max(np.abs(np.asarray(calibration_scores)-expected['thresholds']['image_scores']))),
            'pixel_maximum_max_abs':float(np.max(np.abs(np.asarray(maxima['baseline'])-expected['thresholds']['pixel_maxima']))),
        }
        if max(calibration_error.values()) > 1e-5:
            raise ValueError(f'Frozen calibration values drifted: {calibration_error}')
        times = timing(torch, calibration_grids, blurs, cuts)
        maps = {name:np.empty_like(original_maps) for name in UNIQUE_VARIANTS}
        intermediate = np.empty_like(original_maps)
        native = np.empty((len(paths),32,32),dtype=np.float32)
        captured_scores = np.empty(len(paths), dtype=np.float64)
        for i,name in enumerate(paths):
            captured.clear()
            out = service.predict(decode(validate_source(manifest, name)))
            grid = captured['grid']
            if grid.shape != (1,1,32,32):
                raise ValueError('Frozen embedding grid shape changed')
            native[i] = grid[0,0].cpu().numpy()
            intermediate[i] = captured['upsampled'][0,0].cpu().numpy()
            captured_scores[i] = out['score']
            baseline = variant_map(grid,'nearest',4,blurs)[0,0].cpu().numpy()
            if not np.array_equal(baseline,out['anomaly_map']):
                raise ValueError(f'Tapped reconstruction mismatch: {name}')
            if not np.array_equal(intermediate[i],resize(grid,'nearest')[0,0].cpu().numpy()):
                raise ValueError(f'Tapped upsampling mismatch: {name}')
            maps['baseline'][i] = baseline
            # This control is exactly the captured nearest/no-blur intermediate.
            maps['sigma0'][i] = intermediate[i]
            for variant in ('bilinear','sigma1','sigma2'):
                mode,sigma = VARIANTS[variant]
                maps[variant][i] = variant_map(grid,mode,sigma,blurs)[0,0].cpu().numpy()
        max_map_error = float(np.max(np.abs(maps['baseline']-original_maps)))
        max_score_error = float(np.max(np.abs(captured_scores-scores)))
        if (max(max_map_error,max_score_error)>1e-5
                or not np.array_equal(maps['baseline']>thresholds['pixel'],original_maps>thresholds['pixel'])
                or not np.array_equal(captured_scores>thresholds['image'],scores>thresholds['image'])):
            raise ValueError(f'Frozen baseline parity failed: {category}, {max_map_error}, {max_score_error}')
        kernels = {str(s):{'size':list(layer.kernel.shape[-2:]),'border':layer.border_type,
                           'padding':layer.padding,'sum':float(layer.kernel.sum())} for s,layer in blurs.items()}
        result = {
            'owner':owner,'paths':paths,'calibration_paths':split['calibration'],
            'layer_shapes':layer_shapes,'grid_shape':list(native.shape[1:]),
            'frozen_thresholds':thresholds,'calibration_maxima':maxima,'calibrated_thresholds':cuts,
            'calibration_parity':calibration_error,'map_max_abs_error':max_map_error,'score_max_abs_error':max_score_error,
            'test_map_exact':max_map_error==0.,'test_score_exact':max_score_error==0.,
            'pixel_masks_exact':True,'image_decisions_exact':True,'kernels':kernels,
            'timing':times,'model_identity':service.identity,'gpu':torch.cuda.get_device_name(0),
            'torch':str(torch.__version__),'cuda':torch.version.cuda,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
            'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(),
        }
        cal_native = torch.cat(calibration_grids).squeeze(1).cpu().numpy()
    # sigma0 stores the captured pre-smoothing map once. The baseline mask is
    # reconstructible from the retained smoothed map and strict frozen cutoff.
    atomic_file(destination/'maps.npz',lambda f:np.savez(
        f,native=native,calibration_native=cal_native,gt=masks,scores=captured_scores,**maps,
    ))
    result['wall_seconds'] = time.perf_counter()-start_time
    atomic_json(destination/'result.json',result)
    seal(destination,owner)
    print(category,'captured',len(paths),len(cal_native),'map/score error',max_map_error,max_score_error,flush=True)


def main():
    import fcntl
    import torch

    ROOT.mkdir(exist_ok=True)
    if shutil.disk_usage(ROOT).free < 2*STORAGE_LIMIT:
        raise RuntimeError('Insufficient Task 014 disk headroom')
    if digest(REFERENCE) != EXPECTED_MANIFEST:
        raise RuntimeError('Frozen matched cohort identity changed')
    manifest = read(REFERENCE)
    protocol = {
        'reference_sha256':EXPECTED_MANIFEST,'categories':CATEGORIES,'variants':VARIANTS,
        'distance_upper_bounds_px':DISTANCE_EDGES[1:-1],'defect_area_bin_edges_px':SIZE_EDGES,
        'selection':SELECTION,'disk_ceiling_bytes':STORAGE_LIMIT,
        'numerical_source_sha256':{str(p):digest(p) for p in (
            Path(__file__),Path('spatial_diagnosis/protocol.py'),
            Path('inspection/service.py'),Path('baseline/run.py'),
            *(Path('.venv/lib/python3.12/site-packages')/p for p in (
                'anomalib/models/image/patchcore/torch_model.py','anomalib/models/image/patchcore/anomaly_map.py',
                'anomalib/models/components/filters/blur.py','torchvision/models/resnet.py',
            )),
        )},
    }
    protocol_file = ROOT/'protocol.json'
    with (ROOT/'runner.lock').open('a') as lock, BackendLease():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if protocol_file.exists():
            if read(protocol_file)!=json.loads(json.dumps(protocol)):
                raise RuntimeError('Task 014 frozen diagnostic protocol changed')
        else:
            atomic_json(protocol_file,protocol)
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 2**30:
            raise RuntimeError('No CUDA admission or less than 1 GiB free VRAM')
        start=time.perf_counter()
        for category in CATEGORIES:
            owner={'category':category,'protocol_sha256':digest(protocol_file)}
            final=ROOT/'capture'/category
            if final.exists():
                if not all(inspect_stage(final).get(k)==v for k,v in owner.items()):
                    raise ValueError('Existing capture identity mismatch')
                continue
            stage=final.with_name(category+'.staging')
            if stage.exists():
                receipt=inspect_stage(stage)
                if receipt is None or not all(receipt.get(k)==v for k,v in owner.items()):
                    raise RuntimeError(f'Unsealed capture requires diagnosis: {stage}')
            else:
                stage.mkdir(parents=True)
                record_category(manifest,category,owner,stage)
            if tree_bytes(ROOT)>STORAGE_LIMIT:
                raise RuntimeError('Task 014 storage ceiling exceeded')
            publish(stage,final)
        atomic_json(ROOT/'capture-run.json',{'passed':True,'seconds':time.perf_counter()-start,
                    'completed_at_utc':dt.datetime.now(dt.UTC).isoformat(),'peak_scope':'PyTorch allocator during capture'})


if __name__ == '__main__':
    main()
