"""GPU admission and publication for the frozen Task 015 design."""

import datetime as dt
import fcntl
import json
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

from dashboard.lease import BackendLease
from inspection.artifacts import ENV_ALLOW_UNVALIDATED_GPU, unvalidated_gpu_allowed
from inspection.registry import SOURCE, TASK, read, verified_category
from inspection.service import InspectionService  # Configures offline mode before CUDA import.
import torch

from baseline import run as pc
from baseline.data import load_image
from multicategory.state import atomic_file, atomic_json, digest, inspect_stage, publish, seal
from high_resolution_patchcore.fit import build_bank, pilot, seeded
from high_resolution_patchcore.protocol import CARDINALITY, CANDIDATES, CATEGORIES, REFERENCE, ROOT, SEED, SELECTION, TASK014, key, ratio_for_cardinality

REFERENCE_SHA = '3801da669a2fbf68eb3dc63b178326615146e4c1af0b6dddcd1d0b78b22143cf'
TASK014_REPORT = Path('docs/TASK_014_SPATIAL_LOCALIZATION_DIAGNOSIS.md')
PACKAGE = Path('.venv/lib/python3.12/site-packages')  # Historical research environment layout.


def utc():
    return dt.datetime.now(dt.UTC).isoformat()


def configure_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError('RTX 4050 CUDA required; no CUDA device is available and there is no CPU fallback')
    if '4050' not in torch.cuda.get_device_name(0) and not unvalidated_gpu_allowed():
        raise RuntimeError(f'RTX 4050 CUDA required; set {ENV_ALLOW_UNVALIDATED_GPU}=1 to run on an '
                           'unvalidated CUDA device')
    torch.set_num_threads(2)
    seeded()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    torch.backends.cudnn.conv.fp32_precision = 'ieee'


@contextmanager
def lease():
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'runner.lock').open('a') as lock, BackendLease():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def admission():
    free_vram,total_vram = torch.cuda.mem_get_info()
    available_ram = int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines()
                             if row.startswith('MemAvailable:')))*1024
    disk = shutil.disk_usage(ROOT).free
    if free_vram<1024**3 or available_ram<2*1024**3 or disk<3*1024**3:
        raise MemoryError('Insufficient initial CUDA, RAM, or local file headroom')
    return {'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,'torch':str(torch.__version__),
            'total_vram_bytes':total_vram,'free_vram_bytes':free_vram,'available_ram_bytes':available_ram,
            'free_disk_bytes':disk,'network_namespace':Path('/proc/self/ns/net').readlink().as_posix()}


def freeze():
    task14 = read(TASK014/'verification.json')
    if not task14['passed'] or task14['evidence_sha256'][str(TASK014_REPORT)]!=digest(TASK014_REPORT):
        raise ValueError('Task 014 report does not match the verified receipt')
    if digest(REFERENCE)!=REFERENCE_SHA:
        raise ValueError('Frozen split manifest changed')
    m = read(REFERENCE)
    cases = {}
    for category in CATEGORIES:
        ref = verified_category(category)
        historic = read(TASK/'experiments'/category/'patchcore/fit/result.json')
        shape = historic['original_fit']['memory_bank_shape'] if historic.get('reuse') else historic['shapes']['memory_bank']
        if shape!=[CARDINALITY[category],1536]:
            raise ValueError('Historical bank cardinality differs from plan')
        paths = {s:m['categories'][category][s] for s in ('train','calibration','test')}
        fit, cal, test = (set(paths[s]) for s in paths)
        if fit&cal or fit&test or cal&test or any('/train/good/' not in p for p in fit|cal):
            raise ValueError('Invalid frozen input split')
        if paths!= {s:m['categories'][category]['historical_entries']['patchcore'][s] for s in paths}:
            raise ValueError('Matched reference split differs')
        variants = {}
        for size in CANDIDATES:
            rows = len(fit)*(size//8)**2
            variants[str(size)] = {'config':{**ref['config'],'image_size':size},
                                   'bank_rows':shape[0],'embedding_rows':rows,
                                   'effective_sampling_ratio':ratio_for_cardinality(rows,shape[0])}
        cases[category] = {'reference':ref,'splits':paths,'candidates':variants}
    tracked = [Path(__file__),Path('high_resolution_patchcore/fit.py'),Path('high_resolution_patchcore/protocol.py'),
               Path('baseline/run.py'),Path('baseline/data.py'),Path('inspection/service.py')]
    tracked += [PACKAGE/p for p in (
        'anomalib/models/image/patchcore/torch_model.py','anomalib/models/image/patchcore/anomaly_map.py',
        'anomalib/models/components/filters/blur.py',
        'anomalib/models/components/sampling/k_center_greedy.py',
        'anomalib/models/components/dimensionality_reduction/random_projection.py',
    )]
    payload = {
        'seed':SEED,'source_sha256':{str(p):digest(p) for p in tracked},
        'task014_verification_sha256':digest(TASK014/'verification.json'),
        'task013_split_sha256':REFERENCE_SHA,'categories':cases,
        'common_map':'Direct nearest resize of native patch grid to 256, then the installed sigma-4 reflect Gaussian.',
        'native_map':'Installed forward output at input resolution, nearest then sigma-4 reflect Gaussian. GT directly nearest from source.',
        'calibration':'Independent 95th-percentile higher normal maxima per pixel grid and image scores, strict >.',
        'visual_selection':SELECTION,
        'bench':'Four alternating six-block orders, each 25 frames, with 10 warmups per block. The two blocks per resolution use same five repeated normal fitting inputs. All clocks synchronized.',
        'retrospective':True,
    }
    path = ROOT/'protocol.json'
    if path.exists():
        if read(path)!=payload:
            raise ValueError('Frozen Task 015 protocol differs from current inputs')
    else:
        atomic_json(path,payload)
    return payload


def read_protocol():
    result = read(ROOT/'protocol.json')
    if digest(REFERENCE)!=result['task013_split_sha256']:
        raise ValueError('Frozen Task 015 inputs changed')
    for path, h in result['source_sha256'].items():
        if digest(path)!=h:
            raise ValueError(f'Frozen Task 015 source changed: {path}')
    return result,read(REFERENCE)


def load_frame(name, size, manifest):
    path = SOURCE/'dataset'/name
    if digest(path)!=manifest['inputs'][str(path)]:
        raise ValueError(f'Frozen frame identity changed: {name}')
    return torch.from_numpy(load_image(SOURCE/'dataset',name,size)).unsqueeze(0).cuda()


def published(stage, category, size):
    path = ROOT/stage/key(category,size)
    owner = {'stage':stage,'category':category,'size':size,'protocol_sha256':digest(ROOT/'protocol.json')}
    if path.exists():
        receipt = inspect_stage(path)
        if receipt is None or any(receipt.get(k)!=v for k,v in owner.items()):
            raise ValueError(f'Existing artifact owner mismatch: {path}')
        return path,None,owner
    staging = path.with_suffix('.staging')
    staging.mkdir(parents=True)
    return path,staging,owner


def finish(path, staging, owner, result):
    atomic_json(staging/'result.json',result)
    seal(staging,owner)
    publish(staging,path)


def fit_one(category, size, config, manifest):
    path,staging,owner = published('fit',category,size)
    if staging is None:
        return read(path/'result.json')
    start = time.perf_counter()
    model = pc.build_model(SOURCE,config['candidates'][str(size)]['config'])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    bank,data = build_bank(model,config['splits']['train'],size,CARDINALITY[category],
                           lambda name, side:load_frame(name,side,manifest))
    data['fit_cuda_memory'] = pc.memory()
    data['fit_wall_seconds'] = time.perf_counter()-start
    data['normal_fitting_paths'] = config['splits']['train']
    ckpt = staging/'memory-bank.pt'
    atomic_file(ckpt,lambda f:torch.save({'memory_bank':bank},f))
    reopened = torch.load(ckpt,map_location='cpu',weights_only=True)['memory_bank']
    if not torch.equal(reopened,bank):
        raise ValueError('Coreset save/reload parity failed')
    data['bank_sha256'] = digest(ckpt)
    data['bank_file_bytes'] = ckpt.stat().st_size
    data['bank_tensor_bytes'] = bank.numel()*bank.element_size()
    finish(path,staging,owner,data)
    return data


def main():
    with lease():
        start = time.perf_counter()
        configure_cuda()
        resources = admission()
        plan = freeze()
        atomic_json(ROOT/'preflight.json',{'at_utc':utc(),'resource':resources,'protocol_sha256':digest(ROOT/'protocol.json')})
        projection = pilot()
        atomic_json(ROOT/'coreset-pilot.json',projection)
        print('Coreset CUDA pilot',json.dumps(projection),flush=True)
        manifest = read(REFERENCE)
        results = {}
        for c in CATEGORIES:
            for size in CANDIDATES:
                name = key(c,size)
                print('FIT START',name,utc(),flush=True)
                if (ROOT/'blocked'/f'{name}.json').exists():
                    results[name] = 'RESOURCE_BLOCKED'
                    continue
                try:
                    data = fit_one(c,size,plan['categories'][c],manifest)
                except (MemoryError,torch.cuda.OutOfMemoryError) as exc:
                    atomic_json(ROOT/'blocked'/f'{name}.json',{'category':c,'size':size,'stage':'fit','reason':str(exc),'at_utc':utc()})
                    results[name] = 'RESOURCE_BLOCKED'
                else:
                    results[name] = 'COMPLETE'
                    print('FIT COMPLETE',name,round(data['fit_wall_seconds'],2),flush=True)
                finally:
                    torch.cuda.empty_cache()
        atomic_json(ROOT/'fit-run.json',{'configurations':results,'wall_seconds':time.perf_counter()-start,'at_utc':utc()})


if __name__ == '__main__':
    main()
