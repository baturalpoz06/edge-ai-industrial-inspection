"""Normal-only CUDA calibration, held-out capture, and matched timing."""

import json
import time
from contextlib import AbstractContextManager
from pathlib import Path

import numpy as np

from high_resolution_patchcore.runtime import (
    SOURCE, InspectionService, admission, configure_cuda, finish, lease, load_frame, pc, published,
    read_protocol, torch, utc,
)
from baseline.data import load_image
from baseline.metrics import normal_threshold
from inspection.registry import read
from multicategory.state import atomic_file, atomic_json, digest, inspect_stage
from high_resolution_patchcore.protocol import CANDIDATES, CARDINALITY, CATEGORIES, ROOT, SIZES, key

ORDERS = (
    (256,384,512,512,384,256), (384,512,256,256,512,384),
    (512,256,384,384,256,512), (256,512,384,384,512,256),
)


class Runner(AbstractContextManager):
    def __init__(self, category, size, case):
        self.size = size
        self.grid = None
        self.service = None
        if size==256:
            self.service = InspectionService(category)
            self.model = self.service.model
        else:
            fitted = ROOT/'fit'/key(category,size)
            receipt = inspect_stage(fitted)
            fitted_info = read(fitted/'result.json')
            artifact = fitted/'memory-bank.pt'
            expected = receipt['artifacts']['memory-bank.pt']['sha256'] if receipt else None
            if expected!=fitted_info['bank_sha256']:
                raise ValueError('Candidate bank is not a sealed fit')
            self.model = pc.build_model(SOURCE,case['candidates'][str(size)]['config'])
            bank = torch.load(artifact,map_location='cpu',weights_only=True)['memory_bank']
            if bank.shape!=(CARDINALITY[category],1536) or bank.dtype!=torch.float32:
                raise ValueError('Candidate memory-bank cardinality/dtype changed')
            self.model.memory_bank = bank.cuda()
        self.hook = self.model.anomaly_map_generator.register_forward_pre_hook(self.capture)

    def capture(self, _module, args):
        self.grid = args[0]

    def forward(self, tensor):
        self.grid = None
        out = pc.prediction(self.model,tensor,self.size)
        if self.grid is None or self.grid.shape!=(1,1,self.size//8,self.size//8):
            raise ValueError('Native score grid is absent or malformed')
        return out

    def common(self, out):
        if self.size==256:
            return out.anomaly_map
        return self.model.anomaly_map_generator.compute_anomaly_map(self.grid,(256,256))

    def __exit__(self, *_):
        self.hook.remove()
        self.model = None
        self.grid = None
        if self.service is not None:
            self.service.close()
        torch.cuda.empty_cache()


def run_calibration(category, size, case, manifest):
    path,staging,owner = published('calibration',category,size)
    if staging is None:
        return read(path/'result.json')
    start = time.perf_counter()
    began = utc()
    rows = []
    with Runner(category,size,case) as runner, torch.inference_mode():
        for name in case['splits']['calibration']:
            if '/train/good/' not in name:
                raise ValueError('Calibration requires original normals')
            output = runner.forward(load_frame(name,size,manifest))
            rows.append({'path':name,'image':float(output.pred_score.item()),
                         'common':float(runner.common(output).max()),'native':float(output.anomaly_map.max())})
    cuts = {name:normal_threshold([r[name] for r in rows],.95) for name in ('image','common','native')}
    result = {'rows':rows,'thresholds':cuts,'wall_seconds':time.perf_counter()-start,
              'started_at_utc':began,'completed_at_utc':utc(),
              'bank_sha256':read(ROOT/'fit'/key(category,size)/'result.json')['bank_sha256']}
    finish(path,staging,owner,result)
    return result


def run_test(category, size, case, manifest, calibration):
    path,staging,owner = published('evaluation',category,size)
    if staging is None:
        return
    start = time.perf_counter()
    began = utc()
    paths = case['splits']['test']
    common = np.empty((len(paths),256,256),np.float32)
    native = np.empty((len(paths),size,size),np.float32)
    image = np.empty(len(paths),np.float64)
    with Runner(category,size,case) as runner, torch.inference_mode():
        for i,name in enumerate(paths):
            output = runner.forward(load_frame(name,size,manifest))
            image[i] = float(output.pred_score.item())
            common[i] = runner.common(output)[0,0].cpu().numpy()
            native[i] = output.anomaly_map[0,0].cpu().numpy()
    if not (np.isfinite(common).all() and np.isfinite(native).all() and np.isfinite(image).all()):
        raise ValueError('Nonfinite evaluation evidence')
    atomic_file(staging/'predictions.npz',lambda f:np.savez(
        f,paths=np.asarray(paths),image=image,common=common,native=native,
    ))
    finish(path,staging,owner,{
        'paths':paths,'thresholds':calibration['thresholds'],'bank_sha256':calibration['bank_sha256'],
        'calibration_receipt_sha256':digest(ROOT/'calibration'/key(category,size)/'receipt.json'),
        'wall_seconds':time.perf_counter()-start,'started_at_utc':began,'completed_at_utc':utc(),
    })


def bench_frame(runner, source, name, cuts):
    torch.cuda.synchronize()
    start = time.perf_counter()
    decoded = load_image(source,name,runner.size)
    x = torch.from_numpy(decoded).unsqueeze(0).cuda()
    torch.cuda.synchronize()
    model_start = time.perf_counter()
    output = runner.forward(x)
    torch.cuda.synchronize()
    model_end = time.perf_counter()
    amap = runner.common(output)[0,0].cpu().numpy()
    score = float(output.pred_score.item())
    if not np.isfinite(amap).all():
        raise ValueError('Nonfinite benchmark map')
    _ = amap>cuts['common'],score>cuts['image']
    return {'native_forward_ms':1000*(model_end-model_start),'end_to_end_ms':1000*(time.perf_counter()-start)}


def run_benchmark(category, case, calibrations, manifest):
    path = ROOT/'benchmark'/category
    stage = path.with_suffix('.staging')
    if path.exists():
        if inspect_stage(path) is None:
            raise ValueError('Unsealed benchmark')
        return
    stage.mkdir(parents=True)
    start = time.perf_counter()
    order = ORDERS[CATEGORIES.index(category)]
    names = case['splits']['train'][:5]
    source = SOURCE/'dataset'
    for name in names:
        if digest(source/name)!=manifest['inputs'][str(source/name)]:
            raise ValueError('Benchmark input identity changed')
    for size in SIZES:
        for name in names:
            load_image(source,name,size)
    blocks = []
    for block,size in enumerate(order):
        if size!=256 and (category,size) not in calibrations:
            continue
        cut = (calibrations[(category,size)]['thresholds'] if size!=256 else
               {'common':case['reference']['thresholds']['pixel'],'image':case['reference']['thresholds']['image']})
        with Runner(category,size,case) as runner, torch.inference_mode():
            for i in range(10):
                bench_frame(runner,source,names[i%5],cut)
            torch.cuda.reset_peak_memory_stats()
            samples = [bench_frame(runner,source,names[i%5],cut) for i in range(25)]
            blocks.append({'block':block,'size':size,'sample_times':samples,'cuda_memory':pc.memory()})
    owner = {'category':category,'stage':'benchmark','protocol_sha256':digest(ROOT/'protocol.json')}
    finish(path,stage,owner,{'order':order,'paths':names,'blocks':blocks,'wall_seconds':time.perf_counter()-start})


def freeze_evaluation():
    path = ROOT/'evaluation-protocol.json'
    evidence = {'protocol_sha256':digest(ROOT/'protocol.json'),'benchmark_order':dict(zip(CATEGORIES,ORDERS)),
                'driver_sha256':digest(__file__),'common_threshold_grid':256,
                'all_candidate_calibrations_before_test':True}
    if not path.exists():
        atomic_json(path,evidence)
    elif read(path)!=json.loads(json.dumps(evidence)):
        raise ValueError('Frozen Task 015 evaluation driver changed')


def resource_block(category, size, stage, error):
    atomic_json(ROOT/'blocked'/f'{key(category,size)}-{stage}.json',{
        'category':category,'size':size,'stage':stage,'reason':str(error),'at_utc':utc(),
    })
    torch.cuda.empty_cache()


def main():
    with lease():
        start = time.perf_counter()
        configure_cuda()
        admission()
        plan,manifest = read_protocol()
        freeze_evaluation()
        fitted = read(ROOT/'fit-run.json')['configurations']
        jobs = [(c,s) for c in CATEGORIES for s in CANDIDATES if fitted[key(c,s)]=='COMPLETE']
        calibrations = {}
        for c,s in jobs:
            print('CALIBRATE',key(c,s),utc(),flush=True)
            try:
                calibrations[(c,s)] = run_calibration(c,s,plan['categories'][c],manifest)
            except (MemoryError,torch.cuda.OutOfMemoryError) as error:
                resource_block(c,s,'calibration',error)
        gate = ROOT/'calibration-gate.json'
        receipts = {key(c,s):digest(ROOT/'calibration'/key(c,s)/'receipt.json') for c,s in calibrations}
        if gate.exists():
            if read(gate)['completed']!=receipts:
                raise ValueError('Normal calibration receipts differ from the test admission gate')
        else:
            if (ROOT/'evaluation').exists():
                raise ValueError('Held-out evidence predates the admit receipt')
            atomic_json(gate,{'at_utc':utc(),'completed':receipts,'held_out_unseen_by_this_run_before_gate':True})
        finished = {}
        for (c,s),cal in calibrations.items():
            print('EVALUATE',key(c,s),utc(),flush=True)
            try:
                run_test(c,s,plan['categories'][c],manifest,cal)
            except (MemoryError,torch.cuda.OutOfMemoryError) as error:
                resource_block(c,s,'evaluation',error)
            else:
                finished[(c,s)] = cal
        for c in CATEGORIES:
            print('BENCHMARK',c,utc(),flush=True)
            run_benchmark(c,plan['categories'][c],finished,manifest)
        atomic_json(ROOT/'evaluation-run.json',{'wall_seconds':time.perf_counter()-start,
                    'jobs':[key(c,s) for c,s in finished],'at_utc':utc()})


if __name__ == '__main__':
    main()
