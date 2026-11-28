"""Sequential matched runtime captures on the original PatchCore 512 route."""
from contextlib import contextmanager
import gc
import hashlib
import io
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from inspection.service import decode
from dashboard.lease import BackendLease
from high_resolution_patchcore.runtime import admission,configure_cuda,pc,torch
from multicategory.state import atomic_json,digest
from quality_supervisor.corruption import apply,prepare512
from quality_supervisor.model import FrozenPatchCore512,frozen_quality
from quality_supervisor.protocol import (CATEGORIES,GPU_LIMIT,REF,ROOT,available,check,finish,
                                        freeze,lock,owner,read,sealed_file,source,stage,utc)
from quality_supervisor.service import QualitySupervisor


def mask_hash(mask):
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def compare_prediction(pred,score,m,cut):
    if pred.anomaly_score!=score or not np.array_equal(pred.mask,m>cut) or not np.array_equal(pred.score_map,m):
        raise ArithmeticError('Exact accepted-image map/score parity failed')


@contextmanager
def worker():
    with lock(),BackendLease():
        gate=read(ROOT/'calibration-gate.json')
        if gate['quality_freeze_sha256']!=digest(ROOT/'quality-freeze.json'):
            raise ValueError('Quality freeze differs from finalized calibration')
        prior=sum(read(f)['seconds'] for f in (ROOT/'workers').glob('*/receipt.json'))
        if prior>=GPU_LIMIT:
            raise MemoryError('GPU time budget exhausted')
        t=time.perf_counter()
        configure_cuda()
        cv2.setNumThreads(1)
        info=admission()
        directory=ROOT/'workers'/str(time.time_ns())
        atomic_json(directory/'started.json',{'utc':utc(),'resources':info})
        def bound():
            if prior+time.perf_counter()-t>=GPU_LIMIT:
                raise MemoryError('60-minute cumulative CUDA worker ceiling')
        success=False
        try:
            yield bound
            success=True
        finally:
            atomic_json(directory/'receipt.json',{'utc':utc(),'seconds':time.perf_counter()-t,'success':success})


def exact_clean(c,plan,model,supervisor,frames,bound):
    ident=owner('clean-policy-with-exact-reference-parity',c,'clean')
    final,tmp=stage(f'captures/{c}/clean',ident)
    if tmp is None:
        return
    t=time.perf_counter()
    names=plan['categories'][c]['test']
    anchor,h=sealed_file(REF/'evaluation'/f'{c}-512','predictions.npz')
    with np.load(anchor,allow_pickle=False) as arr:
        if arr['paths'].tolist()!=names:
            raise ValueError('Frozen clean score order differs')
        scores,saved=arr['image'],arr['common']
    result=[]
    accepted=0
    for p,frame,s,m in zip(names,frames,scores,saved,strict=True):
        bound()
        calls=model.calls
        outcome=supervisor.inspect(frame)
        passed=outcome.raw is not None
        if passed:
            compare_prediction(outcome.raw,float(s),m,model.thresholds['common'])
            accepted+=1
        if model.calls-calls!=int(passed):
            raise ArithmeticError('Unexpected operational CUDA call')
        result.append({'path':p,'policy':outcome.as_dict(),'diagnostic_score':float(s),
            'diagnostic_image_decision':'ANOMALY' if s>model.thresholds['image'] else 'NORMAL',
            'operational_mask_sha256':mask_hash(outcome.raw.mask) if passed else None,'acquisition':apply(frame,None,c,p)[1]})
    finish(final,tmp,ident,{'paths':names,'records':result,'accepted_exact_parity':accepted,
           'archived_clean_maps':str(anchor),'archived_clean_sha256':h,
           'calibration_gate_sha256':digest(ROOT/'calibration-gate.json'),'utc':utc(),'seconds':time.perf_counter()-t})
    print('CLEAN PARITY SEALED',c,accepted,flush=True)


def perturbed(c,condition,plan,model,supervisor,frames,bound):
    ident=owner('corrupted-diagnostics-and-policy',c,condition)
    final,tmp=stage(f'captures/{c}/{condition}',ident)
    if tmp is None:
        return
    t=time.perf_counter()
    names=plan['categories'][c]['test']
    n=len(names)
    spec=plan['conditions'][condition]
    available(n*270000)
    maps=np.lib.format.open_memmap(tmp/'maps.npy',mode='w+',dtype=np.float32,shape=(n,256,256))
    rows=[]
    parity=None
    calls_audit={'accepted_operational_calls':0,'rejected_operational_calls':0,'rejected_offline_calls':0}
    for i,(p,source_rgb) in enumerate(zip(names,frames,strict=True)):
        bound()
        frame,q=apply(source_rgb,spec,c,p)
        calls=model.calls
        outcome=supervisor.inspect(frame)
        passed=outcome.raw is not None
        if model.calls-calls!=int(passed):
            raise ArithmeticError('Quality gate called the frozen model on a rejected frame')
        if passed:
            calls_audit['accepted_operational_calls']+=1
            raw=outcome.raw
            if parity is None:
                independent=model.predict(frame)
                compare_prediction(independent,raw.anomaly_score,raw.score_map,model.thresholds['common'])
                if independent.image_decision!=raw.image_decision:
                    raise ArithmeticError('Image decision changed on accepted parity replay')
                parity={'path':p,'score':raw.anomaly_score,'map_exact':True,'mask_exact':True}
        else:
            if outcome.quality_status!='REJECTED':
                raise ValueError('Synthetic valid frame produced invalid quality result')
            raw=model.predict(frame)
            calls_audit['rejected_offline_calls']+=1
        maps[i]=raw.score_map
        rows.append({'path':p,'acquisition':q,'diagnostic_score':raw.anomaly_score,
                    'diagnostic_image_decision':raw.image_decision,'diagnostic_model_time_ms':raw.timing_ms['model_total_ms'],
                    'operational_mask_sha256':mask_hash(raw.mask) if passed else None,'policy':outcome.as_dict()})
    maps.flush()
    finish(final,tmp,ident,{'paths':names,'records':rows,'independent_accepted_replay':parity,
         'calls':calls_audit,'calibration_gate_sha256':digest(ROOT/'calibration-gate.json'),
         'utc':utc(),'seconds':time.perf_counter()-t})
    print('CORRUPTION SEALED',c,condition,calls_audit['rejected_offline_calls'],flush=True)


def rss():
    return {line.split(':')[0]:int(line.split()[1])*1024
            for line in Path('/proc/self/status').read_text().splitlines() if line.startswith(('VmRSS:','VmHWM:'))}


def encode(rgb):
    with io.BytesIO() as stream:
        Image.fromarray(rgb).save(stream,format='PNG',compress_level=1)
        return stream.getvalue()


def decode_png(data):
    with Image.open(io.BytesIO(data)) as im:
        return np.array(im.convert('RGB'))


def bench(c,plan,model,supervisor,bound):
    ident=owner('matched-edge-performance',c)
    final,tmp=stage(f'benchmark/{c}',ident)
    if tmp is None:
        return
    t=time.perf_counter()
    examples=[]
    for p in plan['categories'][c]['benchmark']:
        original=prepare512(decode(source(p,plan)))
        for id in ('clean','blur_fov2','jpeg_70'):
            a,e=apply(original,plan['conditions'].get(id),c,p)
            examples.append((p,id,encode(a),e['rgb_sha256']))
    if len(examples)!=15:
        raise ValueError('Benchmark identities differ')
    blocks=[]
    for arm in 'ABBA':
        bound()
        rows=[]
        for i in range(40):
            p,k,b,h=examples[i%len(examples)]
            t0=time.perf_counter()
            frame=decode_png(b)
            t1=time.perf_counter()
            calls=model.calls
            if arm=='A':
                decision=model.predict(frame)
                timing=decision.timing_ms
                status='ACCEPTED'
            else:
                decision=supervisor.inspect(frame)
                timing=decision.timing_ms
                status=decision.quality_status
            t2=time.perf_counter()
            if model.calls-calls!=int(status=='ACCEPTED'):
                raise ArithmeticError('Unexpected model call count in timed path')
            if i>=10:
                rows.append({'path':p,'condition':k,'image_decode_ms':1000*(t1-t0),
                             'end_to_end_ms':1000*(t2-t0),'quality_status':status,
                             'cuda_calls':model.calls-calls,'rgb_sha256':h,
                             **{key:v for key,v in timing.items() if key!='total_ms'}})
            elif i==9:
                torch.cuda.reset_peak_memory_stats()
        blocks.append({'arm':arm,'measurements':rows,'cuda_memory':pc.memory(),'cpu_memory':rss()})
    finish(final,tmp,ident,{'blocks':blocks,'warmup_per_block':10,'measured_per_block':30,
        'frame_scope':'Identically encoded in-memory PNG 512 rasters; includes decode, excludes offline synthetic generation, file I/O and diagnostic passes. Model resident throughout.',
        'cases':[{'path':p,'condition':k,'rgb_sha256':h} for p,k,_,h in examples],
        'seconds':time.perf_counter()-t})
    print('BENCHMARK SEALED',c,flush=True)


def main():
    plan=freeze()
    with worker() as bound,torch.inference_mode():
        for c in CATEGORIES:
            bound()
            profile,threshold=frozen_quality(c)
            model=FrozenPatchCore512(c)
            try:
                supervisor=QualitySupervisor(c,profile,threshold,model.predict)
                paths=plan['categories'][c]['test']
                frames=[prepare512(decode(source(p,plan))) for p in paths]
                exact_clean(c,plan,model,supervisor,frames,bound)
                for name in plan['conditions']:
                    perturbed(c,name,plan,model,supervisor,frames,bound)
                bench(c,plan,model,supervisor,bound)
            finally:
                model.close()
                del model
                gc.collect()
                torch.cuda.empty_cache()
        atomic_json(ROOT/'gpu-complete.json',{'complete':True,'utc':utc(),
                         'calibration_gate_sha256':digest(ROOT/'calibration-gate.json'),
                         'scoring_sha256':{str(p):digest(p) for p in (
                           Path('quality_supervisor/quality.py'),Path('quality_supervisor/service.py'),
                           Path('quality_supervisor/model.py'),Path('quality_supervisor/corruption.py'),Path(__file__))}})


if __name__=='__main__':
    main()
