"""Balanced same-session CUDA timings on identical fitting-normal input sequences."""
import datetime,json,subprocess,time,uuid
import numpy as np
import torch
from PIL import Image
from baseline.data import preprocess
from inspection.service import InspectionService,decode
from inspection.registry import SOURCE,TASK
from multicategory.state import atomic_json,seal,publish,Inconsistent,digest
from supersimple.evaluate import Service,start_stage,stage_paths
from supersimple.state import ROOT,read,complete,status,owner,resource


def gpu_snapshot():
    try:return subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,pstate,clocks.sm,memory.used','--format=csv,noheader'],text=True).strip()
    except (OSError,subprocess.CalledProcessError):return None


def timing_from_stamps(t):
    if len(t)!=6 or not np.isfinite(t).all() or np.any(np.diff(t)<0):raise ValueError('Invalid benchmark stage clock')
    return {'decode_ms':(t[1]-t[0])*1000,'preprocessing_ms':(t[2]-t[1])*1000,'h2d_ms':(t[3]-t[2])*1000,'model_ms':(t[4]-t[3])*1000,'postprocessing_ms':(t[5]-t[4])*1000,'processing_ms':(t[5]-t[1])*1000,'end_to_end_ms':(t[5]-t[0])*1000}


def timed_frame(service,kind,path):
    native=service.module.model if kind=='supersimplenet' else service.model
    thresholds=service.thresholds if kind=='supersimplenet' else service.identity['thresholds']
    if native.training or not next(native.parameters()).is_cuda:raise RuntimeError('Benchmark requires eval CUDA model')
    torch.cuda.synchronize();times=[time.perf_counter()];rgb=decode(path);times.append(time.perf_counter())
    cpu=torch.from_numpy(preprocess(Image.fromarray(rgb),256)).unsqueeze(0);times.append(time.perf_counter());x=cpu.cuda();torch.cuda.synchronize();times.append(time.perf_counter())
    # Identical timed native-forward scope for both verified architectures.
    # Service-specific validation wrappers are intentionally outside this path.
    with torch.inference_mode():out=native(x)
    torch.cuda.synchronize();times.append(time.perf_counter());score=float(out.pred_score.cpu().item());amap=out.anomaly_map[0,0].cpu().numpy().copy()
    if amap.shape!=(256,256) or not np.isfinite(score) or not np.isfinite(amap).all():raise FloatingPointError('Benchmark prediction invalid')
    decision=score>thresholds['image'];mask=amap>thresholds['pixel'];times.append(time.perf_counter())
    return timing_from_stamps(times)


def benchmark(m,c,index):
    if complete(c,'benchmark'):validate_benchmark(m,c);status(c,'benchmark','COMPLETED');return False
    stage=start_stage(c,'benchmark',lambda p:validate_benchmark(m,c,p))
    if stage is None:validate_benchmark(m,c);return False
    order=['supersimplenet','patchcore','patchcore','supersimplenet'] if index%2==0 else ['patchcore','supersimplenet','supersimplenet','patchcore']
    names=m['categories'][c]['train'][:10];thresholds=read(ROOT/'categories'/c/'calibration/result.json')['thresholds'];session=str(uuid.uuid4())
    # All blocks must complete in one session. On interruption, explicitly retain
    # the unfinished attempt and restart timings; never mix unrelated sessions.
    records=[];blocks=[]
    for name in names:
        if digest(SOURCE/'dataset'/name)!=m['inputs'][str(SOURCE/'dataset'/name)]:raise Inconsistent('Benchmark fitting input changed')
        decode(SOURCE/'dataset'/name)
    for block,kind in enumerate(order):
        resource(True);before=gpu_snapshot();service=Service(m,c,thresholds) if kind=='supersimplenet' else InspectionService(c)
        try:
            for i in range(10):timed_frame(service,kind,SOURCE/'dataset'/names[i%len(names)])
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();data=[]
            for i in range(50):
                name=names[i%len(names)];times=timed_frame(service,kind,SOURCE/'dataset'/name)
                row={'block':block,'index':i,'model':kind,'path':name,'timing':times};data.append(row);records.append(row)
            identity={'checkpoint_sha256':service.model_sha256,'thresholds':service.thresholds} if kind=='supersimplenet' else {'checkpoint_sha256':service.identity['checkpoint_sha256'],'thresholds':service.identity['thresholds']}
            blocks.append({'session':session,'block':block,'model':kind,'model_identity':identity,'temperature_state_before':before,'temperature_state_after':gpu_snapshot(),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'samples':data})
        finally:service.close()
        atomic_json(stage/f'block-{session}-{block}.json',blocks[-1]);print('BENCHMARK',c,kind,block,'/4',flush=True)
    summaries={}
    for kind in ['supersimplenet','patchcore']:
        rows=[r for r in records if r['model']==kind];summaries[kind]={k:{'mean':float(np.mean(v:=[r['timing'][k] for r in rows])),'median':float(np.median(v)),'p95':float(np.quantile(v,.95))} for k in rows[0]['timing']}
    atomic_json(stage/'result.json',{'owner':owner(c,'benchmark'),'session':session,'recorded_at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'order':order,'paths':names,'blocks':blocks,'samples':records,'summary':summaries,'repetitions_per_model':100,'warmup_per_block':10,'batch_size':1,'input_shape':[1,3,256,256],'precision':'float32 IEEE','scope':'Same-session balanced ABBA/BAAB, identical cyclic fitting images; warm file cache, synchronized CUDA; historical PaDiM timings not paired'})
    seal(stage,owner(c,'benchmark'));publish(stage,stage_paths(c,'benchmark')[0]);status(c,'benchmark','COMPLETED');return True


def validate_benchmark(m,c,path=None):
    path=path if path is not None else ROOT/'categories'/c/'benchmark';r=read(path/'result.json')
    if r['owner']!=owner(c,'benchmark'):raise Inconsistent('Benchmark result owner mismatch')
    if len(r['samples'])!=200 or len(r['blocks'])!=4 or r['paths']!=m['categories'][c]['train'][:10]:raise Inconsistent('Benchmark count/input mismatch')
    expected=['supersimplenet','patchcore','patchcore','supersimplenet'] if list(m['categories']).index(c)%2==0 else ['patchcore','supersimplenet','supersimplenet','patchcore']
    if r['order']!=expected or not isinstance(r['session'],str) or not r['session']:raise Inconsistent('Benchmark order/session mismatch')
    pc=read(TASK/'experiments'/c/'patchcore/fit/result.json')['model_sha256'];ssn=read(ROOT/'categories'/c/'train/result.json')['model_sha256']
    identities={'patchcore':pc,'supersimplenet':ssn}
    thresholds={'patchcore':{k:read(TASK/'experiments'/c/'patchcore/calibration/result.json')['thresholds'][k] for k in ['image','pixel']},'supersimplenet':read(ROOT/'categories'/c/'calibration/result.json')['thresholds']}
    flattened=[]
    for number,block in enumerate(r['blocks']):
        if block['session']!=r['session'] or block['block']!=number or block['model']!=expected[number] or block['model_identity']['checkpoint_sha256']!=identities[block['model']] or len(block['samples'])!=50:raise Inconsistent('Benchmark block/model identity mismatch')
        if block['model_identity']['thresholds']!=thresholds[block['model']]:raise Inconsistent('Benchmark threshold identity mismatch')
        for i,row in enumerate(block['samples']):
            if row['block']!=number or row['index']!=i or row['model']!=expected[number] or row['path']!=r['paths'][i%len(r['paths'])]:raise Inconsistent('Benchmark sequence mismatch')
        flattened+=block['samples']
    if flattened!=r['samples']:raise Inconsistent('Benchmark block/global samples mismatch')
    for kind in ['supersimplenet','patchcore']:
        rows=[x for x in r['samples'] if x['model']==kind]
        if len(rows)!=100:raise Inconsistent('Benchmark model sample count mismatch')
        for k in rows[0]['timing']:
            values=np.array([x['timing'][k] for x in rows])
            if not np.isfinite(values).all() or np.any(values<0):raise Inconsistent('Benchmark nonfinite/negative stage timing')
            for stat,v in [('mean',np.mean(values)),('median',np.median(values)),('p95',np.quantile(values,.95))]:
                if abs(float(v)-r['summary'][kind][k][stat])>1e-9:raise Inconsistent('Benchmark summary mismatch')
        for row in rows:
            t=row['timing'];parts=sum(t[k] for k in ['preprocessing_ms','h2d_ms','model_ms','postprocessing_ms'])
            if abs(parts-t['processing_ms'])>1e-6 or t['end_to_end_ms']+1e-6<t['processing_ms']+t['decode_ms']:raise Inconsistent('Benchmark stage duration semantics mismatch')
