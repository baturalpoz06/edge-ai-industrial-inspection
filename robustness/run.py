"""Frozen-protocol serial CUDA study runner; successful stages are verified and reused."""
import argparse
import datetime
import fcntl
import json
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
from dashboard.lease import BackendLease
from inspection.registry import REPO,SOURCE
from robustness.reference import Reference
from robustness.state import initialize,read,check_all_inputs,check_sources,resources,write_progress,owner
from robustness.study import clean_reference,run_condition,already_complete,validate_stage,status
from multicategory.state import digest,atomic_json,inspect_stage,seal,publish,Inconsistent


def parity(root,m,c):
    info=m['categories'][c];final=Path(root)/'parity'/c;stage=final.with_name(c+'.staging');own=owner(root,c,'parity')
    def validate(path):
        r=read(path/'result.json');indices=[next(i for i,x in enumerate(info['rows']) if x['label']==label) for label in [0,1]]
        if r['identity']!=info['identity'] or [x['index'] for x in r['samples']]!=indices:raise Inconsistent('Parity sample/model identity changed')
        p=m['protocol']['parity']
        if any(x['score_absolute_difference']>p['score_atol'] or x['map_max_absolute_difference']>p['map_atol'] for x in r['samples']):raise Inconsistent('Clean parity outside frozen tolerance')
    r=inspect_stage(final)
    if final.exists() and r is None:raise Inconsistent('Published parity lacks receipt')
    if r is not None:
        if any(r.get(k)!=v for k,v in own.items()):raise Inconsistent('Wrong parity owner')
        validate(final);return False
    r=inspect_stage(stage)
    if r is not None:
        if any(r.get(k)!=v for k,v in own.items()):raise Inconsistent('Wrong staged parity owner')
        validate(stage);publish(stage,final);return False
    if stage.exists():stage.rename(stage.with_name(stage.name+'.incomplete-'+str(time.time_ns())))
    stage.mkdir(parents=True);ref=Reference(c,info['entry'],info['identity'])
    from inspection.service import InspectionService,prepare,decode
    samples=[];service=None
    try:
        service=InspectionService(c)
        if service.identity!=info['identity']:raise Inconsistent('Loaded parity service differs from frozen model/config')
        for label in [0,1]:
            i=next(i for i,r in enumerate(info['rows']) if r['label']==label);row=info['rows'][i];image=SOURCE/'dataset'/row['path']
            if digest(image)!=row['image_sha256']:raise Inconsistent('Parity source image changed')
            rgb=decode(image);resized=np.array(Image.fromarray(rgb).resize((256,256),Image.Resampling.BILINEAR))
            if not np.array_equal(prepare(rgb),prepare(resized)):raise Inconsistent('Frozen preprocess order not equivalent')
            p=service.predict(resized);a,gt,s=ref.sample(i)
            sd=abs(p['score']-s);md=float(np.max(np.abs(p['anomaly_map']-a)))
            samples.append({'index':i,'path':row['path'],'input_sha256':row['image_sha256'],'score_absolute_difference':sd,'map_max_absolute_difference':md})
        atomic_json(stage/'result.json',{'identity':info['identity'],'samples':samples,'fresh_clean_calls':2,'scope':'Deterministic implementation sanity only; no all-clean reevaluation'})
        validate(stage)
    finally:
        if service is not None:
            cleanup=service.close()
            if not cleanup['ok']:raise RuntimeError('Parity CUDA cleanup failed: '+cleanup.get('error','unknown'))
    seal(stage,own);publish(stage,final);print('CLEAN PARITY',c,'passed',flush=True);return True


def run(root,prepare_only=False,parity_only=False,verify_only=False,retry_failed=False):
    root=Path(root)
    if Path.cwd().resolve()!=REPO or not root.resolve().is_relative_to((REPO/'outputs/task012').resolve()):raise ValueError('Run from repository root; task output stays within outputs/task012/')
    root.mkdir(parents=True,exist_ok=True)
    with (root/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m=initialize(root);check_all_inputs(m)
        if prepare_only:
            for c in m['categories']:clean_reference(root,m,c)
            write_progress(root,m);print('FROZEN protocol/input identities',digest(root/'manifest.json'),flush=True);return
        if verify_only:
            complete=0
            for c in m['categories']:
                for spec in ['clean']+[x['id'] for x in m['protocol']['conditions']]:
                    if not already_complete(root,m,c,spec):raise Inconsistent('Incomplete '+c+'/'+spec)
                    complete+=1
            write_progress(root,m)
            print('VERIFIED',complete,'completed category-conditions; no inference',flush=True);return
        with BackendLease():
            resources(root,need_gpu=True)
            cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
            for c in m['categories']:clean_reference(root,m,c)
            write_progress(root,m)
            for c in m['categories']:parity(root,m,c)
            if parity_only:
                print('All15 clean parity gates passed; no perturbed inference yet',flush=True);return
            from inspection.service import InspectionService,decode
            for c,info in m['categories'].items():
                pending=[x for x in m['protocol']['conditions'] if not already_complete(root,m,c,x['id'])]
                if not pending:continue
                check_sources(m);resources(root,need_gpu=True);service=None;started=time.perf_counter();cleanup=None;init_seconds=None;warm_seconds=None
                try:
                    service=InspectionService(c);init_seconds=time.perf_counter()-started
                    if service.identity!=info['identity']:raise Inconsistent('Loaded study service differs from frozen model/config')
                    warm=SOURCE/'dataset'/info['warmup_path']
                    if digest(warm)!=info['warmup_sha256']:raise Inconsistent('Warmup image changed')
                    rgb=decode(warm);warm_started=time.perf_counter()
                    for _ in range(m['protocol']['warmup']['calls_per_category_worker']):service.predict(rgb)
                    warm_seconds=time.perf_counter()-warm_started
                    ref=Reference(c,info['entry'],info['identity'])
                    for spec in pending:
                        run_condition(root,m,c,spec,service,ref,retry_failed);write_progress(root,m)
                finally:
                    if service is not None:
                        cleanup=service.close()
                        atomic_json(root/'logs'/f'{c}-runtime-{time.time_ns()}.json',{'category':c,'identity':info['identity'],'initialization_seconds':init_seconds,
                            'warmup_seconds':warm_seconds,'worker_seconds':time.perf_counter()-started,'cleanup':cleanup})
                        if not cleanup['ok']:raise RuntimeError('CUDA cleanup failed: '+cleanup.get('error','unknown'))
            write_progress(root,m)
            if read(root/'progress.json')['completed_category_conditions']!=165:raise Inconsistent('Completion matrix incomplete')
            print('STUDY COMPLETE 165 category-conditions; 150 new stress conditions,15 reused clean references',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('outputs/task012'))
    group=p.add_mutually_exclusive_group();group.add_argument('--prepare',action='store_true');group.add_argument('--parity-only',action='store_true');group.add_argument('--verify-only',action='store_true')
    p.add_argument('--retry-failed',action='store_true');args=p.parse_args()
    try:run(args.root,args.prepare,args.parity_only,args.verify_only,args.retry_failed)
    except BaseException as error:
        if (args.root/'manifest.json').exists():write_progress(args.root,read(args.root/'manifest.json'))
        if args.root.exists():atomic_json(args.root/'failures'/f'{time.time_ns()}.json',{'at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'type':type(error).__name__,'message':str(error),'scope':'Stop safely; do not overwrite completed condition artifacts'})
        raise


if __name__=='__main__':main()
