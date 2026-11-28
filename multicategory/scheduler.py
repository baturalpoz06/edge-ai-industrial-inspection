"""Crash-safe serial scheduler. Resume inspects durable stage receipts, never file presence alone."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid
from baseline.data import assert_no_content_leakage,verify_inputs
from multicategory.protocol import CATEGORIES,MODELS,STAGES,SOURCE,BOTTLE,split_category,benchmark_order,numerical_sources,aggregate
from multicategory.state import atomic_json,digest,inspect_stage,seal,publish,Inconsistent,capacity,tree_bytes,bound_stage,durable_mkdir,worker_failure_class

RESUME='MPLCONFIGDIR=/tmp/task007-mpl .venv/bin/python -B -m multicategory.scheduler --root outputs/task007'


def read(p):return json.loads(Path(p).read_text())


def now():return datetime.datetime.now(datetime.UTC).isoformat()


def initialize(root):
    frozen=root/'frozen';staging=root/'manifest.staging'
    if not frozen.exists() and inspect_stage(staging) is not None:publish(staging,frozen)
    if frozen.exists():
        if inspect_stage(frozen) is None:raise Inconsistent('Frozen manifest bundle missing receipt')
        authoritative=frozen/'manifest.json';expected=digest(authoritative)
        if (root/'manifest.json').exists() and digest(root/'manifest.json')!=expected:raise Inconsistent('Manifest differs from immutable bundle')
        if not (root/'manifest.json').exists():atomic_json(root/'manifest.json',read(authoritative))
        if (root/'manifest-identity.json').exists() and read(root/'manifest-identity.json')['sha256']!=expected:raise Inconsistent('Manifest identity changed')
        atomic_json(root/'manifest-identity.json',{'sha256':expected})
        return read(authoritative)
    if (root/'manifest.json').exists():raise Inconsistent('Manifest without immutable bundle')
    if staging.exists():
        os.rename(staging,root/f'manifest.incomplete-{time.time_ns()}')
        from multicategory.state import sync_dir
        sync_dir(root)
    durable_mkdir(root)
    validation=read(SOURCE/'dataset-validation.json');prior=read(SOURCE/'run/frozen.json')
    if digest(SOURCE/'dataset-validation.json')!=prior['dataset_validation_sha256'] or validation['status']!='passed':raise Inconsistent('Task005 validation changed')
    # Rehash all original data once at task admission, including masks and licenses.
    verify_inputs(SOURCE/'dataset',validation['files'],[r['path'] for r in validation['files']])
    experiments={}
    for index,category in enumerate(CATEGORIES):
        normal=sorted(r['path'] for r in validation['files'] if r['path'].startswith(category+'/train/good/'))
        train,cal=split_category(normal,category,(prior['train'],prior['calibration']) if category=='bottle' else None)
        test=sorted(r['path'] for r in validation['files'] if r['path'].startswith(category+'/test/'))
        if category=='bottle' and test!=prior['test']:raise Inconsistent('Bottle test identity changed')
        assert_no_content_leakage(validation['decoded_duplicate_groups'],train,cal)
        assert_no_content_leakage(validation['decoded_duplicate_groups'],train+cal,test)
        for kind in MODELS:
            config=read('configs/task005.json' if kind=='patchcore' else 'padim_baseline/config.json');config['category']=category
            experiments[category+'/'+kind]={'category':category,'model':kind,'group':'ABC'[index//5],'train':train,'calibration':cal,'test':test,'config':config,'config_sha256':__import__('hashlib').sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()}
    preservation=read('docs/evidence/TASK_006B/preservation-before.json')
    for name,r in read('docs/evidence/TASK_006B/artifact-inventory.json').items():preservation[name]=r['sha256']
    for p in Path('docs/evidence/TASK_006B').rglob('*'):
        if p.is_file():preservation[str(p)]=digest(p)
    for name,expected in preservation.items():
        if digest(Path(name))!=expected:raise Inconsistent('Preservation mismatch '+name)
    inputs={str(SOURCE/'dataset-validation.json'):digest(SOURCE/'dataset-validation.json'),str(SOURCE/'weights/wide_resnet50_2-95faca4d.pth'):digest(SOURCE/'weights/wide_resnet50_2-95faca4d.pth')}
    for kind in MODELS:
        for name in ['fit.json','frozen.json','evaluation.json','raw-predictions.npz','memory-bank.pt' if kind=='patchcore' else 'statistics.pt']:
            p=BOTTLE[kind]/name;inputs[str(p)]=digest(p)
    manifest={'schema':1,'created_at_utc':now(),'experiments':experiments,'categories':CATEGORIES,'benchmark_order':{c:benchmark_order(i) for i,c in enumerate(CATEGORIES)},'numerical_sources':numerical_sources(),'execution_sources_initial':{str(p):digest(p) for p in Path('multicategory').glob('*.py')},'inputs':inputs,'preservation':preservation,'disk_ceiling_bytes':12*1024**3,'protocol':{'seed':42,'size':256,'batch_size':1,'normal_quantile':.95,'fit_rule':'N-floor(.2*N), SHA256(seed:path)','padim_features':100,'padim_covariance_regularization':.01001,'padim_location_chunk':256,'patchcore_coreset':.01,'patchcore_neighbors':9,'gpu_jobs':1,'warmup':10,'iterations':100,'benchmark_order':'category index alternating model-first; 8 PC-first and7 PaDiM-first','failure_retries':'no automatic failed fit retries; explicit --retry-failed only after diagnosis; interrupted unfinished stages recover by receipts','data_validation':'all original dataset file SHA256 reverified before freeze; prior full decode/duplicate audit reused'},'git_status':subprocess.check_output(['git','status','--short'],text=True),'dependencies':subprocess.check_output([sys.executable,'-B','-c',"import importlib.metadata as m,json;print(json.dumps({x:m.version(x) for x in ['torch','torchvision','anomalib','numpy','scikit-learn','pillow']}))"],text=True)}
    durable_mkdir(staging)
    atomic_json(staging/'manifest.json',manifest)
    seal(staging,{'kind':'frozen_task007_manifest'})
    publish(staging,frozen)
    atomic_json(root/'manifest.json',manifest)
    atomic_json(root/'manifest-identity.json',{'sha256':digest(root/'manifest.json')})
    return manifest


def validate_completed(exp):
    manifest_hash=digest(exp.parents[2]/'manifest.json');category,model=exp.parent.name,exp.name
    for stage in STAGES:
        if bound_stage(exp/stage,manifest_hash,category,model,stage) is None:raise Inconsistent('COMPLETED record missing stage '+str(exp/stage))
    record=read(exp/'record.json')
    if record.get('manifest_sha256')!=manifest_hash:raise Inconsistent('Completion belongs to changed manifest')
    expected={s:digest(exp/s/'receipt.json') for s in STAGES}
    if record['stage_receipts']!=expected:raise Inconsistent('Completion receipt changed')
    # External Bottle references are not duplicated; keep their exact original identities.
    fitted=read(exp/'fit/result.json')
    if 'external_model' in fitted and digest(Path(fitted['external_model']))!=fitted['model_sha256']:raise Inconsistent('Original model reference changed')
    return record


def reconcile_status(exp):
    if read(exp/'record.json')['status']!='COMPLETED':return
    path=exp/'status.json'
    if path.exists() and read(path).get('status')=='COMPLETED':return
    if path.exists():atomic_json(exp/f'status-history-{time.time_ns()}.json',read(path))
    atomic_json(path,{'status':'COMPLETED','stage':'finalization','worker_exited':True,'authoritative_record':'record.json','reconciled_at_utc':now()})


def progress(root,manifest,current=None):
    rows={}
    for key in manifest['experiments']:
        exp=root/'experiments'/key
        rows[key]=read(exp/'record.json') if (exp/'record.json').exists() else {'status':'NOT_STARTED'}
        if rows[key]['status']=='COMPLETED':
            validate_completed(exp);reconcile_status(exp)
    completed=sum(r['status']=='COMPLETED' for r in rows.values())
    current_stage=read(root/'experiments'/current/'status.json').get('stage') if current and (root/'experiments'/current/'status.json').exists() else None
    record={'updated_at_utc':now(),'completed':completed,'target':30,'current':current,'current_stage':current_stage,'current_group':manifest['experiments'][current]['group'] if current else None,'disk_bytes':tree_bytes(root),'records':rows,'resume_command':RESUME,'failed_or_blocked':{k:v for k,v in rows.items() if v['status'] in ['FAILED','BLOCKED','INCOMPLETE']}}
    atomic_json(root/'progress.json',record)
    lines=[f'# Task 007 progress: {completed}/30 completed',f'Updated: {now()}',f'Current: group {record["current_group"]}, {current}, stage {current_stage}',f'Failed/blocked/incomplete: {list(record["failed_or_blocked"])}',f'Last verified checkpoint: {next((k for k in reversed(rows) if rows[k]["status"]=="COMPLETED"),None)}','',f'Safe resume: `{RESUME}`','', 'Recovery: run the scheduler from the repository root using the existing .venv and normal GPU approval path. It verifies manifest/source/input identities, locks, stage receipts and hashes before skipping. Never edit completed outputs or delete incomplete evidence. Diagnose FAILED records before explicitly adding --retry-failed. RUNNING with an active GPU lock must be awaited, not duplicated.','', '| Experiment | Status |','| --- | --- |']+[f'| {k} | {r["status"]} |' for k,r in rows.items()]
    atomic_file_text(root/'PROGRESS.md','\n'.join(lines)+'\n')
    return rows


def atomic_file_text(path,text):
    from multicategory.state import atomic_file
    atomic_file(path,lambda f:f.write(text.encode()))


def summaries(root,manifest):
    rows={}
    for key in manifest['experiments']:
        exp=root/'experiments'/key
        if not (exp/'record.json').exists() or read(exp/'record.json')['status']!='COMPLETED':continue
        validate_completed(exp);q=read(exp/'evaluation/result.json');b=read(exp/'benchmark/result.json')
        rows[key]={'image_auroc':q['image']['auroc'],'image_ap':q['image']['average_precision'],'pixel_auroc':q['pixel']['auroc'],'pixel_ap':q['pixel']['average_precision'],'recall':q['threshold']['recall'],'fpr':q['threshold']['fpr'],'precision':q['threshold']['precision'],'median_e2e_ms':b['summary']['end_to_end_ms']['median'],'p95_e2e_ms':b['summary']['end_to_end_ms']['p95'],'throughput':b['throughput_images_per_second']}
    for index,group in enumerate('ABC'):
        subset={k:v for k,v in rows.items() if k.split('/')[0] in CATEGORIES[index*5:(index+1)*5]}
        atomic_json(root/'groups'/f'{group}.json',{'group':group,'completed':len(subset),'target':10,'rows':subset,'updated_at_utc':now()})
    result={'individual':rows,'aggregate':{kind:aggregate([v for k,v in rows.items() if k.endswith('/'+kind)],list(next(iter(rows.values())).keys())) for kind in MODELS} if rows else {},'aggregation':'unweighted macro over defined category metrics; no cross-category raw-score pooling'}
    result['paired_timing']={}
    for category in CATEGORIES:
        if all(category+'/'+k in rows for k in MODELS):
            runs=[read(root/'experiments'/category/k/'benchmark/result.json') for k in MODELS]
            result['paired_timing'][category]={'same_session':runs[0]['session']==runs[1]['session'],'limitation':None if runs[0]['session']==runs[1]['session'] else 'benchmark invocations differ; no same-session comparison claim','sessions':[r['session'] for r in runs]}
    atomic_json(root/'comparisons/summary.json',result)
    from multicategory.report import render
    render(root)


def run(root,retry_failed=False,max_records=None):
    durable_mkdir(root)
    with (root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # A surviving orphan worker retains this lock even if its scheduler died.
        with (root/'gpu.lock').open('a') as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=initialize(root)
        if numerical_sources()!=manifest['numerical_sources']:raise Inconsistent('Frozen numerical sources changed')
        for name,expected in manifest['inputs'].items():
            if digest(Path(name))!=expected:raise Inconsistent('Frozen input changed '+name)
        for entry in manifest['experiments'].values():
            expected=__import__('hashlib').sha256(json.dumps(entry['config'],sort_keys=True).encode()).hexdigest()
            if expected!=entry['config_sha256']:raise Inconsistent('Frozen config hash changed')
        rows=progress(root,manifest);done=0;session=uuid.uuid4().hex
        for category in CATEGORIES:
            for kind in manifest['benchmark_order'][category]:
                key=category+'/'+kind;exp=root/'experiments'/key;durable_mkdir(exp)
                previous=rows[key]
                if previous['status']=='COMPLETED':continue
                if previous['status'] in ['FAILED','BLOCKED'] and not retry_failed:continue
                if max_records is not None and done>=max_records:
                    summaries(root,manifest);progress(root,manifest);return
                # Recover sealed staging directories without re-executing their stages.
                for stage in STAGES:
                    if (exp/stage).exists():
                        if bound_stage(exp/stage,digest(root/'manifest.json'),category,kind,stage) is None:raise Inconsistent('Published stage has no receipt')
                    elif bound_stage(exp/(stage+'.staging'),digest(root/'manifest.json'),category,kind,stage) is not None:publish(exp/(stage+'.staging'),exp/stage)
                if previous['status']=='RUNNING':
                    atomic_json(exp/f'recovery-{time.time_ns()}.json',{'status':'INCOMPLETE','previous_record':previous,'at_utc':now(),'reason':'scheduler and GPU locks acquired; prior worker no longer owns GPU; validated sealed stages will be preserved'})
                attempt=1+max([int(p.stem.split('-')[-1]) for p in exp.glob('attempt-*.json')]+[0])
                atomic_json(exp/f'attempt-{attempt:03}.json',{'reserved_at_utc':now(),'session':session})
                command=['unshare','--user','--map-root-user','--net',sys.executable,'-B','-m','multicategory.runtime','--root',str(root),'--category',category,'--model',kind,'--stage','pipeline']
                start=time.monotonic();log=root/'logs'/f'{category}-{kind}-{attempt:03}.log';durable_mkdir(log.parent)
                atomic_json(exp/'record.json',{'status':'RUNNING','session':session,'attempt':attempt,'started_at_utc':now(),'command':command})
                progress(root,manifest,key);print('START',key,flush=True)
                with log.open('x') as stream:
                    child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'TASK007_SESSION':session})
                    try:
                        while True:
                            try:code=child.wait(timeout=30);break
                            except subprocess.TimeoutExpired:
                                atomic_json(exp/'monitor.json',{'at_utc':now(),'pid':child.pid,'disk_bytes':tree_bytes(root),'ram':Path('/proc/meminfo').read_text(),'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,temperature.gpu,power.draw','--format=csv'],text=True)})
                                progress(root,manifest,key)
                    except BaseException:
                        try:os.killpg(child.pid,signal.SIGINT)
                        except ProcessLookupError:pass
                        try:child.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            try:os.killpg(child.pid,signal.SIGKILL)
                            except ProcessLookupError:pass
                            child.wait()
                        atomic_json(exp/f'process-{attempt:03}.json',{'exit_code':child.returncode,'child_reaped':True,'interrupted':True,'seconds':time.monotonic()-start,'command':command,'log':str(log)})
                        atomic_json(exp/'record.json',{'status':'INCOMPLETE','session':session,'reason':'scheduler interrupted; child reaped; resume earliest unsealed stage','exit_code':child.returncode})
                        raise
                process={'at_utc':now(),'session':session,'attempt':attempt,'seconds':time.monotonic()-start,'exit_code':code,'child_reaped':child.poll() is not None,'command':command,'log':str(log)}
                atomic_json(exp/f'process-{attempt:03}.json',process)
                if code:
                    failures=sorted(exp.glob('failure-*.json'),key=lambda p:p.stat().st_mtime)
                    error=read(failures[-1]) if failures else {'type':'UnclassifiedWorkerFailure','error':'see process log'}
                    systemic=worker_failure_class(error['type'],error['error'])=='SYSTEMIC'
                    atomic_json(exp/'record.json',{'status':'BLOCKED' if systemic else 'FAILED','session':session,'failure':error,'process':process})
                    rows=progress(root,manifest);summaries(root,manifest)
                    if systemic:raise RuntimeError('Systemic worker failure: '+key)
                    continue
                for stage in STAGES:
                    if bound_stage(exp/stage,digest(root/'manifest.json'),category,kind,stage) is None:raise Inconsistent('Worker exited without all stage receipts')
                record={'status':'COMPLETED','session':session,'completed_at_utc':now(),'stage_receipts':{s:digest(exp/s/'receipt.json') for s in STAGES},'process':process,'manifest_sha256':digest(root/'manifest.json')}
                atomic_json(exp/'record.json',record);validate_completed(exp);done+=1
                atomic_json(exp/'status.json',{'status':'COMPLETED','stage':'finalization','worker_exited':True,'at_utc':now()})
                rows=progress(root,manifest);summaries(root,manifest);print('COMPLETED',key,'total',sum(v['status']=='COMPLETED' for v in rows.values()),flush=True)
            summaries(root,manifest)
        progress(root,manifest);print('SCHEDULER_EXIT',flush=True)


def stop(signum,frame):raise KeyboardInterrupt('Scheduler termination requested')


if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    p=argparse.ArgumentParser();p.add_argument('--root',default='outputs/task007');p.add_argument('--retry-failed',action='store_true');p.add_argument('--max-records',type=int);a=p.parse_args();run(Path(a.root),a.retry_failed,a.max_records)
