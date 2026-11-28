"""Immutable normal-only analyses, followed by a gated descriptive-summary stage."""
import argparse
import datetime
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path
from inspection.artifacts import research_source_root
import platform
import subprocess
import sys
import time
import numpy as np
from baseline.data import assert_no_content_leakage
from multicategory.scheduler import validate_completed
from multicategory.state import atomic_json,atomic_file,digest,seal,inspect_stage,publish,durable_mkdir,sync_dir,Inconsistent
from calibration_analysis.validation import validate_normal
from calibration_analysis.statistics import diagnostic,empirical,binomial_interval,one_sided_bounds,minimum_zero_error_n,tolerance

SOURCE=Path('outputs/task007')
PROTOCOL=Path('calibration_analysis/protocol.json')


def read(path):return json.loads(Path(path).read_text())


def sources():
    paths=[Path('calibration_analysis/statistics.py'),Path('calibration_analysis/validation.py'),Path(__file__),PROTOCOL,Path('baseline/metrics.py'),Path('multicategory/state.py'),Path('multicategory/scheduler.py')]
    return {str(p):digest(p) for p in paths}


def normal_input(source,entry):
    """Only calibration and fit records; never open an evaluation result or test score."""
    category=entry['category'];exp=source/'experiments'/category/'patchcore'
    cal=read(exp/'calibration/result.json');fitted=read(exp/'fit/result.json')
    paths=cal['paths'];values=np.asarray(cal['thresholds']['image_scores'],dtype=np.float64)
    if paths!=entry['calibration'] or len(values)!=len(paths) or any(not p.startswith(category+'/train/good/') for p in paths):raise Inconsistent('Calibration path/score roles mismatch')
    if set(paths)&(set(entry['train'])|set(entry['test'])):raise Inconsistent('Calibration leakage')
    if not np.isfinite(values).all() or empirical(values)!=cal['thresholds']['image']:raise Inconsistent('Frozen higher threshold mismatch')
    scorefile=exp/'calibration/scores.json'
    if scorefile.exists():
        rows=read(scorefile)
        if [r['path'] for r in rows]!=paths or [r['score'] for r in rows]!=values.tolist():raise Inconsistent('Calibration score rows differ')
    checkpoint=Path(fitted.get('external_model',str(exp/'fit/model.pt')))
    if digest(checkpoint)!=fitted['model_sha256']:raise Inconsistent('Frozen model identity changed')
    return {'category':category,'paths':paths,'scores':values.tolist(),'original_threshold':cal['thresholds']['image'],'checkpoint':str(checkpoint),'checkpoint_sha256':fitted['model_sha256'],'config':entry['config'],'score_direction':'higher anomalous; strict >','score_provenance':'retained original inference scores; result array agrees with per-image score rows where present; Bottle original calibration reuse'}


def initialize(root,source):
    frozen=root/'frozen';stage=root/'frozen.staging'
    if not frozen.exists() and inspect_stage(stage) is not None:publish(stage,frozen)
    if frozen.exists():
        if inspect_stage(frozen) is None:raise Inconsistent('Missing frozen manifest receipt')
        m=read(frozen/'manifest.json')
        if (root/'manifest.json').exists() and digest(root/'manifest.json')!=digest(frozen/'manifest.json'):raise Inconsistent('Manifest materialization changed')
        if not (root/'manifest.json').exists():atomic_json(root/'manifest.json',m)
        return m
    if stage.exists():
        stage.rename(root/f'frozen.incomplete-{time.time_ns()}');sync_dir(root)
    task=read(source/'manifest.json');inputs={};identities={str(source/'manifest.json'):digest(source/'manifest.json')}
    for category in task['categories']:
        exp=source/'experiments'/category/'patchcore';validate_completed(exp)
        entry=task['experiments'][category+'/patchcore'];inputs[category]=normal_input(source,entry)
        for path in [exp/'calibration/result.json',exp/'fit/result.json',Path(inputs[category]['checkpoint']),exp/'evaluation/result.json']:
            identities[str(path)]=digest(path)
        if (exp/'calibration/scores.json').exists():identities[str(exp/'calibration/scores.json')]=digest(exp/'calibration/scores.json')
    # Freeze every prior scientific artifact identity without interpreting test predictions.
    inv=read('docs/evidence/TASK_007/artifact-inventory.json')
    preserved={name:r['sha256'] for name,r in inv.items()}
    preserved.update(task['preservation']);preserved.update(task['inputs'])
    for folder in ['docs/evidence/TASK_007','docs/evidence/TASK_006B','docs/evidence/TASK_006']:
        for path in Path(folder).rglob('*'):
            if path.is_file():preserved[str(path)]=digest(path)
    # The research checkout also pinned local development-environment control
    # files here; those files are not part of the source release.
    for name,h in preserved.items():
        if digest(name)!=h:raise Inconsistent('Prior artifact changed '+name)
    data=read(research_source_root()/'dataset-validation.json')
    for c,values in inputs.items():
        entry=task['experiments'][c+'/patchcore'];assert_no_content_leakage(data['decoded_duplicate_groups'],entry['train'],entry['calibration']);assert_no_content_leakage(data['decoded_duplicate_groups'],entry['train']+entry['calibration'],entry['test'])
    m={'schema':1,'created_at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'source_root':str(source),'source_sha256':sources(),'protocol':read(PROTOCOL),'input_sha256':identities,'preservation_sha256':preserved,'categories':task['categories'],'normal_inputs':inputs,'dependencies':{k:importlib.metadata.version(k) for k in ['numpy','scipy','scikit-learn','pillow','matplotlib']},'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'independence_limit':data['group_identity_limitation'],'recorded_decoded_duplicate_groups':data['decoded_duplicate_groups'],'git_status':subprocess.check_output(['git','status','--short'],text=True,env={**__import__('os').environ,'GIT_OPTIONAL_LOCKS':'0'})}
    durable_mkdir(stage);atomic_json(stage/'manifest.json',m);seal(stage,{'kind':'task008 frozen analysis protocol and calibration inputs'});publish(stage,frozen);atomic_json(root/'manifest.json',m)
    return m


def check_inputs(root,m):
    if m['source_sha256']!=sources():raise Inconsistent('Analysis source/protocol changed after freeze')
    if digest(root/'manifest.json')!=digest(root/'frozen/manifest.json'):raise Inconsistent('Manifest identity changed')
    for name,h in {**m['input_sha256'],**m['preservation_sha256']}.items():
        if digest(name)!=h:raise Inconsistent('Frozen scientific input changed '+name)


def completed_stage(root,name):
    stage=root/name;r=inspect_stage(stage)
    if r is not None and (r.get('manifest_sha256')!=digest(root/'manifest.json') or r.get('analysis_stage')!=name):raise Inconsistent('Stage from another analysis manifest')
    if stage.exists() and r is None:raise Inconsistent('Published analysis without receipt')
    return r


def category_analysis(root,m,category):
    name='categories/'+category
    if completed_stage(root,name) is not None:return False
    final=root/name;stage=final.with_name(final.name+'.staging')
    if inspect_stage(stage) is not None:
        if inspect_stage(stage)['manifest_sha256']!=digest(root/'manifest.json') or inspect_stage(stage).get('analysis_stage')!=name:raise Inconsistent('Wrong staged manifest or category')
        publish(stage,final);return False
    if stage.exists():stage.rename(stage.with_name(stage.name+'.incomplete-'+str(time.time_ns())));sync_dir(stage.parent)
    durable_mkdir(stage);start=time.perf_counter();cpu=time.process_time()
    result,arrays=diagnostic(m['normal_inputs'][category]['scores'],m['protocol'],category)
    if result['original_threshold']!=m['normal_inputs'][category]['original_threshold']:raise Inconsistent('Empirical threshold changed')
    atomic_file(stage/'distributions.npz',lambda f:np.savez_compressed(f,**arrays))
    atomic_json(stage/'result.json',result)
    validation=validate_normal(stage,m['normal_inputs'][category],m['protocol'])
    seal(stage,{'analysis_stage':name,'validation':validation,'category':category,'manifest_sha256':digest(root/'manifest.json'),'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,'sample_scope':'existing normal calibration only'})
    publish(stage,final);return True


def require_normal_complete(root,m):
    if any(completed_stage(root,'categories/'+c) is None for c in m['categories']):raise Inconsistent('Descriptive summaries blocked until all normal-only analyses seal')


def prospective(config):
    p=config['prospective_example'];delta=p['family_error']/(p['category_count']*p['endpoints_per_category'])
    examples=[{'target_fpr':target,'one_sided_confidence':.95,'zero_fp_minimum_n':minimum_zero_error_n(target,.05)} for target in [.10,.05,.01,.005]]
    n=p['new_acceptance_normals_per_category'];n_anom=p['new_acceptance_anomalies_per_category']
    max_fp=max(k for k in range(n+1) if one_sided_bounds(k,n,delta)[1]<=p['fpr_target'])
    max_fn=max(k for k in range(n_anom+1) if one_sided_bounds(n_anom-k,n_anom,delta)[0]>=p['minimum_recall'])
    illustrative=tolerance(np.arange(p['new_calibration_normals_per_category']),p['fpr_target'],config['confidence']);illustrative.pop('threshold')
    return {'status':'PROPOSED ONLY; no fresh data or prospective acceptance results','requirements':p,'individual_zero_fp_examples':examples,'co_primary_one_category_zero_error_n':minimum_zero_error_n(.05,.025),'familywise_error_per_gate':delta,'familywise_zero_error_minimum_per_endpoint':minimum_zero_error_n(.05,delta),'fixed_n_normal_gate':{'n':n,'max_false_positives':max_fp,'method':'one-sided Clopper-Pearson upper <=.05 at delta=.05/(15*2)'},'fixed_n_recall_gate':{'n':n_anom,'max_false_negatives':max_fn,'method':'one-sided Clopper-Pearson lower >=.95 at delta=.05/(15*2)'},'illustrative_new_calibration_rule':illustrative,'rule_warning':'ranks only illustrate pre-registration; no new numeric score cutoff is computed; fresh real calibration scores required','planned_calibration_images':p['new_calibration_normals_per_category']*p['category_count'],'planned_acceptance_images':(n+n_anom)*p['category_count'],'acceptance':'approve targets/strata/frozen model and candidate rule before collection; freeze calibration-derived thresholds before viewing acceptance; pass all preregistered gates; any gate fail rejects; no peeking/repeated testing/test reuse','assumptions':'independent representative normal/anomalous units, binary fixed outcomes within each preregistered population; Bonferroni union bound does not require independence between gates; CI binomial validity does require valid iid trials; additional conditional strata require added gates/sample allocation'}


def describe(root,m):
    require_normal_complete(root,m)
    if completed_stage(root,'descriptive') is not None:return False
    stage=root/'descriptive.staging'
    if inspect_stage(stage) is not None:
        if inspect_stage(stage)['manifest_sha256']!=digest(root/'manifest.json') or inspect_stage(stage).get('analysis_stage')!='descriptive':raise Inconsistent('Wrong descriptive stage')
        publish(stage,root/'descriptive');return False
    if stage.exists():stage.rename(root/f'descriptive.incomplete-{time.time_ns()}');sync_dir(root)
    durable_mkdir(stage);rows={};start=time.perf_counter()
    for category in m['categories']:
        # Only preexisting immutable summary counts; never read held-out score arrays.
        q=read(Path(m['source_root'])/'experiments'/category/'patchcore/evaluation/result.json')
        cm=q['threshold']['confusion_matrix'];tn,fp=cm[0];fn,tp=cm[1]
        rows[category]={'threshold':q['threshold']['threshold'],'calibration_n':len(m['normal_inputs'][category]['scores']),'test_normal_n':tn+fp,'false_positives':fp,'test_anomaly_n':fn+tp,'true_positives':tp,'recall':q['threshold']['recall'],'fpr':q['threshold']['fpr'],'image_auroc':q['image']['auroc'],'fpr_two_sided_95_clopper_pearson':binomial_interval(fp,tn+fp),'fpr_one_sided_95_upper':one_sided_bounds(fp,tn+fp,.05)[1],'scope':'unchanged original Task007 operating point; no alternative threshold applied to test scores'}
    atomic_json(stage/'original-operating-points.json',rows);atomic_json(stage/'prospective.json',prospective(m['protocol']))
    seal(stage,{'analysis_stage':'descriptive','manifest_sha256':digest(root/'manifest.json'),'wall_seconds':time.perf_counter()-start,'scope':'descriptive original summary counts and proposed independent protocol only'})
    publish(stage,root/'descriptive');return True


def progress(root,m,new_count):
    done=[c for c in m['categories'] if completed_stage(root,'categories/'+c) is not None]
    atomic_json(root/'progress.json',{'completed_categories':done,'normal_only_complete':len(done)==len(m['categories']),'descriptive_complete':completed_stage(root,'descriptive') is not None,'new_analyses_this_invocation':new_count,'resume_command':'.venv/bin/python -B -m calibration_analysis.run --root outputs/task008','at_utc':datetime.datetime.now(datetime.UTC).isoformat()})


def run(root,source=SOURCE):
    durable_mkdir(root)
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started=time.perf_counter();m=initialize(root,source);check_inputs(root,m);count=0
        for c in m['categories']:
            count+=int(category_analysis(root,m,c));progress(root,m,count)
        describe(root,m);progress(root,m,count)
        atomic_json(root/f'invocation-{time.time_ns()}.json',{'new_normal_analyses':count,'wall_seconds':time.perf_counter()-started,'finished_utc':datetime.datetime.now(datetime.UTC).isoformat(),'command':sys.argv})
        print(json.dumps({'normal_categories':len(m['categories']),'new_normal_analyses':count,'descriptive_complete':True,'wall_seconds':time.perf_counter()-started},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='outputs/task008');a=p.parse_args();run(Path(a.root))
