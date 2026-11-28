"""Read-only final saved-result reconstruction and complete update-log evidence."""
import json
import math
from multicategory.state import inspect_stage,digest,Inconsistent
from supersimple.state import ROOT,read,check_inputs,complete,accounted_bytes,LIMIT
from supersimple.train import epoch_receipts,validate_training
from supersimple.recovery import legacy_log_epochs,training_logs
from supersimple.evaluate import validate_calibration,validate_evaluation
from supersimple.benchmark import validate_benchmark
from supersimple.comparison import retained
from supersimple.metrics import summary


def audit():
    m=read(ROOT/'manifest.json')
    if inspect_stage(ROOT/'frozen') is None or digest(ROOT/'manifest.json')!=digest(ROOT/'frozen/manifest.json'):raise Inconsistent('Frozen protocol bundle mismatch')
    check_inputs(m);core=0;optional=0;updates=0;raw_updates=0;logs={};quality=0;model_bytes=0
    for c,info in m['categories'].items():
        for stage,validator in [('train',validate_training),('calibration',validate_calibration),('evaluation',validate_evaluation),('benchmark',validate_benchmark)]:
            if complete(c,stage) is None:raise Inconsistent('Incomplete core stage '+c+'/'+stage)
            validator(m,c);core+=1
        train=read(ROOT/'categories'/c/'train/result.json');updates+=train['updates'];model_bytes+=(ROOT/'categories'/c/'train/model.pt').stat().st_size;quality+=len(info['test'])
        per_epoch=math.ceil(len(info['train'])/m['batch_size'])
        evidence=training_logs(ROOT,c,train['history'],epoch_receipts(ROOT/'work'/c,c),per_epoch,
                               legacy_epochs=legacy_log_epochs(c,train['owner']['manifest_sha256']))
        if evidence['committed_updates']!=train['updates']:raise Inconsistent('Committed update evidence count mismatch')
        raw_updates+=evidence['raw_updates'];logs.update(evidence['logs'])
        for stage in m['protocol']['optional_robustness']['conditions']:
            if complete(c,stage):validate_evaluation(m,c,stage);optional+=1
        for kind in ['patchcore','padim']:
            path=ROOT/'comparisons'/c/kind;r=inspect_stage(path)
            if r is None or r['manifest_sha256']!=digest(ROOT/'manifest.json') or r['category']!=c or r['stage']!='comparison-'+kind:raise Inconsistent('Baseline comparison missing/wrong owner')
            names,s,a,g,t=retained(m,c,kind);q=read(path/'result.json')
            if q['paths']!=names or q['thresholds']!=t or q['metrics']!=summary(names,s,a,g,t):raise Inconsistent('Baseline comparison metrics differ from retained predictions')
    if core!=16 or updates!=126600 or quality!=484:raise Inconsistent('Core scientific count mismatch')
    total=accounted_bytes()
    if total>LIMIT:raise Inconsistent('Task013 added disk budget exceeded')
    return {'passed':True,'core_stages':core,'trained_models':4,'committed_optimizer_updates':updates,'raw_recorded_update_calls':raw_updates,'clean_quality_images':quality,'optional_conditions_complete':optional,'optional_target':12,'preserved_prior_identities':len(m['prior']),'training_log_artifacts':logs,'trained_checkpoint_total_bytes':model_bytes,'added_bytes':total,'disk_ceiling_bytes':LIMIT,'interpretation':'Retrospective source-annotation model comparison; all checks use saved states/outputs and no new model inference'}


if __name__=='__main__':print(json.dumps(audit(),indent=2))
