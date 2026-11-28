"""Hash-bound frozen protocol, input identities, owned stages and resource gates."""
import datetime,importlib.metadata,json,os,shutil,sys
from pathlib import Path
from baseline.data import matching_mask
from inspection.registry import REPO,SOURCE,TASK,MANIFEST_SHA256
from multicategory.state import atomic_json,atomic_file,digest,inspect_stage,seal,publish,tree_bytes,Inconsistent
from supersimple.model import WEIGHTS,WEIGHT_SHA

ROOT=REPO/'outputs/task013'
LIMIT=8*1024**3
NUMERICAL=['model.py','state.py','train.py','evaluate.py','metrics.py','benchmark.py','comparison.py','run.py','gate.py','estimate.py','layout.py','checkpoint_probe.py']
RECOVERY_MANIFEST='3801da669a2fbf68eb3dc63b178326615146e4c1af0b6dddcd1d0b78b22143cf'
RECOVERY_TRANSITION=REPO/'supersimple/recovery-transition.json'
RECOVERY_REPLACEMENTS={'supersimple/state.py','supersimple/train.py'}
RECOVERY_ADDITIONS={'supersimple/audit.py','supersimple/recovery.py'}
# The historical recovery-transition record (private research archive) also
# listed accepted local development-environment control-file drift.
LOCAL_CONTROL_DRIFT=frozenset()


def read(path):return json.loads(Path(path).read_text())


def source_hashes():
    paths=[REPO/'supersimple'/p for p in NUMERICAL]+[REPO/'supersimple/protocol.json']
    paths += [REPO/p for p in ['baseline/data.py','baseline/metrics.py','inspection/service.py','inspection/registry.py','robustness/transforms.py','robustness/metrics.py','multicategory/state.py','dashboard/lease.py']]
    package=REPO/'.venv/lib/python3.12/site-packages'
    paths += list((package/'anomalib/models/image/supersimplenet').glob('*.py'))
    paths += [package/p for p in ['anomalib/models/image/supersimplenet/README.md','anomalib/models/image/supersimplenet/LICENSE','anomalib/models/components/feature_extractors/timm.py','anomalib/data/utils/generators/perlin.py','timm/models/resnet.py']]
    return {str(p):digest(p) for p in paths}


def software():
    import torch,cv2
    return {'python':sys.version,'packages':{p:importlib.metadata.version(p) for p in ['anomalib','torch','torchvision','timm','numpy','pillow','scikit-learn','lightning']},'torch_build':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'opencv_build_sha256':__import__('hashlib').sha256(cv2.getBuildInformation().encode()).hexdigest()}


def accounted_bytes():
    return (
        tree_bytes(ROOT)+tree_bytes(REPO/'supersimple')+tree_bytes(REPO/'docs/evidence/TASK_013')
        +sum(p.stat().st_size for p in [
            REPO/'tests/test_supersimple.py',REPO/'tests/test_supersimple_recovery.py',
            REPO/'tests/test_supersimple_reporting.py',
            REPO/'docs/TASK_013_SUPERSIMPLENET.md',
        ] if p.exists())
    )


def resource(need_gpu=False,extra=0):
    used=accounted_bytes()
    disk=shutil.disk_usage(ROOT);ram=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
    if used+extra>LIMIT or disk.free<2**30+extra or ram<2**30+extra:raise MemoryError('Task013 disk/RAM headroom blocked')
    gpu=None
    if need_gpu:
        import torch
        if not torch.cuda.is_available() or '4050' not in torch.cuda.get_device_name(0):raise RuntimeError('RTX4050 CUDA required; no fallback')
        gpu=list(torch.cuda.mem_get_info())
        if gpu[0]<2**30:raise MemoryError('Task013 free VRAM floor blocked')
    return {'at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'added_bytes':used,'disk_free_bytes':disk.free,'ram_available_bytes':ram,'cuda_free_total':gpu}


def initialize():
    ROOT.mkdir(exist_ok=True)
    frozen=ROOT/'frozen'
    if frozen.exists():
        if inspect_stage(frozen) is None:raise Inconsistent('UnsealedTask013protocol')
        m=read(frozen/'manifest.json')
        if not (ROOT/'manifest.json').exists():atomic_json(ROOT/'manifest.json',m)
        if digest(ROOT/'manifest.json')!=digest(frozen/'manifest.json'):raise Inconsistent('Materialized manifest changed')
        check_sources(m);return m
    staging=ROOT/'frozen.staging'
    if staging.exists():
        if inspect_stage(staging) is None:raise Inconsistent('Inspect incomplete protocol staging before retry')
        m=read(staging/'manifest.json');check_sources(m);publish(staging,frozen);atomic_json(ROOT/'manifest.json',m);return m
    pilot=read(ROOT/'backbone-pilot.json');cost=read(ROOT/'training-cost.json')
    if pilot['backbone_sha256']!=WEIGHT_SHA or pilot['full_logit_max_abs_difference']!=0 or max(pilot['feature_max_abs_differences'].values())!=0:raise Inconsistent('Backbone parity not established')
    old=read(TASK/'manifest.json')
    if digest(TASK/'manifest.json')!=MANIFEST_SHA256:raise Inconsistent('Task007manifestchanged')
    indexed={r['path']:r['sha256'] for r in read(SOURCE/'dataset-validation.json')['files']};categories={};inputs={str(TASK/'manifest.json'):MANIFEST_SHA256,str(WEIGHTS):WEIGHT_SHA,str(SOURCE/'dataset-validation.json'):digest(SOURCE/'dataset-validation.json')}
    for c in read(REPO/'supersimple/protocol.json')['categories']:
        entry=old['experiments'][c+'/patchcore'];other=old['experiments'][c+'/padim']
        groups={k:entry[k] for k in ['train','calibration','test']}
        if any(entry[k]!=other[k] for k in groups) or set(groups['train'])&set(groups['calibration']) or any('/train/good/' not in p for k in ['train','calibration'] for p in groups[k]):raise Inconsistent('Split leakage or baseline mismatch')
        for k,paths in groups.items():
            for name in paths:
                inputs[str(SOURCE/'dataset'/name)]=indexed[name]
                if k=='test' and (mask:=matching_mask(name)):inputs[str(SOURCE/'dataset'/mask)]=indexed[mask]
        chosen=[next(p for p in groups['test'] if '/good/' in p),next(p for p in groups['test'] if '/good/' not in p)]
        if c=='bottle':chosen+=['bottle/test/good/001.png','bottle/test/broken_small/000.png']
        categories[c]={**groups,'visuals':list(dict.fromkeys(chosen)),'historical_entries':{'patchcore':entry,'padim':other}}
    for p in [ROOT/'backbone-pilot.json',ROOT/'training-cost.json',ROOT/'backbone-compatibility.json',ROOT/'model-layout.json',ROOT/'checkpoint-probe.json']:inputs[str(p)]=digest(p)
    if not read(ROOT/'checkpoint-probe.json')['passed']:raise Inconsistent('Fitting-only safe checkpoint gate incomplete')
    prior=read(ROOT/'preservation.json')['sha256']
    for name,h in {**inputs,**prior}.items():
        if digest(name)!=h:raise Inconsistent('Frozeninput/prioridentitymismatch: '+name)
    m={'schema':1,'created_at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'protocol':read(REPO/'supersimple/protocol.json'),'batch_size':pilot['selected_batch'],'categories':categories,'inputs':inputs,'prior':prior,'sources':source_hashes(),'software':software(),'preflight':resource(),'pilot':pilot,'cost':cost,'model_layout':read(ROOT/'model-layout.json')}
    stage=ROOT/'frozen.staging'
    if stage.exists():
        if inspect_stage(stage) is not None:raise Inconsistent('Inspect sealed protocol staging before materialization')
        raise Inconsistent('Inspect incomplete protocol staging')
    stage.mkdir();atomic_json(stage/'manifest.json',m)
    for name,h in m['sources'].items():
        p=Path(name);relative=p.relative_to(REPO);target=stage/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    seal(stage,{'kind':'Task013 frozen before held-out evaluation'});publish(stage,frozen);atomic_json(ROOT/'manifest.json',m);return m


def recovery_transition(m):
    if not RECOVERY_TRANSITION.exists():
        return None
    frozen=ROOT/'frozen/manifest.json'
    materialized=ROOT/'manifest.json'
    if (digest(frozen)!=RECOVERY_MANIFEST or digest(materialized)!=RECOVERY_MANIFEST
            or read(frozen)!=m):
        raise Inconsistent('Recovery transition requires its original frozen manifest')
    transition=read(RECOVERY_TRANSITION)
    if (
        transition['schema']!=1 or transition['manifest_sha256']!=RECOVERY_MANIFEST
        or set(transition['source_replacements'])!=RECOVERY_REPLACEMENTS
        or set(transition['source_additions'])!=RECOVERY_ADDITIONS
        or set(transition['local_control_changes'])!=LOCAL_CONTROL_DRIFT
    ):
        raise Inconsistent('Unrecognized Task013 recovery transition')
    return transition


def check_sources(m):
    actual=source_hashes()
    expected=m['sources'].copy()
    transition=recovery_transition(m)
    if transition is not None:
        for name,change in transition['source_replacements'].items():
            source=str(REPO/name)
            if expected[source]!=change['frozen_sha256']:
                raise Inconsistent('Task013 transition does not match frozen source: '+name)
            expected[source]=change['recovery_sha256']
        for name,sha in transition['source_additions'].items():
            source=str(REPO/name)
            if source in expected:
                raise Inconsistent('Task013 transition addition already in frozen sources: '+name)
            expected[source]=sha
            actual[source]=digest(source)
    if actual!=expected or software()!=m['software']:
        changed=sorted(name for name in actual.keys()|expected.keys() if actual.get(name)!=expected.get(name))
        raise Inconsistent('Task013 source/software changed outside recovery transition: '+', '.join(changed))


def check_inputs(m):
    check_sources(m)
    prior=m['prior'].copy()
    transition=recovery_transition(m)
    if transition is not None:
        for name,change in transition['local_control_changes'].items():
            if prior[name]!=change['frozen_sha256'] or name in m['inputs']:
                raise Inconsistent('Task013 local control identity conflicts with frozen data: '+name)
            prior[name]=change['recovery_sha256']
    for inventory in (m['inputs'],prior):
        for name,h in inventory.items():
            if digest(name)!=h:raise Inconsistent('Task013 input/prior changed: '+name)


def owner(c,stage):return {'manifest_sha256':digest(ROOT/'manifest.json'),'category':c,'stage':stage}


def status(c,stage,state,detail=None):atomic_json(ROOT/'status'/c/(stage+'.json'),{'status':state,'at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'detail':detail})


def complete(c,stage):
    path=ROOT/'categories'/c/stage;r=inspect_stage(path)
    if path.exists() and r is None:raise Inconsistent('Publishedstagehasnoreceipt')
    if r is not None and any(r.get(k)!=v for k,v in owner(c,stage).items()):raise Inconsistent('Task013stageownermismatch')
    return r


def progress(m):
    stages=['train','calibration','evaluation','benchmark']+m['protocol']['optional_robustness']['conditions'];states={}
    for c in m['categories']:
        for s in stages:
            p=ROOT/'status'/c/(s+'.json');states[c+'/'+s]=read(p)['status'] if p.exists() else 'NOT_STARTED'
    atomic_json(ROOT/'progress.json',{'at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'states':states,'core_completed':sum(states[c+'/'+s]=='COMPLETED' for c in m['categories'] for s in stages[:4]),'core_target':16,'resume_command':'.venv/bin/python -B -m supersimple.run'})
