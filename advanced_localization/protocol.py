"""Frozen Task 016 discovery design and immutable stage publication."""
import datetime as dt
import hashlib
import importlib.metadata
import shutil
from pathlib import Path

from inspection.registry import SOURCE, read
from multicategory.state import atomic_json, digest, inspect_stage, publish, seal, tree_bytes
from high_resolution_patchcore.protocol import CATEGORIES, CARDINALITY, REFERENCE

ROOT = Path('outputs/task016')
LIMIT = 8*1024**3
GPU_LIMIT = 3*3600
SIZE = 256
FIT_COUNT = 64
VAL_COUNT = 16
DEV_CAL_COUNT = 12
PER_IMAGE = 576
BASE = {'size':512,'layers':[2,3],'pool':3,'bank_factor':1,'tile':False,'normalize':False}
CONFIGS = {
    'control':BASE,
    'r768':{**BASE,'size':768},
    'r1024':{**BASE,'size':1024},
    'layer2':{**BASE,'layers':[2]},
    'shallow':{**BASE,'layers':[1,2]},
    'no_pool':{**BASE,'pool':1},
    'tile':{**BASE,'size':768,'tile':True},
    'bank2x':{**BASE,'bank_factor':2},
    'unit_norm':{**BASE,'normalize':True},
}
RULES = {
    'base':{'sigma':4,'quantile':.95,'mask':'single'},
    'fine':{'sigma':1,'quantile':.95,'mask':'single'},
    'unblurred':{'sigma':0,'quantile':.95,'mask':'single'},
    'q90':{'sigma':4,'quantile':.90,'mask':'single'},
    'q99':{'sigma':4,'quantile':.99,'mask':'single'},
    'hysteresis':{'sigma':1,'quantile':.95,'mask':'hysteresis','low_ratio':.85},
    'closing':{'sigma':1,'quantile':.95,'mask':'closing'},
    'edge':{'sigma':1,'quantile':.95,'mask':'single','edge':True},
}

def now():
    return dt.datetime.now(dt.UTC).isoformat()

def budget():
    used = sum(read(p)['seconds'] for p in (ROOT/'workers').glob('*/receipt.json'))
    if used >= GPU_LIMIT:
        raise MemoryError('Task GPU time ceiling reached')
    return used

def storage(extra=0):
    total = tree_bytes(ROOT)
    if total+extra>LIMIT or shutil.disk_usage(ROOT).free<extra+1024**3:
        raise MemoryError('Task storage ceiling or free-space guard')
    return total

def partitions(paths, category):
    order = sorted(paths,key=lambda n:(hashlib.sha256(f'16:{category}:{n}'.encode()).hexdigest(),n))
    assert len(set(order)) == len(order) and all('/train/good/' in n for n in order)
    fit_end = VAL_COUNT+DEV_CAL_COUNT+FIT_COUNT
    assert len(order)>fit_end
    return {'validation':order[:VAL_COUNT],
            'calibration':order[VAL_COUNT:VAL_COUNT+DEV_CAL_COUNT],
            'development_fit':order[VAL_COUNT+DEV_CAL_COUNT:fit_end],
            'unused_in_development':order[fit_end:]}

def freeze():
    old = read(Path('outputs/task015/verification.json'))
    assert old['passed'] and digest('outputs/task015/analysis/receipt.json')==old['evidence_sha256']['outputs/task015/analysis/receipt.json']
    m = read(REFERENCE)
    splits = {c:partitions(m['categories'][c]['train'],c) for c in CATEGORIES}
    for c,s in splits.items():
        assert not set().union(*(set(x) for x in s.values())) & set(m['categories'][c]['calibration']+m['categories'][c]['test'])
    paths = [Path(__file__),Path('advanced_localization/gpu.py'),Path('advanced_localization/synthetic.py')]
    paths += [Path('.venv/lib/python3.12/site-packages')/p for p in (
        'anomalib/models/image/patchcore/torch_model.py',
        'anomalib/models/components/sampling/k_center_greedy.py',
        'anomalib/models/components/dimensionality_reduction/random_projection.py',
    )]
    p = ROOT/'protocol.json'
    value = {'reference_sha256':digest(REFERENCE),'task015_verification_sha256':digest('outputs/task015/verification.json'),
             'source_sha256':{str(x):digest(x) for x in paths},'development_splits':splits,
             'baseline_bank_rows':CARDINALITY,'discovery':CONFIGS,'map_rules':RULES,
             'lattice_rows_per_fit_image':PER_IMAGE,'seed':42,
             'phase_selection':'Rank common-grid synthetic IoU subject to mean recall within 0.03 of development control when possible; use recall, smaller measured median forward and name as tie breakers. Evaluate joint and scale-normalized fusion plus postprocessing on development only. Freeze at most two finalists, quality-first and recall/latency-balanced when distinct.',
             'max_new_gpu_seconds':GPU_LIMIT,'storage_limit_bytes':LIMIT,
             'software':{n:importlib.metadata.version(n) for n in ('torch','anomalib','numpy','scipy','pillow')}}
    if p.exists():
        if read(p)!=value:
            raise ValueError('Frozen Task 016 discovery recipe changed')
    else:
        atomic_json(p,value)
    return value,m

def source(manifest,name):
    p=SOURCE/'dataset'/name
    if digest(p)!=manifest['inputs'][str(p)]:
        raise ValueError(f'Frozen image or mask drifted: {name}')
    return p

def stage(relative, owner):
    final = ROOT/relative
    if final.exists():
        r=inspect_stage(final)
        if r is None or any(r.get(k)!=v for k,v in owner.items()):
            raise ValueError(f'Artifact ownership changed: {final}')
        return final,None
    scratch=final.with_name(final.name+'.staging')
    if scratch.exists():
        r=inspect_stage(scratch)
        if r is not None and all(r.get(k)==v for k,v in owner.items()):
            publish(scratch,final)
            return final,None
        # Preserve partial artifacts and only repeat work that was never sealed.
        scratch.rename(scratch.with_name(scratch.name+f'.interrupted-{dt.datetime.now(dt.UTC).timestamp():.6f}'))
    scratch.mkdir(parents=True)
    return final,scratch

def commit(final, scratch, owner):
    storage()
    seal(scratch,owner)
    publish(scratch,final)
