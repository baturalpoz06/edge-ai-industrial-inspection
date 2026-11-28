"""Task 017 data separation and durable, bounded stage helpers."""
import datetime as dt
import hashlib
import time
from collections import Counter
from pathlib import Path
from contextlib import contextmanager
import fcntl

from baseline.data import matching_mask
from dashboard.lease import BackendLease
from high_resolution_patchcore.protocol import CATEGORIES,REFERENCE
from inspection.registry import SOURCE, TASK,read
from multicategory.state import atomic_json,digest,inspect_stage,publish,seal,tree_bytes

ROOT=Path('outputs/task017')
LIMIT=8*1024**3
GPU_LIMIT=10800
AUX_VALIDATION=('grid','hazelnut','transistor')
BASE={'size':512,'layers':[2,3],'pool':3,'bank_factor':1,'tile':False,'normalize':False}
SIDE=256
SEED=1717


def now():
    return dt.datetime.now(dt.UTC).isoformat()


def storage(extra=0):
    current=tree_bytes(ROOT)
    if current+extra>LIMIT:
        raise MemoryError('8 GiB Task 017 storage ceiling')
    return current


def source(n,plan):
    path=SOURCE/'dataset'/n
    if digest(path)!=plan['inputs'][n]:
        raise ValueError(f'Changed frozen source: {n}')
    return path


def order(names, tag):
    return sorted(names,key=lambda x:hashlib.sha256(f'{tag}/{x}'.encode()).digest())


def create_plan():
    target=read(REFERENCE)
    auxiliary=read(TASK/'manifest.json')
    files={r['path']:r['sha256'] for r in read(SOURCE/'dataset-validation.json')['files']}
    tracks={'A':{},'B':{}}
    all_names=set()
    for c in CATEGORIES:
        m=target['categories'][c]
        ordered=order(m['train'],f'A-{c}-{SEED}')
        partitions={'bank':ordered[:64],'val':ordered[64:80],'devcal':ordered[80:92],
                    'unused_in_development':ordered[92:]}
        assert len(set().union(*(set(x) for x in partitions.values())))==len(m['train'])
        tracks['A'][c]={'development':partitions,'full_fit':m['train'],'calibration':m['calibration'],'test':m['test']}
        all_names.update(m['train']+m['calibration']+m['test'])
    for c in auxiliary['categories']:
        if c in CATEGORIES:
            continue
        e=auxiliary['experiments'][c+'/patchcore']
        target_set=e['test']
        bank=e['train']
        assert not set(bank)&set(target_set) and all('/train/good/' in n for n in bank)
        scope='val' if c in AUX_VALIDATION else 'train'
        normals=[n for n in target_set if '/good/' in n]
        ca=e['calibration']  # Category normalization uses the original normal calibration partition.
        assert not set(ca)&set(bank+target_set)
        counts=Counter('normal' if '/good/' in n else 'anomaly' for n in target_set)
        tracks['B'][c]={'scope':scope,'bank':bank,'devcal':ca,'examples':target_set,'counts':dict(counts)}
        all_names.update(bank+ca+target_set)
    for n in list(all_names):
        if '/test/' in n:
            mask=matching_mask(n)
            if mask:
                all_names.add(mask)
    assert len(tracks['B'])==11
    prior={p:digest(p) for p in ('outputs/task015/verification.json','outputs/task016/verification.json',
                                 'outputs/task016/experiment-ledger.json')}
    o={'tracks':tracks,'reference_hashes':prior,'reference_manifest_sha256':digest(REFERENCE),
       'inputs':{n:files[n] for n in sorted(all_names)},'seed':SEED,
       'gpu_ceiling_seconds':GPU_LIMIT,'storage_ceiling_bytes':LIMIT,
       'A_recipe':'Source-disjoint fitting normals, 2 synthetic families drawn per source by frozen Task 016 generator. No anomaly labels.',
       'B_recipe':'8 auxiliary training categories, 3 entirely held-out auxiliary validation categories covering texture/object. Reference banks unsupervised within each category. All 11 auxiliary categories only used for refit after selection.',
       'map_normalization':'Raw common PatchCore map or DINO patch map divided by the predeclared normal bank fitting score max q95, then clipped to [0,4].',
       'selection':'Pilots on development only. Use macro IoU with recall floor relative to best development recall when feasible. Select normal threshold family from development and then calibrate on reserved target normals. Image anchor remains frozen.'}
    path=ROOT/'protocol.json'
    if path.exists():
        assert read(path)==o,'Frozen protocol changed'
    else:
        atomic_json(path,o)
    return o


def stage(location,owner):
    p=ROOT/location
    if p.exists():
        r=inspect_stage(p)
        if r is None or any(r[k]!=v for k,v in owner.items()):
            raise ValueError(f'Mismatched sealed stage {p}')
        return p,None
    s=p.with_name(p.name+'.staging')
    if s.exists():
        r=inspect_stage(s)
        if r is not None and all(r[k]==v for k,v in owner.items()):
            publish(s,p)
            return p,None
        s.rename(s.with_name(s.name+f'.interrupted-{time.time_ns()}'))
    s.mkdir(parents=True)
    return p,s


def publish_stage(p,s,owner):
    storage()
    seal(s,owner)
    publish(s,p)


@contextmanager
def worker(name):
    from high_resolution_patchcore.runtime import admission,configure_cuda
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'runner.lock').open('a') as lock,BackendLease():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=sum(read(p)['seconds'] for p in (ROOT/'workers').glob('*/receipt.json'))
        if previous>=GPU_LIMIT:
            raise MemoryError('Task 017 GPU budget exhausted')
        configure_cuda()
        info=admission()
        d=ROOT/'workers'/f'{time.time_ns()}-{name}'
        started=time.perf_counter()
        atomic_json(d/'started.json',{'utc':now(),'resources':info})
        ok=False
        def bound():
            if previous+time.perf_counter()-started>=GPU_LIMIT:
                raise MemoryError('Task 017 GPU budget exhausted')
        try:
            yield bound
            ok=True
        finally:
            atomic_json(d/'receipt.json',{'seconds':time.perf_counter()-started,'success':ok,'phase':name,'utc':now()})
