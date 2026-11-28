"""Immutable normal-only Task 018 design and resumable stage ownership."""
import datetime as dt
import fcntl
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

from inspection.artifacts import research_source_root
from multicategory.state import atomic_json, digest, inspect_stage, publish, seal, tree_bytes

ROOT = Path('outputs/task018')
DATA = research_source_root()  # Historical research store; see inspection.artifacts.
CATEGORIES = ('bottle', 'leather', 'carpet', 'screw')
REVIEWED = {c: d for c, d in zip(CATEGORIES, ((168,41,20,63),(196,49,32,92),(224,56,28,89),(256,64,41,119)), strict=True)}
LIMIT = 5 * 1024**3
GPU_LIMIT = 3600


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return dt.datetime.now(dt.UTC).isoformat()


def freeze():
    anchor = Path('outputs/task015/protocol.json')
    original = Path('outputs/task013/manifest.json')
    inventory = DATA/'dataset-validation.json'
    paths = [anchor, original, inventory, DATA/'weights/backbone.json',
             *(Path(f'outputs/task0{n}/verification.json') for n in (14,15,16,17))]
    ref = read(anchor)
    manifest = read(original)
    if digest(original) != ref['task013_split_sha256']:
        raise ValueError('Frozen dataset manifest differs')
    inv = read(inventory)
    hashes = {r['path']: r['sha256'] for r in inv['files']}
    groups = inv['decoded_duplicate_groups']
    if groups:
        raise ValueError('Unexpected decoded duplicate inventory; reconcile before selecting fit sources')
    inputs = {}
    categories = {}
    for c in CATEGORIES:
        case = ref['categories'][c]['splits']
        if any(names != manifest['categories'][c][role] for role, names in case.items()):
            raise ValueError('Split order differs from original')
        fit, cal, test = (case[k] for k in ('train','calibration','test'))
        normal = sum('/good/' in n for n in test)
        if (len(fit),len(cal),normal,len(test)-normal) != REVIEWED[c]:
            raise ValueError('Frozen category size changed')
        if len(set(fit+cal+test)) != len(fit+cal+test) or any('/train/good/' not in p for p in fit+cal):
            raise ValueError('Overlapping or non-normal fit/calibration sources')
        ordered = sorted(fit, key=lambda p: (hashlib.sha256(f'18:{c}:{p}'.encode()).hexdigest(), p))
        blocked = {hashes[n] for n in cal+test}
        chosen = []
        for n in ordered:
            h = hashes[n]
            if h not in blocked:
                chosen.append(n)
                blocked.add(h)
        if len(chosen) < 80:
            raise ValueError('Insufficient distinct fitting normals')
        for n in fit+cal+test:
            inputs[n] = hashes[n]
        categories[c] = {**case, 'references': chosen[:64], 'development': chosen[64:80],
                         'benchmark': fit[:5]}
    expected = {'anchor_sha256': {str(p):digest(p) for p in paths}, 'inputs': inputs,
                'categories': categories, 'selection': 'Sort by SHA256(18:category:source-path), path ties, content-deduplicate and exclude reserved/test content.',
                'hypothesis_context': 'Retrospective TASK 014–017 outcomes informed the hypothesis. Their labels do not select any TASK 018 parameter.',
                'design': {'backbone':'verified Wide ResNet50-2 V1', 'input':512, 'feature':'unpooled layer1',
                           'fine_side':128, 'stride':4, 'channels':256, 'common_side':256,
                           'reference_count':64, 'development_count':16, 'retrieval_count':4,
                           'descriptor_cells':4, 'descriptor':'cell means of unit vectors, concatenate and L2-normalize',
                           'ring_chebyshev':2, 'match_radius_chebyshev':2, 'match_chunk_rows':2048,
                           'reference_storage':'float16; renormalize and match in float32 IEEE',
                           'raw_parity_max_error':.001, 'score_parity_max_error':.02,
                           'development_decision_parity_min':.999,
                           'scale_quantile':'linear pooled Q50 and Q95-Q50, unclipped',
                           'fusion':['A=P','B=.5*(z_P+z_L)','C=B+.5*z_D'],
                           'fine_resize':'nearest, no additional smoothing',
                           'calibration':'strict greater than higher Q95 of normal maxima',
                           'recall_loss_limit':.02, 'macro_recall':.9, 'macro_iou':.6,
                           'historical_delta':'Per-category relative dispersion (Q95-Q50)/Q50 of raw TASK 016 512 control development normal patches. Common dimensionless positive multiplier expressed in each saved score family units. Never uses reserved calibration frames to derive scale.',
                           'new_delta':'positive fused-map pooled Q95-Q50 on the 16 fitting-only development normals',
                           'category_frontier_bounds':'max-plus DP with 0.001 recall bins, down/up rounding for feasible lower and optimistic upper bounds',
                           'bootstrap':'1000 paired image resamples stratified by category and label',
                           'bench':'A,B,C,C,B,A; first five fit normals; 10 warmups then 25 frames per block; CUDA synchronized'},
                'storage_limit_bytes': LIMIT, 'gpu_time_limit_seconds': GPU_LIMIT,
                'physical_groups_available':False}
    p = ROOT/'protocol.json'
    if p.exists():
        old = read(p)
        if {k:v for k,v in old.items() if k != 'frozen_utc'} != expected:
            raise ValueError('Frozen protocol differs')
        return old
    expected['frozen_utc'] = now()
    atomic_json(p, expected)
    return expected


def source(path, plan):
    file = DATA/'dataset'/path
    if digest(file) != plan['inputs'][path]:
        raise ValueError(f'Source bytes changed: {path}')
    return file


def owner(kind, category=None):
    return {'protocol_sha256':digest(ROOT/'protocol.json'), 'stage':kind, 'category':category}


def space(extra=0):
    if tree_bytes(ROOT)+extra > LIMIT:
        raise MemoryError('Task 018 storage ceiling')


def stage(where, identity):
    final = ROOT/where
    if final.exists():
        check(final, identity)
        return final, None
    temp = final.with_name(final.name+'.staging')
    if temp.exists():
        if (temp/'receipt.json').exists():
            check(temp, identity)
            publish(temp, final)
            return final, None
        temp.rename(temp.with_name(temp.name+f'.interrupted-{time.time_ns()}'))
    temp.mkdir(parents=True)
    return final, temp


def check(path, identity):
    r = inspect_stage(path)
    if r is None or any(r.get(k) != v for k,v in identity.items()):
        raise ValueError(f'Wrong stage identity: {path}')
    return r


def finish(final, temp, identity, metadata):
    atomic_json(temp/'result.json', metadata)
    space()
    seal(temp, identity)
    publish(temp, final)


@contextmanager
def lock():
    with (ROOT/'runner.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


if __name__ == '__main__':
    print(freeze()['frozen_utc'], flush=True)
