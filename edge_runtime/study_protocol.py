"""Freeze Task 020 source identities and publish resumable evidence."""

from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import time

from edge_runtime.runtime import BACKENDS, CHECKPOINT, CHECKPOINT_SHA256, REFERENCE, TASK015
from high_resolution_patchcore.runtime import read_protocol, utc
from multicategory.state import atomic_json, digest, inspect_stage, publish, seal, tree_bytes
from quality_supervisor.protocol import CATEGORIES, DATA, read

ROOT = Path('outputs/task020')
TASK019 = Path('outputs/task019')
DISK_LIMIT = 4 * 1024**3
GPU_LIMIT_SECONDS = 30 * 60
WARMUP = 10
ITERATIONS = 25
NORMALS = 6
INPUTS_PER_BLOCK = 5
EXPECTED_IMAGES = 484
SOURCE_PATHS = [
    'edge_runtime/runtime.py', 'edge_runtime/study_protocol.py', 'edge_runtime/study.py',
    'edge_runtime/analyze.py', 'baseline/run.py', 'baseline/data.py',
    'high_resolution_patchcore/compare.py', 'robustness/metrics.py',
    'inspection/service.py',
]


def capacity(extra=0):
    if tree_bytes(ROOT) + extra > DISK_LIMIT or shutil.disk_usage(ROOT).free < extra + 512 * 1024**2:
        raise MemoryError('Task 020 disk limit or host disk headroom reached')


@contextmanager
def lock():
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'runner.lock').open('a') as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def verify_identities(hashes):
    for path, expected in hashes.items():
        if digest(path) != expected:
            raise ValueError(f'Frozen identity changed: {path}')


def source(name, plan):
    path = DATA / 'dataset' / name
    if digest(path) != plan['inputs'][name]:
        raise ValueError(f'Frozen source image changed: {name}')
    return path


def order(category, modes):
    index = CATEGORIES.index(category) % len(modes)
    rotated = modes[index:] + modes[:index]
    return rotated + rotated[::-1]


def freeze():
    original, manifest = read_protocol()
    previous = read(TASK019 / 'protocol.json')
    previous_verification = read(TASK019 / 'verification.json')
    if not previous_verification['passed']:
        raise ValueError('Task 019 verification did not pass')
    if previous_verification['evidence_sha256'][str(TASK019 / 'protocol.json')] != digest(TASK019 / 'protocol.json'):
        raise ValueError('Task 019 protocol verification differs')
    verify_identities(previous['anchors'])
    verify_identities({str(CHECKPOINT): CHECKPOINT_SHA256})

    cases = {}
    inputs = {}
    seen = set()
    for category in CATEGORIES:
        splits = original['categories'][category]['splits']
        fitting = set(splits['train'])
        calibration = set(splits['calibration'])
        historical = splits['test']
        if (len(historical) != len(set(historical)) or seen.intersection(historical)
                or fitting & calibration or (fitting | calibration).intersection(historical)
                or any(not p.startswith(f'{category}/train/good/') for p in fitting | calibration)
                or historical != previous['categories'][category]['test']):
            raise ValueError(f'Invalid frozen split for {category}')
        seen.update(historical)
        normals = sorted(fitting, key=lambda p: hashlib.sha256(f'2020:{p}'.encode()).hexdigest())
        development = normals[:NORMALS]
        benchmark = normals[NORMALS:NORMALS + INPUTS_PER_BLOCK]
        if len(benchmark) != INPUTS_PER_BLOCK:
            raise ValueError('Insufficient independent normal image identities')
        for name in development + benchmark + historical:
            absolute = str(DATA / 'dataset' / name)
            expected = manifest['inputs'][absolute]
            if name in previous['source_hashes'] and expected != previous['source_hashes'][name]:
                raise ValueError(f'Historical manifests disagree: {name}')
            inputs[name] = expected
        cases[category] = {'development': development, 'benchmark': benchmark, 'historical': historical}
    if len(seen) != EXPECTED_IMAGES:
        raise ValueError('Unexpected historical cohort size')

    consumed = [str(TASK019 / name) for name in ('protocol.json', 'verification.json', 'quality-freeze.json',
                                                 'calibration-gate.json', 'operational-contract.json')]
    consumed += [str(TASK015 / 'analysis/receipt.json')]
    for category in CATEGORIES:
        consumed += [
            str(TASK019 / 'calibration' / category / 'receipt.json'),
            str(TASK015 / 'evaluation' / f'{category}-512' / 'result.json'),
        ]
    weights_and_banks = {
        str(CHECKPOINT): {'bytes': CHECKPOINT.stat().st_size, 'sha256': CHECKPOINT_SHA256},
    }
    for category in CATEGORIES:
        bank = TASK015 / 'fit' / f'{category}-512' / 'memory-bank.pt'
        weights_and_banks[str(bank)] = read(bank.parent / 'receipt.json')['artifacts'][bank.name]
    plan = {
        'schema_version': 1,
        'historic_anchors': {**previous['anchors'], **{p: digest(p) for p in consumed}},
        'source_sha256': {p: digest(p) for p in SOURCE_PATHS},
        'weights_and_banks': weights_and_banks,
        'inputs': inputs,
        'cases': cases,
        'backends': list(BACKENDS),
        'reference': REFERENCE,
        'benchmark': {
            'batch_size': 1, 'warmup_per_block': WARMUP, 'iterations_per_block': ITERATIONS,
            'blocks_per_mode_per_category': 2, 'input_count': INPUTS_PER_BLOCK,
            'order': 'Category rotation of the admitted backends followed by its reverse.',
            'boundary': 'Local file read/decode through CPU score map, mask, scalar and stage timing materialization.',
            'diagnostics': False,
            'synchronization': 'Synchronize CUDA immediately before and after GPU work on every request.',
            'cold_definition': 'New instance, empty CUDA caching allocator and first full prediction within shared process.',
        },
        'precision': {
            'default_math': 'Deterministic IEEE FP32 CUDA in the frozen environment. All scoring and cutoffs stay FP32.',
            'mixed': 'CUDA autocast FP16 only inside backbone; each layer output is promoted to FP32 before pooling.',
            'channels_last': 'FP32 channels-last convolution weights and inputs; original downstream operations.',
            'cached': '1024-row chunks, full bank, reference clamp/sqrt before min, cached FP32 bank norms. Original support top-k.',
            'common': 'Direct common-grid path, no unused native-resolution Gaussian or redundant CUDA validation.',
        },
        'historical_rule': 'A single retrospective comparison with frozen candidates and no tuning after admission.',
        'shortlist_rule': 'Every initialized finite candidate with matching feature shapes and a completed normal profile advances.',
        'decision_rule': {
            'mandatory': 'Exact historical image decisions and binary masks, stable initialization and all artifacts frozen.',
            'preference': 'Require the candidate to win at least three category medians and four matched mirrored pair comparisons, with >=10% pooled median improvement and no pooled p95 regression, or >=15% lower peak allocated/reserved memory without >5% pooled median or p95 regression. Prefer greater median improvement, then lower peak allocated bytes.',
        },
        'relative_error_floor': 1e-6,
        'limits': {'disk_bytes': DISK_LIMIT, 'gpu_worker_seconds': GPU_LIMIT_SECONDS},
    }
    path = ROOT / 'protocol.json'
    if path.exists():
        existing = read(path)
        if {k: v for k, v in existing.items() if k != 'frozen_at_utc'} != plan:
            raise ValueError('Task 020 protocol changed after freeze')
        return existing
    plan['frozen_at_utc'] = utc()
    atomic_json(path, plan)
    return plan


def verify_frozen(plan):
    verify_identities(plan['historic_anchors'])
    verify_identities(plan['source_sha256'])
    verify_identities({path: item['sha256'] for path, item in plan['weights_and_banks'].items()})


def stage_owner(label, gate=None):
    owner = {'stage': label, 'protocol_sha256': digest(ROOT / 'protocol.json')}
    if gate is not None:
        owner['normal_gate_sha256'] = digest(gate)
    return owner


def stage_check(directory, owner):
    record = inspect_stage(directory)
    if record is None or any(record.get(k) != v for k, v in owner.items()):
        raise ValueError(f'Unverified Task 020 evidence: {directory}')
    return record


def stage(label, *, gate=None):
    owner = stage_owner(label, gate)
    final = ROOT / label
    if final.exists():
        stage_check(final, owner)
        return final, None
    staging = final.with_name(final.name + '.staging')
    if staging.exists():
        if (staging / 'receipt.json').exists():
            stage_check(staging, owner)
            publish(staging, final)
            return final, None
        staging.rename(staging.with_name(f'{staging.name}.interrupted-{time.time_ns()}'))
    capacity(4 * 1024**2)
    staging.mkdir(parents=True)
    return final, staging


def finish(label, final, staging, result, *, gate=None):
    atomic_json(staging / 'result.json', result)
    capacity(1024**2)
    seal(staging, stage_owner(label, gate))
    publish(staging, final)


def worker_identity():
    return {
        'pid': os.getpid(),
        'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'network_namespace': str(Path('/proc/self/ns/net').readlink()),
    }


@contextmanager
def worker_budget():
    """Charge each CUDA worker; keep abrupt exits visible rather than dropping time."""
    previous = list((ROOT / 'workers').glob('*/started.json'))
    spent = 0.
    for start_file in previous:
        receipt = start_file.with_name('receipt.json')
        if not receipt.is_file():
            raise RuntimeError(f'Unaccounted GPU worker {start_file.parent}; reconcile its elapsed time before retry')
        spent += read(receipt)['seconds']
    if spent >= GPU_LIMIT_SECONDS:
        raise TimeoutError('Task 020 cumulative GPU worker limit reached')
    directory = ROOT / 'workers' / str(time.time_ns())
    identity = {**worker_identity(), 'utc': utc(), 'prior_gpu_worker_seconds': spent}
    atomic_json(directory / 'started.json', identity)
    start = time.monotonic()

    def bound():
        if spent + (time.monotonic() - start) >= GPU_LIMIT_SECONDS - 5:
            raise TimeoutError('Task 020 cumulative GPU worker limit reached')

    success = False
    try:
        yield bound, directory.name
        success = True
    finally:
        atomic_json(directory / 'receipt.json', {
            **identity, 'finished_utc': utc(), 'seconds': time.monotonic() - start, 'success': success,
        })
