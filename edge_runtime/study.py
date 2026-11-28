"""CUDA capability audit, development profiles, benchmarks, and historical capture."""

import gc
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from dashboard.lease import BackendLease
from edge_runtime.runtime import BACKENDS, LAYERS, REFERENCE, PatchCoreRuntime, configure_cuda, pc, torch
from edge_runtime.study_protocol import (
    CATEGORIES, ITERATIONS, ROOT, TASK015, WARMUP, capacity, finish, freeze, lock, order,
    source, stage, stage_check, stage_owner, worker_budget,
)
from high_resolution_patchcore.runtime import admission
from multicategory.state import atomic_file, atomic_json, digest
from quality_supervisor.protocol import read, sealed_file
from robustness.metrics import describe

GATE = ROOT / 'normal-gate.json'
FEATURE_SHAPES = {
    'layer2': [1, 512, 64, 64], 'layer3': [1, 1024, 32, 32],
    'embedding': [4096, 1536], 'distances': [4096], 'indices': [4096],
}


def command(*args):
    proc = subprocess.run(args, capture_output=True, text=True, timeout=10, check=False)
    return {'returncode': proc.returncode, 'stdout': proc.stdout.strip(), 'stderr': proc.stderr.strip()}


def installed_module(name):
    spec = importlib.util.find_spec(name)
    return None if spec is None else spec.origin


def capabilities():
    explicit = ('onnx', 'onnxscript', 'onnxruntime', 'tensorrt', 'torch_tensorrt', 'triton')
    modules = {name: installed_module(name) for name in explicit}
    tools = {name: shutil.which(name) for name in ('trtexec', 'nsys', 'nvcc', 'gcc')}
    providers = []
    if modules['onnxruntime']:
        import onnxruntime
        providers = onnxruntime.get_available_providers()
    library_info = command('ldconfig', '-p') if shutil.which('ldconfig') else {'stdout': ''}
    libraries = [line.strip() for line in library_info['stdout'].splitlines()
                 if 'nvinfer' in line or 'onnxruntime' in line]
    smi = command('nvidia-smi',
                  '--query-gpu=name,driver_version,memory.total,memory.free,pstate,temperature.gpu,'
                  'power.draw,clocks.current.sm,clocks.current.memory', '--format=csv')
    if smi['returncode']:
        raise RuntimeError(f"NVIDIA hardware query failed: {smi['stderr']}")
    probe = float(torch.arange(16, device='cuda').square().sum().item())
    if probe != 1240.:
        raise ArithmeticError('CUDA arithmetic smoke probe failed')
    return {
        'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
        'dependencies': {name: importlib.metadata.version(name) for name in
                         ('torch', 'torchvision', 'anomalib', 'timm', 'pillow', 'numpy', 'scikit-learn')},
        'gpu': admission(), 'nvidia_smi': smi, 'gpu_compute_capability': list(torch.cuda.get_device_capability(0)),
        'cuda_build': torch.version.cuda, 'cudnn_version': torch.backends.cudnn.version(),
        'cuda_probe_sum_squares': probe, 'modules': modules, 'tools': tools,
        'available_execution_providers': providers, 'deployment_loader_libraries': libraries,
        'torch_onnx_export_callable': callable(torch.onnx.export),
        'anomalib_onnx_mixin': str(Path('anomalib/models/components/base/export_mixin')),
        'cpu_threads': torch.get_num_threads(), 'host_memory': Path('/proc/meminfo').read_text().splitlines()[:5],
        'allocator': torch.cuda.get_allocator_backend(),
        'matmul_fp32_precision': torch.backends.cuda.matmul.fp32_precision,
        'convolution_fp32_precision': torch.backends.cudnn.conv.fp32_precision,
        'deterministic': torch.are_deterministic_algorithms_enabled(),
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cublas_workspace_config': os.getenv('CUBLAS_WORKSPACE_CONFIG'),
    }


def rss():
    return {line.split(':')[0]: int(line.split()[1]) * 1024
            for line in Path('/proc/self/status').read_text().splitlines()
            if line.startswith(('VmRSS:', 'VmHWM:'))}


def release(runtime):
    runtime.close()
    gc.collect()
    torch.cuda.empty_cache()


def error_stats(expected, observed, *, percentiles=True):
    if expected.shape != observed.shape or not np.isfinite(observed).all():
        raise ArithmeticError('Nonfinite or misshaped numerical witness')
    error = np.abs(expected - observed)
    relative = error / np.maximum(np.abs(expected), 1e-6)
    result = {'different': int(np.count_nonzero(error)), 'count': error.size}
    for label, values in [('absolute', error), ('relative', relative)]:
        result[label] = {'mean': float(values.mean(dtype=np.float64)), 'max': float(values.max())}
        if percentiles:
            result[label]['p95'] = float(np.quantile(values, .95))
    return result


def signature(result, found):
    return {
        'image_score': result.anomaly_score, 'image_decision': result.image_decision,
        'score_map': result.score_map, 'mask': result.binary_mask,
        **{k: v.detach().float().cpu().numpy() if k != 'indices' else v.detach().cpu().numpy()
           for k, v in found.items()},
    }


def numerical(expected, observed):
    errors = {k: error_stats(np.atleast_1d(expected[k]), np.atleast_1d(observed[k]))
              for k in ('image_score', 'score_map', 'layer2', 'layer3', 'embedding', 'distances')}
    changed = expected['indices'] != observed['indices']
    same_distance = expected['distances'] == observed['distances']
    max_pos = int(np.argmax(expected['distances']))
    current_max = int(np.argmax(observed['distances']))
    return {
        'errors': errors,
        'index_changes': int(changed.sum()),
        'index_changes_with_identical_reported_distance': int((changed & same_distance).sum()),
        'zero_nn_distances': int((observed['distances'] == 0).sum()),
        'reference_worst_patch': max_pos, 'candidate_worst_patch': current_max,
        'reference_reweight_anchor_bank_index': int(expected['indices'][max_pos]),
        'candidate_reweight_anchor_bank_index': int(observed['indices'][current_max]),
        'image_decision_changed': observed['image_decision'] != expected['image_decision'],
        'binary_pixels_changed': int((observed['mask'] != expected['mask']).sum()),
    }


def develop(category, plan, bound):
    label = f'development/{category}'
    final, staging = stage(label)
    if staging is None:
        return read(final / 'result.json')
    references = {}
    rows = {}
    paths = {name: source(name, plan) for name in plan['cases'][category]['development']}
    for backend in BACKENDS:
        bound()
        runtime = None
        try:
            runtime = PatchCoreRuntime(category, backend)
            records = []
            for name, path in paths.items():
                bound()
                operating = runtime.inspect_file(path)
                found = {}
                detailed = runtime._inspect(path, from_path=True, detailed=True, trace=found)
                shapes = {k: list(v.shape) for k, v in found.items()}
                if shapes != FEATURE_SHAPES:
                    raise ArithmeticError(f'Unexpected feature shapes: {shapes}')
                if (operating.anomaly_score != detailed.anomaly_score
                        or not np.array_equal(operating.score_map, detailed.score_map)):
                    raise ArithmeticError('Detailed reconstruction differs from active runtime')
                observed = signature(detailed, found)
                if backend == REFERENCE:
                    references[name] = observed
                records.append({
                    'path': name, 'profile_ms': detailed.timing_ms,
                    'layer_dtypes': {layer: str(found[layer].dtype) for layer in LAYERS},
                    'parity': numerical(references[name], observed),
                })
                del found, observed
            rows[backend] = {
                'admitted': True, 'records': records, 'feature_shapes': FEATURE_SHAPES,
                'memory_bank_sha256': runtime.identity.memory_bank_sha256,
                'initialization_ms': runtime.initialization_ms,
                'profile_summary_ms': {
                    k: describe([r['profile_ms'][k] for r in records]) for k in records[0]['profile_ms']
                },
            }
        except (ArithmeticError, RuntimeError, ValueError) as error:
            if backend == REFERENCE:
                raise
            rows[backend] = {'admitted': False, 'reason': str(error)}
        finally:
            if runtime is not None:
                release(runtime)
    result = {'category': category, 'records': rows}
    finish(label, final, staging, result)
    return result


def freeze_gate(development):
    receipts = {}
    for category in CATEGORIES:
        label = f'development/{category}'
        stage_check(ROOT / label, stage_owner(label))
        receipts[category] = digest(ROOT / label / 'receipt.json')
    active = [mode for mode in BACKENDS if all(
        development[category]['records'][mode]['admitted'] for category in CATEGORIES)]
    if not active or active[0] != REFERENCE:
        raise RuntimeError('The reference runtime did not complete normal preflight')
    gate = {
        'protocol_sha256': digest(ROOT / 'protocol.json'), 'development_receipts': receipts,
        'backends': active, 'benchmark_orders': {category: list(order(category, tuple(active)))
                                                 for category in CATEGORIES},
    }
    if GATE.exists():
        if read(GATE) != gate:
            raise ValueError('Existing historical admission gate differs from normal-only results')
    else:
        if (ROOT / 'historical').exists():
            raise ValueError('Historical capture predates the normal-only gate')
        atomic_json(GATE, gate)
    return gate


def kernel_profile(plan):
    label = 'profile/cuda-kernels'
    final, staging = stage(label, gate=GATE)
    if staging is None:
        return
    path = source(plan['cases']['bottle']['development'][0], plan)
    runtime = PatchCoreRuntime('bottle', REFERENCE)
    try:
        runtime.inspect_file(path)
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
            runtime.inspect_file(path)
        kernels = {}
        for event in profiler.events():
            if event.device_type.name != 'CUDA':
                continue
            record = kernels.setdefault(event.name, {'count': 0, 'total_microseconds': 0.})
            record['count'] += 1
            record['total_microseconds'] += event.time_range.elapsed_us()
        result = {'path': str(path), 'events': kernels,
                  'status': 'captured' if kernels else 'CUPTI returned no CUDA events'}
    except (RuntimeError, AssertionError) as error:
        result = {'status': 'CUDA kernel capture unavailable', 'reason': str(error)}
    finally:
        release(runtime)
    finish(label, final, staging, result, gate=GATE)


def benchmark(category, plan, gate, bound, worker_id):
    label = f'benchmark/{category}'
    final, staging = stage(label, gate=GATE)
    if staging is None:
        return
    files = [(name, source(name, plan)) for name in plan['cases'][category]['benchmark']]
    blocks = []
    for backend in gate['benchmark_orders'][category]:
        bound()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = rss()
        runtime = PatchCoreRuntime(category, backend)
        try:
            initialized = rss()
            cold = runtime.inspect_file(files[0][1])
            cold_memory = pc.memory()
            for iteration in range(WARMUP):
                bound()
                runtime.inspect_file(files[iteration % len(files)][1])
            torch.cuda.reset_peak_memory_stats()
            samples = []
            sampled_rss = []
            for iteration in range(ITERATIONS):
                bound()
                name, path = files[iteration % len(files)]
                result = runtime.inspect_file(path)
                samples.append({'path': name, **result.timing_ms})
                sampled_rss.append(rss()['VmRSS'])
            blocks.append({
                'backend': backend, 'identity': vars(runtime.identity), 'measurements': samples,
                'initialization_ms': runtime.initialization_ms,
                'first_request_ms': cold.timing_ms['end_to_end_ms'],
                'cold_start_ms': runtime.initialization_ms['total'] + cold.timing_ms['end_to_end_ms'],
                'cold_cuda_memory': cold_memory, 'warm_cuda_memory': pc.memory(),
                'host_rss_before_init_bytes': before['VmRSS'], 'host_rss_after_init_bytes': initialized['VmRSS'],
                'host_rss_warm_peak_sampled_bytes': max(sampled_rss),
                'host_hwm_after_block_bytes': rss()['VmHWM'],
            })
        finally:
            release(runtime)
    finish(label, final, staging, {'category': category, 'blocks': blocks, 'worker_id': worker_id}, gate=GATE)
    print('BENCHMARK SEALED', category, flush=True)


def historical(category, backend, plan, bound):
    label = f'historical/{category}/{backend}'
    final, staging = stage(label, gate=GATE)
    if staging is None:
        return
    names = plan['cases'][category]['historical']
    capacity(len(names) * (256**2 * 4 + 256**2 // 8 + 1024) + 2 * 1024**2)
    paths = [source(name, plan) for name in names]
    scores = np.empty(len(names), dtype=np.float64)
    grids = np.empty((len(names), 256, 256), dtype=np.float32)
    packed_masks = np.empty((len(names), 256**2 // 8), dtype=np.uint8)
    decisions = np.empty(len(names), dtype=bool)
    runtime = PatchCoreRuntime(category, backend)
    try:
        for i, path in enumerate(paths):
            bound()
            pred = runtime.inspect_file(path)
            scores[i] = pred.anomaly_score
            grids[i] = pred.score_map
            decisions[i] = pred.image_decision == 'ANOMALY'
            packed_masks[i] = np.packbits(pred.binary_mask.reshape(-1))
        thresholds = {'image': pred.image_threshold, 'common': pred.pixel_threshold}
        identity = vars(runtime.identity)
    finally:
        release(runtime)
    if backend == REFERENCE:
        captured = TASK015 / 'evaluation' / f'{category}-512'
        original, anchor_hash = sealed_file(captured, 'predictions.npz')
        with np.load(original, allow_pickle=False) as frozen:
            if (frozen['paths'].tolist() != names or not np.array_equal(frozen['image'], scores)
                    or not np.array_equal(frozen['common'], grids)):
                raise ArithmeticError(f'Live reference disagrees with historical capture: {category}')
    else:
        anchor_hash = None
    atomic_file(staging / 'predictions.npz', lambda f: np.savez(
        f, paths=np.asarray(names), image=scores, common=grids,
        binary_masks_packbits=packed_masks, image_decisions=decisions,
    ))
    finish(label, final, staging, {
        'identity': identity, 'thresholds': thresholds, 'count': len(names),
        'historical_reference_exact_sha256': anchor_hash,
    }, gate=GATE)
    print('HISTORICAL SEALED', category, backend, len(names), flush=True)


def sigterm(_signum, _frame):
    raise TimeoutError('CUDA worker interrupted by its execution watchdog')


def main():
    signal.signal(signal.SIGTERM, sigterm)
    with lock(), BackendLease(), worker_budget() as (bound, worker_id):
        start = time.perf_counter()
        configure_cuda()
        torch.cuda.synchronize()
        context_ms = (time.perf_counter() - start) * 1000
        plan = freeze()
        audit = capabilities()
        atomic_json(ROOT / 'workers' / worker_id / 'capabilities.json',
                    {**audit, 'first_context_configuration_ms': context_ms})
        print('AUDIT COMPLETE', audit['nvidia_smi']['stdout'], flush=True)
        development = {}
        for category in CATEGORIES:
            development[category] = develop(category, plan, bound)
            print('DEVELOPMENT SEALED', category,
                  [k for k, v in development[category]['records'].items() if v['admitted']], flush=True)
        gate = freeze_gate(development)
        kernel_profile(plan)
        for category in CATEGORIES:
            benchmark(category, plan, gate, bound, worker_id)
        for category in CATEGORIES:
            for backend in gate['backends']:
                historical(category, backend, plan, bound)
        atomic_json(ROOT / 'gpu-complete.json', {
            'worker_id': worker_id, 'protocol_sha256': digest(ROOT / 'protocol.json'),
            'normal_gate_sha256': digest(GATE), 'backends': gate['backends'],
        })


if __name__ == '__main__':
    main()
