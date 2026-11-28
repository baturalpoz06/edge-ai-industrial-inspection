"""Reduce sealed Task 020 captures and select the operational backend."""

import itertools

import numpy as np

from edge_runtime.runtime import REFERENCE
from edge_runtime.study import GATE, error_stats
from edge_runtime.study_protocol import CATEGORIES, ROOT, TASK015, lock, stage_check, stage_owner, verify_frozen
from high_resolution_patchcore.compare import image_metrics, native_metrics
from multicategory.state import atomic_json, digest, tree_bytes
from quality_supervisor.protocol import read, sealed_file
from reference_localization.audit import checked_analysis, geometry
from robustness.metrics import describe

METRICS = ('image_auroc', 'image_recall', 'pixel_iou', 'pixel_recall', 'pixel_ap')
LATENCY = 'end_to_end_ms'


def capture(category, backend, names, cuts, bank_hash):
    label = f'historical/{category}/{backend}'
    directory = ROOT / label
    stage_check(directory, stage_owner(label, GATE))
    meta = read(directory / 'result.json')
    if (meta['identity']['backend'] != backend or meta['identity']['memory_bank_sha256'] != bank_hash
            or meta['thresholds'] != cuts or meta['count'] != len(names)):
        raise ValueError('Runtime identity, cardinality, or cutoff mismatch')
    with np.load(directory / 'predictions.npz', allow_pickle=False) as record:
        if record['paths'].tolist() != names:
            raise ValueError('Historical ordering mismatch')
        image, grid = record['image'], record['common']
        decisions, masks = record['image_decisions'], record['binary_masks_packbits']
    if (image.shape != (len(names),) or grid.shape != (len(names), 256, 256)
            or not np.array_equal(image > cuts['image'], decisions)
            or not np.array_equal(np.packbits((grid > cuts['common']).reshape(len(names), -1), axis=1), masks)):
        raise ArithmeticError('Persisted decision or mask diverges from strict threshold contract')
    return image, grid, decisions, masks


def metrics(names, item, gt, cuts):
    im = image_metrics(names, item[0], cuts['image'])
    px = native_metrics(names, item[1], gt, cuts['common'])
    return {
        'image_auroc': im['auroc'], 'image_recall': im['recall'],
        'pixel_iou': px['decision']['iou'], 'pixel_recall': px['decision']['recall'],
        'pixel_ap': px['ranking']['average_precision'],
    }


def historical_results(plan, modes):
    result = {}
    for category in CATEGORIES:
        names = plan['cases'][category]['historical']
        folder = f'{category}-512'
        cuts = read(sealed_file(TASK015 / 'calibration' / folder, 'result.json')[0])['thresholds']
        cuts = {k: cuts[k] for k in ('image', 'common')}
        bank_hash = plan['weights_and_banks'][str(TASK015 / 'fit' / folder / 'memory-bank.pt')]['sha256']
        gt = geometry(category, names)
        base = capture(category, REFERENCE, names, cuts, bank_hash)
        archive, _ = sealed_file(TASK015 / 'evaluation' / folder, 'predictions.npz')
        with np.load(archive, allow_pickle=False) as frozen:
            if not (np.array_equal(base[0], frozen['image']) and np.array_equal(base[1], frozen['common'])):
                raise ArithmeticError('Reference lost exact archive agreement')
        base_metrics = metrics(names, base, gt, cuts)
        scientific = checked_analysis(15, category)['results']['512']
        frozen_metrics = dict(zip(METRICS, (scientific['image']['auroc'], scientific['image']['recall'],
                              scientific['common']['all']['iou'], scientific['common']['all']['recall'],
                              scientific['common']['ranking']['average_precision'])))
        if any(abs(base_metrics[k] - frozen_metrics[k]) > 1e-12 for k in METRICS):
            raise ArithmeticError(f'Scientific metric implementation mismatch for {category}')
        result[category] = {}
        for mode in modes:
            candidate = base if mode == REFERENCE else capture(category, mode, names, cuts, bank_hash)
            changed_image = candidate[2] != base[2]
            xor_bits = np.unpackbits(candidate[3] ^ base[3], axis=1).sum(axis=1)
            comparison = base_metrics if mode == REFERENCE else metrics(names, candidate, gt, cuts)
            result[category][mode] = {
                'count': len(names), 'metrics': comparison,
                'metric_deltas': {k: comparison[k] - base_metrics[k] for k in METRICS},
                'thresholds': cuts, 'bank_sha256': bank_hash,
                'image_score_error': error_stats(base[0], candidate[0]),
                'pixel_score_error': error_stats(base[1], candidate[1]),
                'image_decision_disagreements': int(changed_image.sum()),
                'images_with_mask_disagreements': int(np.count_nonzero(xor_bits)),
                'binary_mask_disagreement_pixels': int(xor_bits.sum()),
                'per_image': [
                    {'path': p, 'reference_score': float(base[0][i]), 'score': float(candidate[0][i]),
                     'reference_anomaly': bool(base[2][i]), 'anomaly': bool(candidate[2][i]),
                     'image_disagrees': bool(changed_image[i]), 'mask_disagreement_pixels': int(xor_bits[i])}
                    for i, p in enumerate(names)
                ],
            }
            del candidate
        print('ANALYSIS VERIFIED', category, len(names), flush=True)
    return result


def measure_summary(blocks):
    samples = list(itertools.chain.from_iterable(b['measurements'] for b in blocks))
    fields = samples[0].keys() - {'path'}
    elapsed = [r[LATENCY] for r in samples]
    return {
        'stage_latency_ms': {k: describe([r[k] for r in samples]) for k in sorted(fields)},
        'end_to_end_throughput_images_per_sec': 1000 * len(elapsed) / sum(elapsed),
        'cold_start_ms': describe([b['cold_start_ms'] for b in blocks]),
        'first_request_ms': describe([b['first_request_ms'] for b in blocks]),
        'initialization_ms': {k: describe([b['initialization_ms'][k] for b in blocks])
                              for k in blocks[0]['initialization_ms']},
        'memory': {
            'warm_peak_allocated_bytes': max(b['warm_cuda_memory']['peak_allocated_bytes'] for b in blocks),
            'warm_peak_reserved_bytes': max(b['warm_cuda_memory']['peak_reserved_bytes'] for b in blocks),
            'cold_peak_allocated_bytes': max(b['cold_cuda_memory']['peak_allocated_bytes'] for b in blocks),
            'cold_peak_reserved_bytes': max(b['cold_cuda_memory']['peak_reserved_bytes'] for b in blocks),
            'peak_sampled_host_rss_bytes': max(b['host_rss_warm_peak_sampled_bytes'] for b in blocks),
            'host_peak_rss_minus_pre_init_bytes': max(b['host_rss_warm_peak_sampled_bytes']
                                                     - b['host_rss_before_init_bytes'] for b in blocks),
            'process_cumulative_hwm_bytes': max(b['host_hwm_after_block_bytes'] for b in blocks),
        },
    }


def difference(reference, candidate):
    return {'speedup': reference / candidate, 'reduction_percent': 100 * (reference - candidate) / reference}


def latency_difference(reference, candidate):
    return {q: difference(reference['stage_latency_ms'][LATENCY][q], candidate['stage_latency_ms'][LATENCY][q])
            for q in ('median', 'p95')}


def benchmark_results(plan, gate):
    group = {}
    session_ids = set()
    for category in CATEGORIES:
        label = f'benchmark/{category}'
        stage_check(ROOT / label, stage_owner(label, GATE))
        record = read(ROOT / label / 'result.json')
        session_ids.add(record['worker_id'])
        blocks = record['blocks']
        order = gate['benchmark_orders'][category]
        if [b['backend'] for b in blocks] != order or order != order[::-1]:
            raise ValueError('Benchmark order did not match frozen balanced sequence')
        n = plan['benchmark']['iterations_per_block']
        paths = plan['cases'][category]['benchmark']
        expected = [paths[i % len(paths)] for i in range(n)]
        if any([r['path'] for r in b['measurements']] != expected for b in blocks):
            raise ValueError('Unmatched warm input identities')
        group[category] = {mode: [block for block in blocks if block['backend'] == mode]
                           for mode in gate['backends']}
    per_category = {category: {m: measure_summary(b) for m, b in modes.items()}
                    for category, modes in group.items()}
    pooled = {mode: measure_summary(list(itertools.chain.from_iterable(group[c][mode] for c in CATEGORIES)))
              for mode in gate['backends']}
    for mode in gate['backends']:
        entry = pooled[mode]
        entry['comparison_vs_reference'] = latency_difference(pooled[REFERENCE], entry)
        entry['per_category_comparison_vs_reference'] = {}
        for category in CATEGORIES:
            a, b = per_category[category][REFERENCE], per_category[category][mode]
            entry['per_category_comparison_vs_reference'][category] = latency_difference(a, b)
        # Pair each occurrence with the reference from the same half of the
        # mirrored sequence. Retain both block and matched frame variability.
        pairs = []
        frame_diffs = []
        for category in CATEGORIES:
            for half, (a, b) in enumerate(zip(group[category][REFERENCE], group[category][mode], strict=True)):
                a_ms = np.array([r[LATENCY] for r in a['measurements']])
                b_ms = np.array([r[LATENCY] for r in b['measurements']])
                pairs.append({'category': category, 'half': half + 1,
                              'reference_median_ms': float(np.median(a_ms)),
                              'candidate_median_ms': float(np.median(b_ms)),
                              'median_difference_ms': float(np.median(a_ms) - np.median(b_ms))})
                frame_diffs.extend(a_ms - b_ms)
        entry['paired_block_medians'] = pairs
        entry['paired_per_frame_latency_difference_ms'] = describe(frame_diffs)
    return {'worker_ids': sorted(session_ids), 'category': per_category, 'pooled': pooled}


def recommendation(historical_totals, benchmark, modes):
    results = {}
    pooled = benchmark['pooled']
    raw = pooled[REFERENCE]['memory']
    options = []
    for mode in modes:
        if mode == REFERENCE:
            continue
        evidence = pooled[mode]
        compared = evidence['comparison_vs_reference']
        err = historical_totals[mode]
        exact = err['image_decision_disagreements'] == err['binary_mask_disagreement_pixels'] == 0
        category_wins = sum(c['median']['reduction_percent'] > 0
                            for c in evidence['per_category_comparison_vs_reference'].values())
        block_wins = sum(x['median_difference_ms'] > 0 for x in evidence['paired_block_medians'])
        median = compared['median']['reduction_percent']
        p95 = compared['p95']['reduction_percent']
        mem_reduction = {k: difference(raw[k], evidence['memory'][k])['reduction_percent']
                         for k in ('warm_peak_allocated_bytes', 'warm_peak_reserved_bytes')}
        latency_benefit = median >= 10 and p95 >= 0 and category_wins >= 3 and block_wins >= 4
        memory_benefit = max(mem_reduction.values()) >= 15 and min(median, p95) >= -5
        eligible = exact and (latency_benefit or memory_benefit)
        if eligible:
            options.append((median, -evidence['memory']['warm_peak_allocated_bytes'], mode))
        results[mode] = {
            'decision_and_mask_parity': exact, 'latency_benefit': latency_benefit,
            'memory_benefit': memory_benefit, 'eligible': eligible, 'category_median_wins': category_wins,
            'matched_pair_median_wins': block_wins, 'memory_reduction_percent': mem_reduction,
        }
    selected = max(options)[2] if options else REFERENCE
    return {'backend': selected, 'assessments': results}


def main():
    with lock():
        plan = read(ROOT / 'protocol.json')
        verify_frozen(plan)
        gate = read(GATE)
        done = read(ROOT / 'gpu-complete.json')
        if done['normal_gate_sha256'] != digest(GATE) or done['protocol_sha256'] != digest(ROOT / 'protocol.json'):
            raise ValueError('GPU completion receipt disagrees with frozen protocol')
        modes = gate['backends']
        historical = historical_results(plan, modes)
        totals = {}
        for mode in modes:
            categories = [historical[c][mode] for c in CATEGORIES]
            totals[mode] = {
                'images': sum(c['count'] for c in categories),
                'macro_metrics': {k: float(np.mean([c['metrics'][k] for c in categories])) for k in METRICS},
                **{k: sum(c[k] for c in categories)
                   for k in ('image_decision_disagreements', 'images_with_mask_disagreements',
                             'binary_mask_disagreement_pixels')},
            }
        benchmark = benchmark_results(plan, gate)
        selected = recommendation(totals, benchmark, modes)
        workers = {p.parent.name: read(p) for p in (ROOT / 'workers').glob('*/receipt.json')}
        summary = {
            'retrospective': True, 'protocol_sha256': digest(ROOT / 'protocol.json'),
            'normal_gate_sha256': digest(GATE), 'backends': modes,
            'historical': totals, 'benchmark': benchmark, 'recommendation': selected,
            'frozen_model_and_bank_bytes': sum(x['bytes'] for x in plan['weights_and_banks'].values()),
            'additional_deployment_weight_bytes': {mode: 0 for mode in modes},
            'cuda_audit': read(ROOT / 'workers' / done['worker_id'] / 'capabilities.json'),
            'gpu_worker_seconds_at_analysis': sum(w['seconds'] for w in workers.values()),
            'additional_output_bytes_before_summary': tree_bytes(ROOT),
        }
        atomic_json(ROOT / 'historical-results.json', historical)
        atomic_json(ROOT / 'summary.json', summary)
        print('RECOMMENDED', selected['backend'], flush=True)


if __name__ == '__main__':
    main()
