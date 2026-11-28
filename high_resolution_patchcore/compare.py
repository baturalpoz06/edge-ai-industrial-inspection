"""Retrospective comparison from the sealed reference and candidate predictions."""

import fcntl
import time
from collections import Counter
from pathlib import Path

import numpy as np

from baseline.data import load_mask, matching_mask
from baseline.metrics import binary_metrics
from high_resolution_patchcore.protocol import CANDIDATES, CARDINALITY, CATEGORIES, REFERENCE, ROOT, SIZES, TASK014, key
from high_resolution_patchcore.visuals import render
from inspection.registry import SOURCE, read
from multicategory.state import atomic_json, digest, inspect_stage, publish, seal
from robustness.metrics import describe, rank_histogram, rank_metrics
from spatial_diagnosis.analyze import summarize_operating_point
from spatial_diagnosis.metrics import mask_metrics, spatial_geometry
from spatial_diagnosis.visuals import choose


def image_metrics(names, scores, threshold):
    labels = np.asarray(['/good/' not in name for name in names],dtype=bool)
    return {**binary_metrics(labels,scores),**mask_metrics(labels,scores>threshold),
            'threshold':threshold}


def fp_counts(row):
    bins = row['fp_distance_bins']
    return (sum(bins[:2]),sum(bins[-2:])) if bins is not None else (None,None)


def difference(new, reference):
    return new-reference if new is not None and reference is not None else None


def paired(reference, rows):
    compared = []
    for base,case in zip(reference,rows,strict=True):
        if (base['path'],base['stratum'],base['ground_truth_pixels'])!=(case['path'],case['stratum'],case['ground_truth_pixels']):
            raise ValueError('Paired comparison cohort/geometry mismatch')
        bnear,bfar = fp_counts(base)
        near,far = fp_counts(case)
        compared.append({
            'path':base['path'],'stratum':base['stratum'],
            **{k:difference(case[k],base[k]) for k in ('iou','dice','recall','precision','fp','fn','predicted_pixels','area_ratio')},
            'fp_within_8px':difference(near,bnear),'fp_over_32px':difference(far,bfar),
        })
    groups = {}
    for group in ('normal','anomalous','small','medium','large'):
        subset = [r for r in compared if (r['stratum']!='normal' if group=='anomalous' else r['stratum']==group)]
        result = {'images':len(subset)}
        for metric in ('iou','dice','recall','precision','fp','fn','predicted_pixels','area_ratio','fp_within_8px','fp_over_32px'):
            # Normal-image IoU can be 0 if any false alarm, but is null when
            # both masks are empty. Use normal FP and FPR for that cohort.
            if group=='normal' and metric in ('iou','dice','recall','precision','area_ratio'):
                continue
            values = [r[metric] for r in subset if r[metric] is not None]
            result[metric] = {'distribution':describe(values),'better':sum(v>0 for v in values) if metric=='iou' else None,
                              'worse':sum(v<0 for v in values) if metric=='iou' else None,
                              'unchanged':sum(v==0 for v in values) if metric=='iou' else None}
        groups[group] = result
    return groups,compared


def native_metrics(names, maps, gt, threshold):
    labels = np.asarray(['/good/' not in name for name in names],dtype=bool)
    ranks = rank_metrics(rank_histogram(gt,maps))
    decisions = mask_metrics(gt,maps>threshold)
    decisions['normal_pixel_fpr'] = mask_metrics(gt[~labels],maps[~labels]>threshold)['fpr']
    return {'ranking':ranks,'decision':decisions,'threshold':threshold,
            'count_nonempty_gt':int(gt.any(axis=(1,2)).sum())}


def validate_receipt(directory, fields):
    receipt = inspect_stage(directory)
    if receipt is None or any(receipt[k]!=v for k,v in fields.items()):
        raise ValueError(f'Published artifact owner/receipt mismatch: {directory}')
    return receipt


def read_reference(category, case, task14):
    captured = TASK014/'capture'/category
    rows_path = TASK014/'analysis'/category/'per-image.json'
    result_path = rows_path.with_name('result.json')
    receipt_path = captured/'receipt.json'
    if digest(receipt_path)!=task14['evidence_sha256'][str(receipt_path)]:
        raise ValueError('Reference capture receipt changed')
    capture = read(receipt_path)
    metrics_receipt_path = TASK014/'analysis/receipt.json'
    if digest(metrics_receipt_path)!=task14['evidence_sha256'][str(metrics_receipt_path)]:
        raise ValueError('Reference metric receipt changed')
    analysis = read(metrics_receipt_path)
    for p,owner,name in ((captured/'maps.npz',capture,'maps.npz'),
                         (captured/'result.json',capture,'result.json'),
                         (rows_path,analysis,f'{category}/per-image.json'),
                         (result_path,analysis,f'{category}/result.json')):
        if digest(p)!=owner['artifacts'][name]['sha256']:
            raise ValueError(f'Frozen reference evidence changed: {p}')
    info = read(captured/'result.json')
    if info['paths']!=case['splits']['test'] or not info['test_map_exact'] or not info['test_score_exact']:
        raise ValueError('Historical 256 reference cohort changed')
    values = read(result_path)['variants']['baseline']
    baseline_rows = read(rows_path)['variants']['baseline']['frozen']
    with np.load(captured/'maps.npz',allow_pickle=False) as r:
        gt, maps, scores = r['gt'].astype(bool),r['baseline'],r['scores']
    threshold = case['reference']['thresholds']
    all_rows = values['operating_points']['frozen']
    return gt,maps,baseline_rows,{
        'image':image_metrics(info['paths'],scores,threshold['image']),
        'common':{'ranking':values['ranking'],**all_rows},
        'native':{'ranking':values['ranking'],'decision':{**all_rows['all'],
                   'normal_pixel_fpr':all_rows['groups']['normal']['fpr']},'threshold':threshold['pixel'],
                   'count_nonempty_gt':int(gt.any(axis=(1,2)).sum())},
        'bank_rows':CARDINALITY[category],'bank_bytes':Path(case['reference']['checkpoint']).stat().st_size,
    }


def benchmark(category, protocol_hash):
    directory = ROOT/'benchmark'/category
    validate_receipt(directory,{'category':category,'stage':'benchmark','protocol_sha256':protocol_hash})
    source = read(directory/'result.json')
    result = {}
    for size in SIZES:
        blocks = [b for b in source['blocks'] if b['size']==size]
        if not blocks:
            continue
        if len(blocks)!=2 or any(len(b['sample_times'])!=25 for b in blocks):
            raise ValueError('Matched timing sample count changed')
        result[str(size)] = {
            'samples':sum(len(b['sample_times']) for b in blocks),
            **{field:describe([x[field] for b in blocks for x in b['sample_times']])
               for field in ('native_forward_ms','end_to_end_ms')},
            **{field:max(b['cuda_memory'][field] for b in blocks)
               for field in ('peak_reserved_bytes','peak_allocated_bytes')},
        }
    return result


def compare_category(category, case, manifest, healthy, task14, destination, protocol_hash):
    names = case['splits']['test']
    gt,maps,baseline_rows,base = read_reference(category,case,task14)
    selection = choose(baseline_rows)
    selected = list(dict.fromkeys(selection.values()))
    subset = [names.index(name) for name in selected]
    visuals = {256:(maps[subset],base['common']['threshold'])}
    del maps
    geometries = [spatial_geometry(mask) for mask in gt]
    timing = benchmark(category,protocol_hash)
    base['timing'] = timing['256']
    results = {'256':base}
    details = {'256':baseline_rows}
    paired_details = {}
    for size in CANDIDATES:
        label = key(category,size)
        if label not in healthy:
            continue
        for stage in ('fit','calibration','evaluation'):
            validate_receipt(ROOT/stage/label,{'stage':stage,'category':category,'size':size,'protocol_sha256':protocol_hash})
        cal = read(ROOT/'calibration'/label/'result.json')
        evaluation = read(ROOT/'evaluation'/label/'result.json')
        cuts = cal['thresholds']
        if evaluation['thresholds']!=cuts or evaluation['paths']!=names:
            raise ValueError('Sealed calibration/split binding changed')
        fitted = read(ROOT/'fit'/label/'result.json')
        with np.load(ROOT/'evaluation'/label/'predictions.npz',allow_pickle=False) as capture:
            if capture['paths'].tolist()!=names:
                raise ValueError('Candidate prediction order changed')
            scoring = image_metrics(names,capture['image'],cuts['image'])
            common = capture['common']
            spatial,rows = summarize_operating_point(common,gt,names,geometries,cuts['common'])
            rank = rank_metrics(rank_histogram(gt,common))
            spatial['ranking'] = rank
            visuals[size] = (common[subset],cuts['common'])
            del common
            native = capture['native']
        native_gt = []
        for name in names:
            mask = matching_mask(name)
            if mask is not None:
                p = SOURCE/'dataset'/mask
                if digest(p)!=manifest['inputs'][str(p)]:
                    raise ValueError('Native GT source identity changed')
            native_gt.append(load_mask(SOURCE/'dataset',name,size))
        native_gt = np.stack(native_gt).astype(bool)
        if native.shape!=native_gt.shape or native.shape!=(len(names),size,size):
            raise ValueError('Native score/GT dimensions differ')
        secondary = native_metrics(names,native,native_gt,cuts['native'])
        del native,native_gt
        pairs,changes = paired(baseline_rows,rows)
        details[str(size)] = rows
        paired_details[str(size)] = changes
        results[str(size)] = {'image':scoring,'common':spatial,'native':secondary,
                              'timing':timing[str(size)],'bank_rows':fitted['bank_rows'],
                              'bank_bytes':fitted['bank_file_bytes'],'paired_vs_256':pairs,
                              'feature_shapes':fitted['feature_shapes']}
    visuals_receipt = render(destination/'visualizations',category,selected,selection,gt[subset],visuals)
    where = destination/category
    where.mkdir()
    atomic_json(where/'per-image.json',{'common':details,'paired_vs_256':paired_details})
    output = {'category':category,'rows':len(names),'results':results,'visualizations':visuals_receipt}
    atomic_json(where/'result.json',output)
    return output


def summarize(results):
    def mean(records, names):
        return {n:float(np.mean([r[n] for r in records if r[n] is not None]))
                if any(r[n] is not None for r in records) else None for n in names}

    comparisons = {}
    for size in SIZES:
        included = [q['results'][str(size)] for q in results if str(size) in q['results']]
        if not included:
            continue
        common = [q['common'] for q in included]
        native = [q['native'] for q in included]
        anomalous = [q['groups']['anomalous'] for q in common]
        counts = Counter()
        for q,group in zip(common,anomalous,strict=True):
            counts.update({'all':q['all']['fp'],'normal':q['groups']['normal']['fp'],
                           'within_8px':sum(group['fp_distance_bins'][:2]),
                           'over_32px':sum(group['fp_distance_bins'][-2:])})
        comparisons[str(size)] = {
            'categories':[q['category'] for q in results if str(size) in q['results']],
            'image':mean([q['image'] for q in included],('auroc','average_precision','recall','precision','fpr','iou','dice')),
            'common':{**mean([q['ranking'] for q in common],('auroc','average_precision')),
                      **mean([q['all'] for q in common],('recall','precision','fpr','iou','dice','pooled_area_ratio'))},
            'native':{**mean([q['ranking'] for q in native],('auroc','average_precision')),
                      **mean([q['decision'] for q in native],('recall','precision','fpr','iou','dice','normal_pixel_fpr'))},
            'pooled_common_fp':dict(counts),
            'category_mean_e2e_median_ms':float(np.mean([q['timing']['end_to_end_ms']['median'] for q in included])),
            'peak_inference_reserved_bytes':max(q['timing']['peak_reserved_bytes'] for q in included),
        }
    return comparisons


def main():
    start = time.perf_counter()
    with (ROOT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        files = ROOT/'analysis'
        stage = files.with_suffix('.staging')
        if files.exists() or stage.exists():
            raise FileExistsError('Refuse to overwrite existing Task 015 analysis')
        stage.mkdir()
        protocol = ROOT/'protocol.json'
        plan = read(protocol)
        protocol_hash = digest(protocol)
        manifest = read(REFERENCE)
        run = read(ROOT/'evaluation-run.json')
        task14_file = TASK014/'verification.json'
        if digest(task14_file)!=plan['task014_verification_sha256']:
            raise ValueError('Task 014 verification identity changed')
        task14 = read(task14_file)
        results = []
        for category in CATEGORIES:
            results.append(compare_category(category,plan['categories'][category],manifest,
                                            run['jobs'],task14,stage,protocol_hash))
            print('ANALYSIS',category,flush=True)
        atomic_json(stage/'summary.json',{
            'macro':summarize(results),'analysis_wall_seconds':time.perf_counter()-start,
            'scope':'Retrospective exploratory. Equal-category macro over available entries; report cohorts.',
            'source_sha256':{str(p):digest(p) for p in Path('high_resolution_patchcore').glob('*.py')},
        })
        seal(stage,{'protocol_sha256':protocol_hash,'stage':'analysis'})
        publish(stage,files)


if __name__ == '__main__':
    main()
