"""Analyze sealed CUDA captures without loading or evaluating a model."""

import fcntl
import time
from pathlib import Path

import numpy as np

from inspection.registry import read
from multicategory.state import atomic_json, digest, inspect_stage, publish, seal, tree_bytes
from robustness.metrics import describe, rank_histogram, rank_metrics
from spatial_diagnosis.metrics import curve, mask_metrics, native_support, pooled, spatial_geometry, spatial_row, strata
from spatial_diagnosis.protocol import CATEGORIES, DISTANCE_NAMES, ROOT, SIZE_NAMES, STORAGE_LIMIT, VARIANTS
from spatial_diagnosis.visuals import panels, plot_curves

GROUPS = ('normal','anomalous',*SIZE_NAMES)
OPERATING_POINTS = ('frozen','calibrated')


def group(which, row):
    if which == 'anomalous':
        return row['stratum'] != 'normal'
    return row['stratum'] == which


def summarize_operating_point(maps, masks, paths, geometries, threshold):
    rows = []
    for name, amap, gt, geometry in zip(paths,maps,masks,geometries,strict=True):
        pred = amap > threshold
        values = mask_metrics(gt,pred)
        rows.append({'path':name,'stratum':strata(values['ground_truth_pixels']),**values,
                     **spatial_row(gt,pred,amap,geometry,values)})
    return {'threshold':threshold,'all':pooled(rows),
            'groups':{key:pooled([row for row in rows if group(key,row)]) for key in GROUPS}},rows


def check_baseline(category, result, capture):
    base = Path('outputs/task013/comparisons')/category/'patchcore'
    receipt = read(base/'receipt.json')
    expected = read(base/'result.json')
    if digest(base/'result.json') != receipt['artifacts']['result.json']['sha256']:
        raise ValueError('Frozen retained metric identity changed')
    if capture['paths'] != expected['paths'] or capture['frozen_thresholds'] != expected['thresholds']:
        raise ValueError('Frozen retained comparison identity changed')
    reference = expected['metrics']
    pixel = result['operating_points']['frozen']['all']
    names = ('tp','fp','fn','tn','iou','dice')
    if any(pixel[k]!=reference['pixel_micro'][k] for k in names) or result['ranking']!=reference['pixel']:
        raise ValueError(f'Baseline saved ranking or decision metrics changed: {category}')
    if result['operating_points']['frozen']!=result['operating_points']['calibrated']:
        raise ValueError('Baseline operating point differs after normal calibration replay')


def analyze_category(category, capture_directory, stage):
    capture = read(capture_directory/'result.json')
    frozen = capture['frozen_thresholds']['pixel']
    variants = {}
    with np.load(capture_directory/'maps.npz',allow_pickle=False) as saved:
        gt = saved['gt'].astype(bool)
        geometries = [spatial_geometry(mask) for mask in gt]
        paths = capture['paths']
        if any(mask.any()==('/good/' in name) for name,mask in zip(paths,gt,strict=True)):
            raise ValueError('GT support differs from published clean label mapping')
        detail = {}
        for name in VARIANTS:
            if name == 'nearest':
                variants[name] = {**variants['baseline'],'exact_alias_of':'baseline'}
                continue
            scores = saved[name]
            if scores.shape!=gt.shape or scores.dtype!=np.float32 or not np.isfinite(scores).all():
                raise ValueError(f'Invalid captured score map: {category}/{name}')
            calibrated = capture['calibrated_thresholds'][name]
            rank = rank_histogram(gt,scores)
            model_metrics = {'ranking':rank_metrics(rank),'curve':curve(rank,frozen,calibrated),
                             'latency_ms':describe(capture['timing'][name])}
            del rank
            model_metrics['operating_points'] = {}
            detail[name] = {}
            for key,cut in zip(OPERATING_POINTS,(frozen,calibrated),strict=True):
                if key=='calibrated' and cut==frozen:
                    model_metrics['operating_points'][key] = model_metrics['operating_points']['frozen']
                    detail[name][key] = detail[name]['frozen']
                    continue
                op,rows = summarize_operating_point(scores,gt,paths,geometries,cut)
                curve_point = model_metrics['curve']['operating_points'][key]
                for metric in ('precision','recall','iou','fpr'):
                    if curve_point[metric]!=op['all'][metric]:
                        raise ValueError(f'Threshold curve mismatch: {category}/{name}/{key}/{metric}')
                model_metrics['operating_points'][key] = op
                detail[name][key] = rows
            variants[name] = model_metrics
        check_baseline(category,variants['baseline'],capture)
        native = saved['native']
        native_rows = []
        for i,(mask,grid,path) in enumerate(zip(gt,native,paths,strict=True)):
            records = {'path':path,'stratum':detail['baseline']['frozen'][i]['stratum']}
            for key,t in (('frozen',frozen),('calibrated',capture['calibrated_thresholds']['sigma0'])):
                records[key] = native_support(mask,grid,t)
                r = records[key]
                if (r['fp_pixels_in_positive_empty_tiles']+r['fp_pixels_in_positive_mixed_tiles']
                        != detail['sigma0'][key][i]['fp']):
                    raise ValueError(f'Native tile diagnostic failed conservation: {path}')
            native_rows.append(records)
        selection = panels(stage/'visualizations',category,saved,detail['baseline']['frozen'],capture)
    native_diagnostics = {}
    for which in GROUPS:
        rows = [r for r in native_rows if group(which,r)]
        native_diagnostics[which] = {
            k:{f:sum(r[k][f] for r in rows) for f in native_rows[0][k]}
            for k in OPERATING_POINTS
        }
    category_dir = stage/category
    category_dir.mkdir()
    atomic_json(category_dir/'per-image.json',{'variants':detail,'native_support':native_rows,'distance_bins_px':DISTANCE_NAMES})
    plot_curves(category_dir/'threshold-curves.png',category,variants,frozen)
    atomic_json(category_dir/'result.json',{'category':category,'variants':variants,'native_support':native_diagnostics,
                  'baseline_metric_parity':True,'visualizations':selection})
    payload = {'variants':variants,'native_support':native_diagnostics,'visualizations':selection}
    return {'category':category,**payload}


def macro(categories):
    values = {}
    for variant in VARIANTS:
        rows = [r['variants'][variant] for r in categories]
        values[variant] = {k:float(np.mean([r['ranking'][key] for r in rows]))
                           for k,key in [('pixel_auroc','auroc'),('pixel_ap','average_precision')]}
        for key in OPERATING_POINTS:
            scopes = [r['operating_points'][key] for r in rows]
            values[variant][key] = {
                **{k:float(np.mean([r['all'][k] for r in scopes])) for k in ('iou','dice','precision','recall','fpr','pooled_area_ratio')},
                'normal_fpr':float(np.mean([r['groups']['normal']['fpr'] for r in scopes])),
                'normal_false_positive_images':sum(r['groups']['normal']['false_positive_images'] for r in scopes),
            }
    return values


def main():
    started = time.perf_counter()
    final = ROOT/'analysis'
    stage = ROOT/'analysis.staging'
    with (ROOT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if final.exists() or stage.exists():
            raise FileExistsError('Refuse to overwrite existing Task 014 analysis evidence')
        if not read(ROOT/'capture-run.json')['passed']:
            raise ValueError('Task 014 capture did not complete')
        protocol = digest(ROOT/'protocol.json')
        stage.mkdir()
        results = []
        for category in CATEGORIES:
            base = ROOT/'capture'/category
            receipt = inspect_stage(base)
            if receipt is None or receipt['protocol_sha256']!=protocol or receipt['category']!=category:
                raise ValueError('Captured artifacts do not match the settled protocol')
            results.append(analyze_category(category,base,stage))
            print('Analyzed',category,flush=True)
        summary = {'protocol_sha256':protocol,'analysis_wall_seconds':time.perf_counter()-started,
                   'categories':list(CATEGORIES),'macro':macro(results),
                   'core_scope':'484 original clean test images, strictly normal-only variant threshold calibration.',
                   'source_sha256':{str(p):digest(p) for p in Path('spatial_diagnosis').glob('*.py')}}
        atomic_json(stage/'summary.json',summary)
        if tree_bytes(ROOT)>STORAGE_LIMIT:
            raise RuntimeError('Task 014 storage ceiling exceeded')
        seal(stage,{'protocol_sha256':protocol,'kind':'saved-map localization analysis'})
        publish(stage,final)


if __name__ == '__main__':
    main()
