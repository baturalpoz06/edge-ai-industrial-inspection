"""Native-coordinate spatial metrics and descriptive threshold curves."""

import numpy as np
from scipy.ndimage import distance_transform_edt

from robustness.metrics import confusion, describe, pooled_confusion
from spatial_diagnosis.protocol import DISTANCE_EDGES, SIZE_EDGES, SIZE_NAMES


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def mask_metrics(gt, predicted):
    values = confusion(gt, predicted)
    tp, fp, fn, tn = (values[k] for k in ('tp','fp','fn','tn'))
    return {
        **values, 'ground_truth_pixels':tp+fn, 'predicted_pixels':tp+fp,
        'area_ratio':ratio(tp+fp,tp+fn), 'precision':ratio(tp,tp+fp),
        'recall':ratio(tp,tp+fn), 'fpr':ratio(fp,fp+tn),
    }


def strata(area):
    return SIZE_NAMES[np.searchsorted(SIZE_EDGES,area,side='left')] if area else 'normal'


def spatial_geometry(gt):
    if not gt.any():
        return None
    distance = distance_transform_edt(~gt)
    # For outside pixels, the nearest occupied pixel lies on a defect boundary.
    regions = (gt, (~gt)&(distance<=8), distance>32)
    bins = np.searchsorted(DISTANCE_EDGES[1:],distance,side='left').astype(np.uint8)
    return regions,bins


def spatial_row(gt, predicted, amap, geometry, values):
    if geometry is None:
        return {'fp_distance_bins':None,'eligible_distance_bins':None,'score_regions':None,
                'normal_score_mean':float(amap.mean(dtype=np.float64))}
    regions,bins = geometry
    result = {'fp_distance_bins':np.bincount(bins[predicted&~gt],minlength=6).tolist()}
    assert sum(result['fp_distance_bins'])==values['fp']
    result['eligible_distance_bins'] = np.bincount(bins[~gt],minlength=6).tolist()
    result['score_regions'] = {
        name:{'count':int(region.sum()),'mean':float(amap[region].mean(dtype=np.float64)) if region.any() else None}
        for name,region in zip(('inside','outside_at_most_8px','outside_over_32px'),regions)
    }
    return result


def pooled(rows):
    c = pooled_confusion([{'pixel':r} for r in rows],'pixel')
    tp,fp,fn,tn=(c[k] for k in ('tp','fp','fn','tn'))
    eligible = [r for r in rows if r['fp_distance_bins'] is not None]
    bins = np.sum([r['fp_distance_bins'] for r in eligible],axis=0).tolist() if eligible else None
    support = np.sum([r['eligible_distance_bins'] for r in eligible],axis=0).tolist() if eligible else None
    regions = {}
    if eligible and eligible[0].get('score_regions') is not None:
        for key in eligible[0]['score_regions']:
            records = [r['score_regions'][key] for r in eligible]
            count = sum(r['count'] for r in records)
            regions[key] = {'count':count,'mean':ratio(sum(r['count']*r['mean'] for r in records if r['count']),count)}
    return {
        **c,'images':len(rows), 'false_positive_images':sum(r['fp']>0 for r in rows),
        'precision':ratio(tp,tp+fp), 'recall':ratio(tp,tp+fn), 'fpr':ratio(fp,fp+tn),
        'pooled_area_ratio':ratio(tp+fp,tp+fn),
        'predicted_pixels':describe([r['predicted_pixels'] for r in rows]),
        'image_area_ratio':describe([r['area_ratio'] for r in rows if r['area_ratio'] is not None]),
        'image_iou':describe([r['iou'] for r in rows if r['ground_truth_pixels'] and r['iou'] is not None]),
        'fp_distance_bins':bins,'eligible_distance_bins':support,
        'distance_bin_fpr':[ratio(p,n) for p,n in zip(bins,support)] if eligible else None,
        'score_regions':regions,
    }


def curve(hist, frozen, calibrated):
    """Sample the exact tied-score PR curve and fixed cutoff-relative IoU sweep."""
    s = hist['score']
    p = np.r_[np.cumsum(hist['positive'][::-1],dtype=np.int64)[::-1],0]
    n = np.r_[np.cumsum(hist['negative'][::-1],dtype=np.int64)[::-1],0]

    def evaluate(thresholds):
        indices = np.searchsorted(s,thresholds,side='right')
        return [
            {'threshold':float(t),'precision':ratio(int(p[i]),int(p[i]+n[i])),
             'recall':ratio(int(p[i]),int(p[0])),
             'iou':ratio(int(p[i]),int(p[0]+n[i])),'fpr':ratio(int(n[i]),int(n[0]))}
            for t,i in zip(thresholds,indices)
        ]

    linear = np.linspace(0,len(s)-1,min(401,len(s)),dtype=int)
    tail = np.geomspace(1,len(s),num=min(201,len(s)),dtype=int)-1
    unique_indices = np.unique(np.r_[linear,tail,len(s)-1-tail])
    sampled = np.unique(np.r_[np.nextafter(s[0],np.float32(-np.inf)),s[unique_indices],frozen,calibrated])
    return {
        'scope':'Retrospective descriptive only. Test labels enter these metrics. No operating point is selected.',
        'pr':evaluate(sampled), 'iou_sweep':evaluate(np.linspace(0,2.5,251)*frozen),
        'operating_points':dict(zip(('frozen','calibrated'),evaluate([frozen,calibrated]))),
    }


def native_support(gt, grid, threshold):
    """Measure occupancy in positive 8×8 tiles, including tiles missing all GT."""
    occupied = gt.reshape(32,8,32,8).sum(axis=(1,3))
    active = grid > threshold
    return {
        'positive_tiles':int(active.sum()),
        'positive_empty_tiles':int((active&(occupied==0)).sum()),
        'positive_mixed_tiles':int((active&(occupied>0)&(occupied<64)).sum()),
        'positive_full_tiles':int((active&(occupied==64)).sum()),
        'fp_pixels_in_positive_empty_tiles':int((active&(occupied==0)).sum())*64,
        'fp_pixels_in_positive_mixed_tiles':int(np.sum((64-occupied)[active&(occupied>0)])),
    }
