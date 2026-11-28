"""Spatial, component and paired diagnostics on the established common grid."""
from collections import Counter
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, label
from robustness.metrics import describe
from spatial_diagnosis.metrics import mask_metrics, pooled, spatial_geometry, spatial_row, strata


def components(gt, mask):
    ids,n = label(gt, structure=np.ones((3,3),np.uint8))
    rows = []
    for i,region in enumerate(find_objects(ids),1):
        component = ids[region] == i
        a = int(component.sum())
        distance = distance_transform_edt(np.pad(component,1))[1:-1,1:-1]
        # Diameter through the deepest occupied pixel, expressed in raster cells.
        width = float(2*distance.max()-1)
        found = mask[region] & component
        core = distance > 1
        rows.append({'area':a,'width_px':width,'tp':int(found.sum()),'coverage':float(found.sum()/a),
                     'boundary_gt':int((component&~core).sum()),'boundary_tp':int((found&~core).sum()),
                     'interior_gt':int(core.sum()),'interior_tp':int((found&core).sum())})
    assert len(rows) == n
    return rows


def component_summary(records):
    def stats(rows):
        n = len(rows)
        return {'components':n,'missed':sum(r['tp']==0 for r in rows),
                'partial':sum(0<r['tp']<r['area'] for r in rows),
                'complete':sum(r['tp']==r['area'] for r in rows),
                'coverage':describe([r['coverage'] for r in rows]),
                **{k:sum(r[k] for r in rows) for k in ('boundary_gt','boundary_tp','interior_gt','interior_tp')}}
    all_parts = [a for row in records for a in row['components']]
    def bins(field, edges):
        n = len(edges)+1
        groups = [[] for _ in range(n)]
        for a in all_parts:
            groups[np.searchsorted(edges,a[field],side='left')].append(a)
        return {'inclusive_upper_edges':list(edges), 'counts':[stats(group) for group in groups]}
    return {'all':stats(all_parts),'area_bins':bins('area',(16,64,256,1024)),
            'width_bins':bins('width_px',(1,2,4,8))}


def transitions(gt, base, candidate, geometry):
    gone = base & ~candidate
    added = ~base & candidate
    shared = base & candidate
    neither = ~base & ~candidate
    result = {}
    for k, region in (('reference_only',gone),('candidate_only',added),('shared_positive',shared),('shared_negative',neither)):
        result[k] = {'gt_positive':int((region&gt).sum()),'gt_negative':int((region&~gt).sum())}
    if geometry is not None:
        _, bins = geometry
        result['lost_fp_bands'] = np.bincount(bins[gone&~gt],minlength=6).tolist()
        result['added_fp_bands'] = np.bincount(bins[added&~gt],minlength=6).tolist()
    return result


def reports(names, gt, scores, predicted, baseline=None):
    rows = []
    for i,(name,y,m,p) in enumerate(zip(names,gt,scores,predicted,strict=True)):
        mstat = mask_metrics(y,p)
        g = spatial_geometry(y)
        row = {'path':name,'stratum':strata(mstat['ground_truth_pixels']),**mstat,
               **spatial_row(y,p,m,g,mstat),'components':components(y,p)}
        row['score_q95'] = float(np.quantile(m,.95))
        row['score_max'] = float(m.max())
        if baseline is not None:
            row['transition'] = transitions(y,baseline[i],p,g)
        rows.append(row)
    s = {'all':pooled(rows),'components':component_summary(rows),
         'normal':pooled([r for r in rows if not r['ground_truth_pixels']]),
         'defect':pooled([r for r in rows if r['ground_truth_pixels']]),
         'size':{k:pooled([r for r in rows if r['stratum']==k]) for k in ('small','medium','large')},
         'type':{k:pooled([r for r in rows if r['path'].split('/')[2]==k])
                 for k in sorted({r['path'].split('/')[2] for r in rows})}}
    s['all']['fp_per_gt'] = s['all']['fp']/(s['all']['tp']+s['all']['fn'])
    return s,rows


def transition_total(rows):
    keys = ('reference_only','candidate_only','shared_positive','shared_negative')
    result = {k:{t:sum(r['transition'][k][t] for r in rows) for t in ('gt_positive','gt_negative')}
              for k in keys}
    for k in ('lost_fp_bands','added_fp_bands'):
        values = [r['transition'][k] for r in rows if k in r['transition']]
        result[k] = np.sum(values,axis=0).tolist() if values else [0]*6
    for k in keys:
        result[k]['normal_fp_area'] = sum(r['transition'][k]['gt_negative'] for r in rows
                                           if not r['ground_truth_pixels'])
    return result


def match_behavior(plan):
    """Quantify retained true and false regions against pure-normal residuals."""
    from reference_localization.audit import geometry
    from reference_localization.fine import OFFSETS
    from reference_localization.protocol import CATEGORIES,ROOT,check,finish,owner,read,stage

    identity = owner('matched-reference-behavior')
    final,temp = stage('matching-diagnostics',identity)
    if temp is None:
        return
    output = {}
    for c in CATEGORIES:
        names = plan['categories'][c]['test']
        gt = geometry(c,names)
        p = ROOT/'test'/c
        check(p,owner('test',c))
        cut = read(ROOT/'calibration'/c/'result.json')['thresholds']
        dev = read(ROOT/'development'/c/'result.json')
        maps = {k:np.load(p/f'{k}.npy',mmap_mode='r') for k in ('B','C','D','winner')}
        fit_d50 = dev['normal_residual_percentiles']['D'][1]
        fit_d95 = dev['normal_residual_percentiles']['D'][3]
        d = maps['D'].repeat(2,axis=1).repeat(2,axis=2)
        code = maps['winner'].repeat(2,axis=1).repeat(2,axis=2)
        limit = np.array([max(abs(y),abs(x))==2 for y,x in OFFSETS])
        edge_offset = limit[code%len(OFFSETS)]
        not_first = code//len(OFFSETS)>0
        b = maps['B']>cut['B']
        cs = maps['C']>cut['C']
        normal = ~gt.any(axis=(1,2))
        cases = {'all_gt':gt,'C_missed_gt':gt&~cs,'B_only_gt':gt&b&~cs,'C_only_gt':gt&~b&cs,
                 'shared_gt':gt&b&cs,'C_fp':~gt&cs,'C_only_fp':~gt&~b&cs}
        stats = {}
        for k,use in cases.items():
            stats[k] = match_stats(d[use],edge_offset[use],not_first[use],fit_d50,fit_d95)
        stats['all_normal_images'] = match_stats(d[normal].ravel(),edge_offset[normal].ravel(),
                                                not_first[normal].ravel(),fit_d50,fit_d95)
        stats['fit_D_q50_q95'] = [fit_d50,fit_d95]
        output[c] = stats
    finish(final,temp,identity,{'categories':output,'scope':'Retrospective common-grid cells. Low D indicates a normal-like cosine match, without physical or causal validation. Aligned position, provenance and selected offset are traceable in the sealed test metadata.'})


def match_stats(values, offset, not_first, q50, q95):
    return {'pixels':len(values),'D_quantiles':np.quantile(values,[.05,.50,.95]).tolist() if len(values) else None,
            'at_or_below_normal_q50':float((values<=q50).mean()) if len(values) else None,
            'at_or_below_normal_q95':float((values<=q95).mean()) if len(values) else None,
            'winner_at_radius_limit':float(offset.mean()) if len(values) else None,
            'winner_not_first_global_reference':float(not_first.mean()) if len(values) else None}


if __name__=='__main__':
    from reference_localization.protocol import ROOT,freeze,lock,read
    with lock():
        assert read(ROOT/'gpu-complete.json')['complete']
        match_behavior(freeze())
