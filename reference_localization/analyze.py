"""Paired locked evaluation of the three Task 018 arms."""
from pathlib import Path
import time

import numpy as np
from multicategory.state import atomic_file,atomic_json
from robustness.metrics import describe,rank_histogram,rank_metrics
from high_resolution_patchcore.compare import image_metrics,paired
from reference_localization.audit import checked_analysis, compare_saved, geometry, historical, load_old
from reference_localization.diagnostics import reports, transition_total, transitions
from reference_localization.frontiers import category_bounds, curve, point, shared
from reference_localization.protocol import CATEGORIES,ROOT,check,finish,freeze,lock,owner,read,space,stage
from reference_localization.visuals import render
from spatial_diagnosis.metrics import spatial_geometry


def bootstrap(pair):
    rng = np.random.default_rng(1818)
    category_values = []
    for c in CATEGORIES:
        before,after = pair[c]
        values = np.array([[*(a[k] for k in ('tp','fp','fn')),*(b[k] for k in ('tp','fp','fn'))]
                           for a,b in zip(before,after,strict=True)])
        abnormal = np.array([r['ground_truth_pixels']>0 for r in before])
        draws = np.concatenate([rng.choice(indices,(1000,len(indices)),replace=True)
                                for m in (abnormal,~abnormal) for indices in [np.flatnonzero(m)]],axis=1)
        p,f,n,u,v,w = values[draws].sum(axis=1).T
        category_values.append(np.stack((u/(u+v+w)-p/(p+f+n),u/(u+w)-p/(p+n))))
    values = np.mean(category_values,axis=0)
    return {'scope':'1,000 paired source-image resamples stratified by category and label; physical groups unavailable.',
            'iou_delta_interval95':np.quantile(values[0],[.025,.975]).tolist(),
            'recall_delta_interval95':np.quantile(values[1],[.025,.975]).tolist()}


def summaries(path):
    info = read(path/'result.json')
    summaries = {}
    for a in 'ABC':
        blocks = [b for b in info['blocks'] if b['alias']==a]
        values = [t for b in blocks for t in b['measurements']]
        keys = sorted(set().union(*(r for r in values))-{'path'})
        assert len(values)==50
        summaries[a] = {**{k:describe([r.get(k,0.) for r in values]) for k in keys},
            'images_per_second':1000*len(values)/sum(r['end_to_end_ms'] for r in values),
            'maximum_allocated':max(b['cuda_memory']['peak_allocated_bytes'] for b in blocks),
            'maximum_reserved':max(b['cuda_memory']['peak_reserved_bytes'] for b in blocks),
            'host_rss_peak_sampled':max(b['rss']['VmRSS'] for b in blocks),
            'host_process_high_water':max(b['rss']['VmHWM'] for b in blocks),
            'initialization_seconds':[b['initialization_seconds'] for b in blocks]}
    return summaries


def evaluate(c, plan, dest):
    case=plan['categories'][c]
    names=case['test']
    gt=geometry(c,names)
    p,at,aref,arank,_ = load_old(c,'pc512',names)
    dev = read(ROOT/'development'/c/'result.json')
    where=ROOT/'test'/c
    check(where,owner('test',c))
    got=read(where/'result.json')
    assert got['paths']==names
    test_maps={k:np.load(where/f'{k}.npy',mmap_mode='r') for k in ('B','C','L','D','winner','raw_A')}
    maps={'A':p,**test_maps}
    cuts={'A':at,**read(ROOT/'calibration'/c/'result.json')['thresholds']}
    masks={k:maps[k]>cuts[k] for k in 'ABC'}
    rows={}
    metrics={}
    out=dest/c
    out.mkdir()
    for k in 'ABC':
        metrics[k],rows[k] = reports(names,gt,maps[k],masks[k],masks['A'] if k!='A' else None)
        hist = rank_histogram(gt,maps[k])
        result = rank_metrics(hist)
        metrics[k]['rank']=result
        metrics[k]['threshold']=cuts[k]
        support=curve(hist,cuts[k],dev['diagnostic_deltas'][k])
        op = point({c:support},[support['index']])['categories'][c]
        compare_saved(op,metrics[k]['all'],result,result)
        del support
        space(sum(v.nbytes for v in hist.values())+1024)
        atomic_file(out/f'{k}-rank-histogram.npz',lambda fp:np.savez(fp,**hist))
        if k=='A':
            compare_saved(op,aref,result,arank)
        else:
            metrics[k]['pixel_transitions_vs_A']=transition_total(rows[k])
    cb=[]
    ca=rows['C']
    for i,(y,a,b) in enumerate(zip(gt,masks['B'],masks['C'],strict=True)):
        cb.append({'path':names[i],'ground_truth_pixels':ca[i]['ground_truth_pixels'],
                   'transition':transitions(y,a,b,spatial_geometry(y))})
    trans=transition_total(cb)
    pairs={}
    details={}
    for f,k in ('AB','AC','BC'):
        pairs[f+k],details[f+k]=paired(rows[f],rows[k])
    raw=test_maps['raw_A']
    pre=np.repeat(np.repeat(raw,4,axis=1),4,axis=2)>at
    lost=gt & ~masks['A']
    from_a={'native_stride':8,'raw_side':64,'scope':'All matched TASK 018 live A maps. Strict original numeric cutoff before and after Gaussian; pre-Gaussian mask has no independent calibration.',
           'fn':int(lost.sum()),'pre_gaussian_below_or_equal':int((~pre&lost).sum()),
           'pre_gaussian_above':int((pre&lost).sum()),
           'pre_gaussian_false_positives':int((pre&~gt).sum())}
    anchor=checked_analysis(15,c)['results']['512']['image']
    im=image_metrics(names,np.asarray(got['image_scores'],dtype=np.float64),anchor['threshold'])
    if im!=anchor or got['image_decisions']!=[z>anchor['threshold'] for z in got['image_scores']]:
        raise ValueError('Frozen image pathway aggregate/decision mismatch')
    scenes=render(dest/'visualizations',c,plan,gt,maps,cuts,rows,got['rows'],dev)
    perf=summaries(ROOT/'benchmark'/c)
    persisted=(ROOT/'reference'/c/'features.npy').stat().st_size+(ROOT/'reference'/c/'descriptors.npy').stat().st_size
    payload={'models':metrics,'image':im,'paired':pairs,'C_vs_B_transitions':trans,'all_A_weak_score_trace':from_a,
             'panels':scenes,'performance':perf,'reference_storage_bytes':persisted}
    atomic_json(out/'result.json',payload)
    atomic_json(out/'per-image.json',{'arms':rows,'paired':details,'C_vs_B_transitions':cb})
    print('ANALYSIS SEALED',c,flush=True)
    return payload,rows


def main():
    with lock():
        st=time.perf_counter()
        plan=freeze()
        assert read(ROOT/'gpu-complete.json')['complete']
        identity=owner('final-analysis')
        final,tmp=stage(Path('analysis'),identity)
        if tmp is None:
            return
        collection={c:evaluate(c,plan,tmp) for c in CATEGORIES}
        floors=read(ROOT/'audit/summary/result.json')['reference_floors']
        macro={}
        for k in 'ABC':
            items={c:v[0]['models'][k] for c,v in collection.items()}
            support={}
            for c,v in items.items():
                delta=read(ROOT/'development'/c/'result.json')['diagnostic_deltas'][k]
                with np.load(tmp/c/f'{k}-rank-histogram.npz',allow_pickle=False) as archive:
                    support[c]=curve(archive,v['threshold'],delta)
            avg=lambda field,keys:{q:sum(v[field][q] for v in items.values())/4 for q in keys}
            cm=avg('all',('iou','recall','precision','dice','fpr','fp_per_gt'))
            guard={c:items[c]['all']['recall']>=floors[c] for c in CATEGORIES}
            macro[k]={'common':cm,'pixel':avg('rank',('auroc','average_precision')),
                      'guard_pass_by_category':guard,'meets_joint_criteria':cm['iou']>=.6 and cm['recall']>=.9 and all(guard.values()),
                      'shared':shared(support,floors),'category_specific':category_bounds(support,floors),
                      'median_e2e_ms':{c:v[0]['performance'][k]['end_to_end_ms']['median'] for c,v in collection.items()},
                      'p95_e2e_ms':{c:v[0]['performance'][k]['end_to_end_ms']['p95'] for c,v in collection.items()},
                      'peak_reserved_bytes':max(v[0]['performance'][k]['maximum_reserved'] for v in collection.values()),
                      'components_missed':sum(v[0]['models'][k]['components']['all']['missed'] for v in collection.values())}
            del support
        diff={a+b:bootstrap({c:(v[1][a],v[1][b]) for c,v in collection.items()}) for a,b in ('AB','AC','BC')}
        val=lambda k:macro[k]['shared']['macro_recall_and_safeguards']['0.9']['iou']
        finish(final,tmp,identity,{'retrospective':True,'arms':macro,'image_parity':484,
              'bootstrap':diff,'C_minus_B_shared_guarded_frontier_iou':val('C')-val('B'),
              'panels':sum(len(v[0]['panels']) for v in collection.values()),'seconds':time.perf_counter()-st})
        print('FINAL ANALYSIS COMPLETE',flush=True)


if __name__=='__main__':
    main()
