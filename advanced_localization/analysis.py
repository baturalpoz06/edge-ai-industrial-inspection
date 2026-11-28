"""Matched retrospective analysis from sealed candidate grids and prior evidence."""
import time
from collections import Counter
from pathlib import Path
import fcntl

import cv2
import numpy as np
from PIL import Image

from baseline.data import load_mask,matching_mask
from high_resolution_patchcore.compare import image_metrics,paired
from inspection.registry import SOURCE,read
from inspection.service import decode
from multicategory.state import atomic_json,digest,inspect_stage
from robustness.metrics import describe,rank_histogram,rank_metrics
from spatial_diagnosis.metrics import mask_metrics,pooled,ratio,spatial_geometry,spatial_row,strata
from advanced_localization.final_gpu import REF15,apply,sides,stored
from advanced_localization.maps import mask,raster
from advanced_localization.protocol import CATEGORIES,REFERENCE,ROOT,commit,source,stage
from advanced_localization.visuals import render

REF13=Path('outputs/task013')
REF14=Path('outputs/task014')
COUNT_KEYS=('tp','fp','fn','tn')

def per_image(pred,gt,score,names,geometry):
    rows=[]
    for y,p,m,n,g in zip(gt,pred,score,names,geometry,strict=True):
        v=mask_metrics(y,p)
        rows.append({'path':n,'stratum':strata(v['ground_truth_pixels']),**v,**spatial_row(y,p,m,g,v)})
    return rows


def breakdown(rows):
    return {
        'size':{g:pooled([r for r in rows if r['stratum']==g]) for g in ('normal','small','medium','large')},
        'type':{g:pooled([r for r in rows if r['path'].split('/')[2]==g])
                for g in sorted({r['path'].split('/')[2] for r in rows})},
        'defect':pooled([r for r in rows if r['ground_truth_pixels']]),
    }


def add_native(acc,score,pred,truth,cut):
    counts=mask_metrics(truth,pred)
    acc['counts'].update({k:counts[k] for k in COUNT_KEYS})
    if not truth.any():
        acc['normal_fp']+=counts['fp']
        acc['normal_n']+=truth.size
    # Monotone quantization only for supplementary ranking with bounded RAM.
    relative=score/max(abs(cut),1e-12)
    idx=np.clip(np.floor((relative+16)*128),0,4095).astype(np.int32)
    acc['clip']+=int(((relative<-16)|(relative>=16)).sum())
    acc['p']+=np.bincount(idx[truth],minlength=4096)
    acc['n']+=np.bincount(idx[~truth],minlength=4096)


def native_result(acc,side):
    p,n=acc['p'],acc['n']
    keep=(p+n)>0
    rank=rank_metrics({'score':np.arange(4096)[keep].astype(np.float32),'positive':p[keep],'negative':n[keep]})
    tp,fp,fn,tn=(acc['counts'][k] for k in COUNT_KEYS)
    return {'side':side,'ranking_binned':rank,'ranking_scale':'4096 uniform bins in [-16,16] on score / abs(cutoff)',
            'out_of_range_pixels':acc['clip'],'counts':dict(acc['counts']),
            'iou':ratio(tp,tp+fp+fn),'dice':ratio(2*tp,2*tp+fp+fn),'recall':ratio(tp,tp+fn),
            'precision':ratio(tp,tp+fp),'fpr':ratio(fp,fp+tn),'normal_fpr':ratio(acc['normal_fp'],acc['normal_n'])}


def matched_maps(c,names):
    base14=REF14/'capture'/c
    check=read(REF14/'verification.json')
    assert digest(base14/'receipt.json')==check['evidence_sha256'][str(base14/'receipt.json')]
    assert digest(base14/'maps.npz')==read(base14/'receipt.json')['artifacts']['maps.npz']['sha256']
    with np.load(base14/'maps.npz',allow_pickle=False) as h:
        gt=h['gt'].astype(bool)
        common256=h['baseline']
    common512=REF15/'evaluation'/f'{c}-512'
    assert digest(common512/'predictions.npz')==read(common512/'receipt.json')['artifacts']['predictions.npz']['sha256']
    with np.load(common512/'predictions.npz',allow_pickle=False) as h:
        assert h['paths'].tolist()==names
        anchors=h['image']
        maps512=h['common']
    r15=read(REF15/'analysis'/c/'per-image.json')['common']
    return gt,common256,maps512,anchors,r15


def classify_cases(rows,scores,cut):
    results=[]
    for row,s in zip(rows,scores,strict=True):
        truth=row['ground_truth_pixels']>0
        call=bool(s>cut)
        if truth==call:
            continue
        results.append({'path':row['path'],'class':'FN' if truth else 'FP','image_score':float(s),
                        'pixel_recall':row['recall'],'predicted_mask_pixels':row['predicted_pixels']})
    return results


def phase_a(c,paths,gt,previous,base256,base512,rgb_for):
    study=ROOT/'diagnostics'/c
    if not study.exists():
        return {'note':'Targeted raw-score capture restricted to Bottle and Carpet.'}
    info=read(study/'result.json')
    cut=info['reference_cutoff']
    cut256=read(REF15/'analysis'/c/'result.json')['results']['256']['common']['threshold']
    table=[]
    with np.load(study/'grids.npz',allow_pickle=False) as pack:
        for n,grid in zip(pack['paths'].tolist(),pack['grids'],strict=True):
            i=paths.index(n)
            y=gt[i]
            gained=~(base256[i]>cut256)&(base512[i]>cut)&y
            lost=(base256[i]>cut256)&~(base512[i]>cut)&y
            raw=raster(grid,256,0)
            smoothed=raster(grid,256,4)
            gradient=cv2.magnitude(cv2.Sobel(cv2.cvtColor(cv2.resize(rgb_for(n),(256,256)),cv2.COLOR_RGB2GRAY),cv2.CV_32F,1,0),
                                   cv2.Sobel(cv2.cvtColor(cv2.resize(rgb_for(n),(256,256)),cv2.COLOR_RGB2GRAY),cv2.CV_32F,0,1))
            strong=gradient>np.quantile(gradient,.9)
            fp=(base512[i]>cut)&~y
            table.append({'path':n,'ground_truth_pixels':int(y.sum()),'gained_tp':int(gained.sum()),'lost_tp':int(lost.sum()),
                          'lost_already_below_fixed_cut_before_gaussian':int((lost&(raw<=cut)).sum()),
                          'lost_above_fixed_cut_before_gaussian':int((lost&(raw>cut)).sum()),
                          'threshed_fp':int(fp.sum()),'fp_high_image_gradient':int((fp&strong).sum()),
                          'eligible_high_gradient':int((~y&strong).sum()),'eligible_negative':int((~y).sum()),
                          'reconstruction_max_abs_error':float(np.abs(smoothed-base512[i]).max())})
    return {'scope':'Largest observed recall losses only; fixed numeric cutoff a diagnostic, not a separately calibrated unsmoothed map. High intensity gradient is a proxy and does not identify object contours, texture causes, or reflections.',
            'rows':table,'task015_256_vs_512':{s:breakdown(previous[s]) for s in ('256','512')}}


def quality(c,case,m,specs,destination):
    names=case['test']
    gt,a256,a512,anchor_scores,previous=matched_maps(c,names)
    geometry=[spatial_geometry(a) for a in gt]
    imgcut=read(REF15/'calibration'/f'{c}-512'/'result.json')['thresholds']['image']
    old=read(REF15/'analysis'/c/'result.json')['results']
    basecuts=[old[s]['common']['threshold'] for s in ('256','512')]
    all_visuals={'256':(a256,a256>basecuts[0],basecuts[0]),'512':(a512,a512>basecuts[1],basecuts[1])}
    rgb=lambda n:decode(source(m,n))
    outputs={}
    detailed={}
    for s in specs:
        label=s['alias']
        rule=s['rule_settings']
        cut_record=read(ROOT/'cutoffs'/c/label/'result.json')
        cuts=cut_record['thresholds']
        native_side=sides(s)[1]
        from_files=[stored(c,n,'test',names) for n in s['branches']]
        common=np.empty((len(names),256,256),np.float32)
        predicted=np.zeros_like(gt)
        acc={'counts':Counter(),'p':np.zeros(4096,np.int64),'n':np.zeros(4096,np.int64),
             'clip':0,'normal_fp':0,'normal_n':0}
        for i,path in enumerate(names):
            grids=[a[i] for a in from_files]
            image=rgb(path) if rule.get('edge') else None
            common[i]=apply(s,c,grids,256,image)
            predicted[i]=mask(common[i],cuts['256'],rule)
            native=apply(s,c,grids,native_side,image)
            mp=matching_mask(path)
            if mp:
                source(m,mp)
            truth=load_mask(SOURCE/'dataset',path,native_side).astype(bool)
            add_native(acc,native,mask(native,cuts[str(native_side)],rule),truth,cuts[str(native_side)])
        rows=per_image(predicted,gt,common,names,geometry)
        pairs,pairrows=paired(previous['512'],rows)
        outputs[label]={'image':image_metrics(names,anchor_scores,imgcut),'pixel':rank_metrics(rank_histogram(gt,common)),
                        'common':pooled(rows),'strata':breakdown(rows),
                        'native':native_result(acc,native_side),'comparison_vs_512':pairs,
                        'image_error_cases':classify_cases(rows,anchor_scores,imgcut),'thresholds':cuts}
        detailed[label]={'rows':rows,'paired_vs_512':pairrows}
        all_visuals[label]=(common,predicted,cuts['256'])
    where=destination/c
    where.mkdir()
    # Retain lossless finalist common-grid scores and actual masks.
    from multicategory.state import atomic_file
    atomic_file(where/'common.npz',lambda f:np.savez(f,paths=np.asarray(names),
                 **{f'{label}_{kind}':all_visuals[label][i] for label in outputs for i,kind in enumerate(('map','mask'))}))
    evidence=render(destination/'visualizations',c,names,gt,all_visuals,detailed,previous,rgb)
    diagnostics=phase_a(c,names,gt,previous,a256,a512,rgb)
    atomic_json(where/'per-image.json',{'finalists':detailed})
    atomic_json(where/'failure-analysis.json',diagnostics)
    atomic_json(where/'result.json',{'models':outputs,'panels':evidence})
    return outputs,detailed,previous


def performance(c,specs):
    data=read(ROOT/'benchmark'/c/'result.json')
    names=['reference512',*[s['alias'] for s in specs]]
    result={}
    for n in names:
        blocks=[b for b in data['blocks'] if b['alias']==n]
        samples=[i for b in blocks for i in b['samples']]
        assert len(blocks)==2 and len(samples)==32
        result[n]={k:describe([r[k] for r in samples])
                   for k in ('feature_ms','search_ms','native_ms','post_ms','end_to_end_ms')}
        result[n]['images_per_second']=1000*len(samples)/sum(s['end_to_end_ms'] for s in samples)
        result[n]['peak_cuda_allocated']=max(b['cuda_memory']['peak_allocated_bytes'] for b in blocks)
        result[n]['peak_cuda_reserved']=max(b['cuda_memory']['peak_reserved_bytes'] for b in blocks)
        result[n]['host_process_high_water_bytes']=max(b['host_memory']['VmHWM'] for b in blocks)
        file=REF15/'fit'/f'{c}-512'/'memory-bank.pt'
        if n=='reference512':
            others=[]
        else:
            spec=next(s for s in specs if s['alias']==n)
            others=[ROOT/'banks'/'final'/c/branch/'bank.pt' for branch in spec['branches']]
        result[n]['bank_bytes']=sum(p.stat().st_size for p in [file,*others])
        result[n]['shared_weight_file_bytes']=(SOURCE/'weights'/'wide_resnet50_2-95faca4d.pth').stat().st_size
        result[n]['total_storage_bytes']=result[n]['bank_bytes']+result[n]['shared_weight_file_bytes']
    return result


def bootstrap(records,alias):
    rng=np.random.default_rng(1616)
    deltas=[]
    for c in CATEGORIES:
        _,details,ref=records[c]
        a=details[alias]['rows']
        b=ref['512']
        values=np.array([[*[r[k] for k in ('tp','fp','fn')],*[q[k] for k in ('tp','fp','fn')]] for r,q in zip(a,b,strict=True)])
        idxs=[np.flatnonzero([bool(r['ground_truth_pixels'])==positive for r in a]) for positive in (True,False)]
        sampled=np.concatenate([rng.choice(s,(1000,len(s)),replace=True) for s in idxs],axis=1)
        tp,fp,fn,t0,f0,n0=values[sampled].sum(axis=1).T
        deltas.append(np.stack([tp/(tp+fp+fn)-t0/(t0+f0+n0),tp/(tp+fn)-t0/(t0+n0)]))
    mean=np.mean(deltas,axis=0)
    return {'scope':'1000 paired source-image bootstrap resamples, stratified by category and label. Retrospective uncertainty only.',
            'iou_delta_interval95':np.quantile(mean[0],[.025,.975]).tolist(),
            'recall_delta_interval95':np.quantile(mean[1],[.025,.975]).tolist()}


def compact(records,specs,perf):
    result={}
    for spec in specs:
        alias=spec['alias']
        rows=[records[c][0][alias] for c in CATEGORIES]
        mean=lambda values,names:{k:float(np.mean([v[k] for v in values])) for k in names}
        result[alias]={
            'spec':{k:spec[k] for k in ('name','branches','rule','weights')},
            'image':mean([x['image'] for x in rows],('auroc','average_precision','recall','precision','fpr')),
            'pixel_ranking':mean([x['pixel'] for x in rows],('auroc','average_precision')),
            'common':mean([x['common'] for x in rows],('iou','dice','recall','precision','fpr','pooled_area_ratio')),
            'native':mean([x['native'] for x in rows],('iou','dice','recall','precision','fpr')),
            'small_recall':float(np.mean([x['strata']['size']['small']['recall'] for c,x in zip(CATEGORIES,rows) if x['strata']['size']['small']['recall'] is not None])),
            'fp':{'near_at_most_8':sum(sum(x['strata']['defect']['fp_distance_bins'][:2]) for x in rows),
                  'far_over_32':sum(sum(x['strata']['defect']['fp_distance_bins'][-2:]) for x in rows),
                  'normal':sum(x['strata']['size']['normal']['fp'] for x in rows),'all':sum(x['common']['fp'] for x in rows)},
            'paired_bootstrap':bootstrap(records,alias),
            'mean_category_median_e2e_ms':float(np.mean([perf[c][alias]['end_to_end_ms']['median'] for c in CATEGORIES])),
            'max_reserved_vram_bytes':max(perf[c][alias]['peak_cuda_reserved'] for c in CATEGORIES),
        }
    ref15=read(REF15/'analysis'/'summary.json')['macro']
    ref13=read(REF13/'acceptance-metrics.json')['clean_macro']['supersimplenet']
    return {'finalists':result,'task015_references':ref15,
            'supersimplenet_reference':{k:v['value'] for k,v in ref13.items()},'retrospective':True}


def main():
    start=time.perf_counter()
    with (ROOT/'runner.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(ROOT/'final-run.json')['complete']
        frozen=read(ROOT/'finalists.json')
        specs=frozen['finalists']
        m=read(REFERENCE)
        owner={'finalists_sha256':digest(ROOT/'finalists.json'),'kind':'retrospective analysis'}
        final,temp=stage(Path('analysis'),owner)
        if temp is None:
            return
        records={}
        perf={}
        for c in CATEGORIES:
            records[c]=quality(c,m['categories'][c],m,specs,temp)
            perf[c]=performance(c,specs)
            print('FINAL METRICS',c,flush=True)
        atomic_json(temp/'performance.json',perf)
        summary=compact(records,specs,perf)
        summary['analysis_seconds']=time.perf_counter()-start
        atomic_json(temp/'summary.json',summary)
        commit(final,temp,owner)


if __name__=='__main__':
    main()
