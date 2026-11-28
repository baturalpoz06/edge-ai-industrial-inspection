"""Saved-map primary metrics and retrospective diagnostics for two tracks."""
import fcntl
import time
from collections import Counter
from pathlib import Path
import numpy as np

from baseline.data import load_mask,matching_mask
from high_resolution_patchcore.compare import image_metrics,paired
from inspection.registry import SOURCE,read
from inspection.service import decode
from multicategory.state import atomic_json,digest,inspect_stage
from robustness.metrics import describe,rank_histogram,rank_metrics
from spatial_diagnosis.metrics import pooled
from advanced_localization.analysis import add_native,bootstrap,breakdown,matched_maps,native_result,per_image,classify_cases
from spatial_diagnosis.metrics import spatial_geometry
from learned_localization.protocol import CATEGORIES,ROOT,publish_stage,source,stage
from learned_localization.visuals import render

REF15=Path('outputs/task015')


def compare_one(c,plan,specs,dest):
    names=plan['tracks']['A'][c]['test']
    gt,_,base_map,scores,previous=matched_maps(c,names)
    baseline=previous['512']
    weak_indices = [i for i, row in enumerate(baseline)
                    if row['recall'] is not None and row['recall'] < .5]
    thresholds=read(REF15/'calibration'/f'{c}-512'/'result.json')['thresholds']
    geometry=[spatial_geometry(mask) for mask in gt]
    image=image_metrics(names,scores,thresholds['image'])
    outputs={}
    trace={}
    native_truth={}
    panels={'512':(base_map,thresholds['common'])}
    for spec in specs:
        alias=spec['alias']
        p=ROOT/'predictions'/'test'/c/alias
        cal=ROOT/'predictions'/'calibration'/c/alias
        assert inspect_stage(p) is not None and inspect_stage(cal) is not None
        expected=read(p/'result.json')
        cutoff=read(cal/'result.json')['thresholds']
        assert expected['paths']==names
        common=np.load(p/'common.npy',mmap_mode='r')
        pred=common>cutoff['common']
        prior_mask=base_map>thresholds['common']
        rows=per_image(pred,gt,common,names,geometry)
        pairs,pairrows=paired(baseline,rows)
        recovered=(pred&~prior_mask&gt).sum(axis=(1,2))
        lost=(~pred&prior_mask&gt).sum(axis=(1,2))
        for i,(r,g,l) in enumerate(zip(rows,recovered,lost,strict=True)):
            r['recovered_defect_pixels_vs_512']=int(g)
            r['lost_defect_pixels_vs_512']=int(l)
            assert g-l==r['tp']-baseline[i]['tp']
        native=np.load(p/'native.npy',mmap_mode='r')
        side=expected['native_side']
        if side not in native_truth:
            masks=[]
            for n in names:
                mask=matching_mask(n)
                if mask:
                    source(mask,plan)
                masks.append(load_mask(SOURCE/'dataset',n,side).astype(bool))
            native_truth[side]=np.stack(masks)
        acc={'counts':Counter(),'p':np.zeros(4096,np.int64),'n':np.zeros(4096,np.int64),
             'clip':0,'normal_fp':0,'normal_n':0}
        for m,y in zip(native,native_truth[side],strict=True):
            add_native(acc,m,m>cutoff['native'],y,cutoff['native'])
        benchmark=read(ROOT/'benchmark'/c/'result.json')['blocks']
        blocks=[x for x in benchmark if x['alias']==alias]
        samples=[i for b in blocks for i in b['measurements']]
        assert len(samples)==24
        scopes={k:describe([r[k] for r in samples]) for k in samples[0] if k!='path'}
        scopes['images_per_second']=1000*len(samples)/sum(r['end_to_end_ms'] for r in samples)
        scopes['allocated_bytes']=max(b['cuda_memory']['peak_allocated_bytes'] for b in blocks)
        scopes['reserved_bytes']=max(b['cuda_memory']['peak_reserved_bytes'] for b in blocks)
        scopes['host_high_water_bytes']=max(b['process_rss']['VmHWM'] for b in blocks)
        from learned_localization.final import dino_mode
        mode=dino_mode(spec)
        files=[REF15/'fit'/f'{c}-512'/'memory-bank.pt',SOURCE/'weights'/'wide_resnet50_2-95faca4d.pth']
        if spec['mode']!='dino_score':
            from learned_localization.model import INPUTS
            files.append(ROOT/'trained'/spec['track']/spec['published_arm']/'published'/'decoder.pt')
            if 'pc' in INPUTS[spec['mode']]:
                files.append(ROOT/'banks'/'target'/c/'bank.pt')
        if mode:
            files.extend([ROOT/'weights/model.safetensors',ROOT/'dino-bank'/'target'/c/mode/'bank.pt'])
        scopes['storage_bytes']={str(f):f.stat().st_size for f in files}
        scopes['total_model_storage_bytes']=sum(scopes['storage_bytes'].values())
        outputs[alias]={'track':spec['track'],'mode':spec['mode'],'common':pooled(rows),
                        'pixel':rank_metrics(rank_histogram(gt,common)),'image':image,
                        'native':native_result(acc,side),'strata':breakdown(rows),'paired_vs_512':pairs,
                        'weak_reference_cases':pooled([rows[i] for i in weak_indices]),
                        'recovered_tp':int(recovered.sum()),'lost_tp':int(lost.sum()),
                        'image_errors':classify_cases(rows,scores,thresholds['image']),'performance':scopes,
                        'thresholds':cutoff}
        trace[alias]={'rows':rows,'paired':pairrows,'paired_vs_512':pairrows}
        panels[alias]=(common,cutoff['common'])
    base_blocks=[b for b in read(ROOT/'benchmark'/c/'result.json')['blocks'] if b['alias']=='patchcore512']
    base_samples = [r for b in base_blocks for r in b['measurements']]
    baseline_timing = {k: describe([r[k] for r in base_samples]) for k in base_samples[0] if k != 'path'}
    baseline_timing['images_per_second'] = 1000 * len(base_samples) / sum(r['end_to_end_ms'] for r in base_samples)
    baseline_timing['allocated_bytes'] = max(b['cuda_memory']['peak_allocated_bytes'] for b in base_blocks)
    baseline_timing['reserved_bytes'] = max(b['cuda_memory']['peak_reserved_bytes'] for b in base_blocks)
    baseline_timing['host_high_water_bytes'] = max(b['process_rss']['VmHWM'] for b in base_blocks)
    baseline_timing['total_model_storage_bytes'] = sum(f.stat().st_size for f in (
        REF15/'fit'/f'{c}-512'/'memory-bank.pt', SOURCE/'weights'/'wide_resnet50_2-95faca4d.pth'))
    images=render(dest/'visualizations',c,names,gt,panels,baseline,trace['transfer'],lambda n:decode(source(n,plan)))
    out=dest/c
    out.mkdir()
    atomic_json(out/'result.json',{'finalists':outputs,'panels':images,
                'matched_512_performance':baseline_timing,
                'weak_reference_cases':pooled([baseline[i] for i in weak_indices])})
    atomic_json(out/'per-image.json',trace)
    return outputs,trace,previous


def aggregate(records,specs):
    ref=read(REF15/'analysis/summary.json')['macro']
    all={}
    for s in specs:
        alias=s['alias']
        items=[records[c][0][alias] for c in CATEGORIES]
        avg=lambda field,keys:{k:float(np.mean([v[field][k] for v in items])) for k in keys}
        delta={c:records[c][0][alias]['common']['recall']-read(REF15/'analysis'/c/'result.json')['results']['512']['common']['all']['recall'] for c in CATEGORIES}
        all[alias]={'track':s['track'],'mode':s['mode'],'image':avg('image',('auroc','average_precision','recall','precision','fpr')),
              'pixel':avg('pixel',('auroc','average_precision')),
              'common':avg('common',('iou','recall','precision','fpr','dice','pooled_area_ratio')),
              'native':avg('native',('iou','recall','precision','fpr','dice')),
              'native_ranking_binned':{k:float(np.mean([r['native']['ranking_binned'][k] for r in items]))
                                       for k in ('auroc','average_precision')},
              'guardrail':{'minimum_delta':-.02,'recall_delta_vs_512':delta,'passed':min(delta.values())>=-.02},
              'macro_small_recall':float(np.mean([r['strata']['size']['small']['recall'] for r in items if r['strata']['size']['small']['recall'] is not None])),
              'fp_within_8_px':sum(sum(r['strata']['defect']['fp_distance_bins'][:2]) for r in items),
              'fp_beyond_32_px':sum(sum(r['strata']['defect']['fp_distance_bins'][-2:]) for r in items),
              'fp_normal':sum(r['strata']['size']['normal']['fp'] for r in items),
              'recovered_tp':sum(r['recovered_tp'] for r in items),'lost_tp':sum(r['lost_tp'] for r in items),
              'mean_category_median_e2e_ms':float(np.mean([r['performance']['end_to_end_ms']['median'] for r in items])),
              'max_peak_reserved_bytes':max(r['performance']['reserved_bytes'] for r in items),
              'paired_bootstrap':bootstrap(records,alias)}
    prior13=read(Path('outputs/task013/acceptance-metrics.json'))['clean_macro']['supersimplenet']
    prior16=read(Path('outputs/task016/summary.json'))['finalists']
    return {'finalists':all,'patchcore_references':ref,'task016_references':prior16,
            'supersimplenet_reference':{k:v['value'] for k,v in prior13.items()},
            'retrospective':True,'scoring':'Frozen Task 015 512 image scores, ungated candidate pixel maps.',
            'target':{'iou':.60,'recall':.90},
            'target_achieved':{n:v['common']['iou']>=.60 and v['common']['recall']>=.90 for n,v in all.items()}}


def main():
    start=time.perf_counter()
    with (ROOT/'runner.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=digest(ROOT/'finalists.json')
        assert read(ROOT/'final-run.json')['complete'] and read(ROOT/'final-run.json')['finalists_sha256']==frozen
        owner={'phase':'retrospective analysis','finalists_sha256':frozen}
        final,temp=stage(Path('analysis'),owner)
        if temp is None: return
        plan=read(ROOT/'protocol.json')
        specs=read(ROOT/'finalists.json')['finalists']
        records={}
        for c in CATEGORIES:
            records[c]=compare_one(c,plan,specs,temp)
            print('ANALYSIS SEALED',c,flush=True)
        totals=aggregate(records,specs)
        totals['analysis_seconds']=time.perf_counter()-start
        atomic_json(temp/'summary.json',totals)
        publish_stage(final,temp,owner)


if __name__=='__main__':
    main()
