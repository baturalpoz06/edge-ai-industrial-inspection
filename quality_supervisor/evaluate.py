"""Locked retrospective A/B reliability and fixed geometry comparisons."""
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

from multicategory.state import atomic_json,digest
from robustness.metrics import describe,macro
from quality_supervisor.corruption import clean_map,geometry,validity
from quality_supervisor.metrics import geometric_support,image_metrics,pixel_metrics,risk_curve,selective,wilson
from quality_supervisor.protocol import CATEGORIES,REF,ROOT,check,finish,freeze,lock,owner,read,sealed_file,stage

TASK14=Path('outputs/task014')
PIXEL_KEYS=('iou','dice','recall','precision','fpr','auroc','average_precision','normal_pixel_fpr')
IMAGE_KEYS=('auroc','average_precision','recall','precision','fpr')
POLICY_KEYS=('coverage','rejection_rate','accepted_image_error','accepted_normal_fpr','accepted_defect_recall',
             'full_cohort_defect_detection','normal_rejection_rate','defect_rejection_rate')


def frozen_baseline(c,names):
    capture=TASK14/'capture'/c
    gt=sealed_file(capture,'maps.npz')[0]
    if read(sealed_file(capture,'result.json')[0])['paths']!=names:
        raise ValueError('Common 256 GT alignment differs')
    with np.load(gt,allow_pickle=False) as g:
        truth=g['gt'].astype(bool)
    maps=sealed_file(REF/'evaluation'/f'{c}-512','predictions.npz')[0]
    with np.load(maps,allow_pickle=False) as f:
        if f['paths'].tolist()!=names:
            raise ValueError('Clean score alignment differs')
        clean=f['common']
        scores=f['image']
    a=read(REF/'analysis'/c/'result.json')['results']['512']
    cut=read(sealed_file(REF/'calibration'/f'{c}-512','result.json')[0])['thresholds']
    assert truth.shape==clean.shape==(len(names),256,256) and cut['common']==a['common']['threshold']
    return truth,clean,scores,cut,a


def compact_delta(first,second,keys):
    return {k:None if first.get(k) is None or second.get(k) is None else second[k]-first[k] for k in keys}


def decide_record(policy,score,call,cuts):
    accepted=policy['quality_status']=='ACCEPTED'
    if accepted:
        assert policy['raw_anomaly_score']==score
        assert policy['raw_image_decision']==policy['operational_decision']==call
        assert not policy['reason_codes'] and policy['segmentation_available']
    else:
        assert policy['quality_status']=='REJECTED' and policy['operational_decision']=='UNRELIABLE'
        assert policy['raw_anomaly_score'] is None and policy['raw_image_decision'] is None
        assert not policy['segmentation_available'] and policy['reason_codes']
    assert accepted==(policy['quality_score']<=policy['quality_threshold'])
    assert call==('ANOMALY' if score>cuts['image'] else 'NORMAL')
    return accepted


def analyze_case(c,id,plan,baseline,normal_geom=None):
    ident=owner('robustness-and-selective-analysis',c,id)
    final,tmp=stage(f'analysis/{c}/{id}',ident)
    if tmp is None:
        return read(final/'result.json')
    t=time.perf_counter()
    src=ROOT/f'captures/{c}/{id}'
    check(src,owner('clean-policy-with-exact-reference-parity' if id=='clean' else 'corrupted-diagnostics-and-policy',c,id))
    pull=read(src/'result.json')
    names=plan['categories'][c]['test']
    assert pull['paths']==names and [r['path'] for r in pull['records']]==names
    spec=plan['conditions'].get(id)
    orig,base,img,cuts,frozen=baseline
    maps=base if id=='clean' else np.load(src/'maps.npy',mmap_mode='r',allow_pickle=False)
    y=np.array(['/good/' not in p for p in names],bool)
    roi=validity(spec)
    truth=[]
    metadata=[]
    for mask,label in zip(orig,y,strict=True):
        g,r=geometry(mask,spec,roi,label)
        truth.append(g)
        metadata.append(r)
    truth=np.asarray(truth,bool)
    geo=normal_geom if normal_geom is not None and roi.all() else geometric_support(truth)
    ids=np.flatnonzero([r['eligible'] for r in metadata])
    rows=pull['records']
    scores=np.asarray([r['diagnostic_score'] for r in rows])
    pred=scores>cuts['image']
    accepted=[]
    for r,m in zip(rows,maps,strict=True):
        p=r['policy']
        keep=decide_record(p,r['diagnostic_score'],r['diagnostic_image_decision'],cuts)
        if keep:
            assert hashlib.sha256(np.packbits(m>cuts['common']).tobytes()).hexdigest()==r['operational_mask_sha256']
        else:
            assert r['operational_mask_sha256'] is None
        accepted.append(keep)
    accepted=np.asarray(accepted,bool)
    both=ids[accepted[ids]]
    raw,raw_rows=pixel_metrics(truth,maps,cuts['common'],roi,ids,geo)
    if np.array_equal(ids,both):
        selected=raw
    else:
        selected,_=pixel_metrics(truth,maps,cuts['common'],roi,both,geo)
    if roi.all() and id!='clean':
        aligned=read(ROOT/f'analysis/{c}/clean/result.json')['pixel_all_eligible']
    elif id=='clean':
        aligned=raw
    else:
        base_warp=np.stack([clean_map(m,spec) for m in base])
        aligned,_=pixel_metrics(truth,base_warp,cuts['common'],roi,ids,geo)
    im=image_metrics(y,scores,cuts['image'])
    ei=image_metrics(y[ids],scores[ids],cuts['image'])
    clean_eligible=image_metrics(y[ids],img[ids],cuts['image'])
    hist_score=frozen['common']['ranking']
    if id=='clean':
        for k in ('tp','fp','fn','tn','iou','recall','precision','fpr','dice'):
            assert raw[k]==frozen['common']['all'][k]
        for k in ('auroc','average_precision'):
            assert abs(raw[k]-hist_score[k])<1e-12
        for k in (*IMAGE_KEYS,'tp','fp','fn','tn'):
            assert im[k]==frozen['image'][k]
    a=selective(y,pred,np.ones(len(y),bool))
    b=selective(y,pred,accepted)
    if id=='clean':
        b['normal_rejection_wilson95']=wilson(b['source_normals'],b['rejected_normals'])
        b['defect_rejection_wilson95']=wilson(b['source_defective'],b['rejected_defects'])
    data={'category':c,'condition':id,'scope':'retrospective','image_all_source_labels':im,
          'image_geometry_eligible':ei,'matched_clean_image_geometry_eligible':clean_eligible,
          'image_delta_vs_matched_clean':compact_delta(clean_eligible,ei,IMAGE_KEYS),
          'accepted_image':image_metrics(y[accepted],scores[accepted],cuts['image']),
          'pixel_all_eligible':raw,'pixel_accepted_eligible':selected,
          'pixel_matched_clean_geometry_eligible':aligned,
          'pixel_delta_vs_matched_clean':compact_delta(aligned,raw,PIXEL_KEYS),
          'policies':{'A':a,'B':b},'valid_pixels_per_image':int(roi.sum()),
          'geometry_eligible_images':len(ids),'geometry_eligible_defects':int(y[ids].sum()),
          'excluded_defects':int(y.sum()-y[ids].sum()),
          'lost_gt_pixels':sum(r['lost_gt'] for r in metadata),'outside_valid_gt_pixels':sum(r['outside_valid_gt'] for r in metadata),
          'images_with_lost_gt':sum(r['lost_gt']>0 for r in metadata),
          'uncertain_defect_visibility':'Photometric transforms retain source labels. Blur or clipping can obscure defects. No image was relabeled.',
          'photometric_acquisition':{'clipped_low_channels':sum(r['acquisition'].get('clipped_low_channels') or 0 for r in rows),
              'clipped_high_channels':sum(r['acquisition'].get('clipped_high_channels') or 0 for r in rows),
              'uniform_frames':sum(r['acquisition'].get('collapsed',False) for r in rows)},
          'reason_counts':{k:sum(k in r['policy']['reason_codes'] for r in rows)
                           for k in sorted({k for r in rows for k in r['policy']['reason_codes']})}}
    index={v['index']:v for v in raw_rows}
    diagnostics=[]
    for i,(n,r,meta) in enumerate(zip(names,rows,metadata,strict=True)):
        p=r['policy']
        diagnostics.append({'path':n,'positive':bool(y[i]),'quality_score':p['quality_score'],
                            'quality_threshold':p['quality_threshold'],'accepted':bool(accepted[i]),
                            'raw_positive':bool(pred[i]),'geometry':meta,'pixel':index.get(i),'reason_codes':p['reason_codes']})
    atomic_json(tmp/'per-image.json',diagnostics)
    data['seconds']=time.perf_counter()-t
    finish(final,tmp,ident,data)
    return data


def performance(c):
    folder=ROOT/'benchmark'/c
    check(folder,owner('matched-edge-performance',c))
    b=read(folder/'result.json')
    out={}
    for arm in ('A','B'):
        blocks=[v for v in b['blocks'] if v['arm']==arm]
        samples=[r for v in blocks for r in v['measurements']]
        out[arm]={}
        for label in ('all','accepted','rejected'):
            select=[r for r in samples if label=='all' or r['quality_status'].lower()==label]
            keys=set().union(*(r.keys() for r in select))-{'path','condition','rgb_sha256','quality_status','cuda_calls'}
            out[arm][label]={'samples':len(select),
                'stages':{k:describe([r[k] for r in select if k in r]) for k in sorted(keys)},
                'images_per_second':1000*len(select)/sum(r['end_to_end_ms'] for r in select) if select else None,
                'cuda_calls':sum(r['cuda_calls'] for r in select)}
        out[arm]['peak_allocated_bytes']=max(v['cuda_memory']['peak_allocated_bytes'] for v in blocks)
        out[arm]['peak_reserved_bytes']=max(v['cuda_memory']['peak_reserved_bytes'] for v in blocks)
        out[arm]['sampled_rss_bytes']=max(v['cpu_memory']['VmRSS'] for v in blocks)
        out[arm]['process_hwm_bytes']=max(v['cpu_memory']['VmHWM'] for v in blocks)
    return out


def reduce_condition(records,rows):
    packs={}
    profiles={k:macro([r[k] for r in records],IMAGE_KEYS) for k in
              ('image_all_source_labels','image_geometry_eligible','matched_clean_image_geometry_eligible','accepted_image')}
    parts={k:macro([r[k] for r in records],PIXEL_KEYS) for k in
           ('pixel_all_eligible','pixel_accepted_eligible','pixel_matched_clean_geometry_eligible')}
    for arm in ('A','B'):
        policies=[r['policies'][arm] for r in records]
        totals={k:sum(p[k] for p in policies) for k in ('images','source_normals','source_defective','accepted','rejected',
                    'accepted_correctly_detected_defects','accepted_missed_defects','accepted_normal_false_alarms',
                    'accepted_correctly_normal','rejected_defects','rejected_normals')}
        packs[arm]={'counts':totals,'macro_rates':macro(policies,POLICY_KEYS)}
        assert totals['source_defective']==totals['accepted_correctly_detected_defects']+totals['accepted_missed_defects']+totals['rejected_defects']
    curve=risk_curve([r['positive'] for r in rows],[r['raw_positive'] for r in rows],
                     [r['quality_score'] for r in rows],[r['quality_threshold'] for r in rows])
    assert curve['locked']['accepted']==packs['B']['counts']['accepted']
    means=lambda block:{k:v['macro_mean'] for k,v in block.items()}
    return {'images':profiles,'pixels':parts,'policies':packs,
            'image_macro_delta_vs_matched_clean':compact_delta(means(profiles['matched_clean_image_geometry_eligible']),
                    means(profiles['image_geometry_eligible']),IMAGE_KEYS),
            'pixel_macro_delta_vs_matched_clean':compact_delta(means(parts['pixel_matched_clean_geometry_eligible']),
                    means(parts['pixel_all_eligible']),PIXEL_KEYS),
            'geometry':{k:sum(r[k] for r in records) for k in ('geometry_eligible_images','geometry_eligible_defects',
                        'excluded_defects','lost_gt_pixels','outside_valid_gt_pixels','images_with_lost_gt')},
            'risk_coverage':curve,
            'pixel_false_positive_totals':{k:{f:sum(r[k][f] for r in records) for f in
                     ('normal_fp','normal_fp_images','fp_near','fp_intermediate','fp_far')} for k in parts}}


def main():
    cv2.setNumThreads(1)
    plan=freeze()
    with lock():
        t=time.perf_counter()
        assert read(ROOT/'gpu-complete.json')['complete']
        results={}
        ids=['clean',*plan['conditions']]
        for c in CATEGORIES:
            names=plan['categories'][c]['test']
            baseline=frozen_baseline(c,names)
            spatial=geometric_support(baseline[0])
            results[c]={}
            for k in ids:
                results[c][k]=analyze_case(c,k,plan,baseline,spatial)
            print('RELIABILITY METRICS SEALED',c,flush=True)
        ident=owner('aggregate-reliability')
        final,tmp=stage('analysis/summary',ident)
        if tmp is None:
            return
        all_condition={}
        for k in ids:
            rows=[r for c in CATEGORIES for r in read(ROOT/f'analysis/{c}/{k}/per-image.json')]
            all_condition[k]=reduce_condition([results[c][k] for c in CATEGORIES],rows)
        clean=all_condition['clean']['policies']['B']['counts']
        clean['normal_rejection_wilson95']=wilson(clean['source_normals'],clean['rejected_normals'])
        clean['defect_rejection_wilson95']=wilson(clean['source_defective'],clean['rejected_defects'])
        finish(final,tmp,ident,{'retrospective':True,'conditions':all_condition,
             'benchmark':{c:performance(c) for c in CATEGORIES},'seconds':time.perf_counter()-t,
             'counting':'Operational rejections are abstentions, never true positives. Policy and source-label image denominators include all cases. Pixel metrics use annotated eligible regions only.'})


if __name__=='__main__':
    main()
