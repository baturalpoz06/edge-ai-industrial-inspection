"""Exact tied-score rank sufficient statistics and explicit conditional metrics."""
import numpy as np
from baseline.metrics import binary_metrics,threshold_metrics


def rank_histogram(labels,scores):
    y=np.asarray(labels).reshape(-1);s=np.asarray(scores).reshape(-1)
    if not len(y) or y.shape!=s.shape or s.dtype!=np.float32 or not np.isfinite(s).all() or not np.isin(y,[0,1]).all():raise ValueError('Invalid pixel rank inputs')
    order=np.argsort(s,kind='stable');values=s[order];sorted_y=y[order].astype(np.uint8)
    starts=np.r_[0,np.flatnonzero(values[1:]!=values[:-1])+1]
    pos=np.add.reduceat(sorted_y,starts,dtype=np.int64);counts=np.diff(np.r_[starts,len(values)])
    return {'score':values[starts].astype(np.float32),'positive':pos.astype(np.uint32),'negative':(counts-pos).astype(np.uint32)}


def rank_metrics(hist):
    s,p,n=[np.asarray(hist[k]) for k in ['score','positive','negative']]
    if s.ndim!=1 or p.shape!=s.shape or n.shape!=s.shape or not np.isfinite(s).all() or np.any(s[1:]<=s[:-1]) or np.any(p<0) or np.any(n<0) or np.any(p.astype(np.int64)+n.astype(np.int64)==0):raise ValueError('Invalid rank histogram')
    p=p.astype(np.float64);n=n.astype(np.float64);P=float(p.sum());N=float(n.sum());count=int(P+N)
    if not P or not N:return {'auroc':None,'average_precision':None,'count':count,'positives':int(P),'undefined_reason':'both classes required'}
    np_before=np.cumsum(n)-n
    auroc=float(np.sum(p*(np_before+.5*n))/(P*N))
    p_ge=P-(np.cumsum(p)-p);n_ge=N-np_before
    ap=float(np.sum(p/P*(p_ge/(p_ge+n_ge))))
    return {'auroc':auroc,'average_precision':ap,'count':count,'positives':int(P),'undefined_reason':None}


def confusion(gt,pred):
    y=np.asarray(gt,dtype=bool);p=np.asarray(pred,dtype=bool)
    if y.shape!=p.shape:raise ValueError('Confusion shape mismatch')
    tp=int((y&p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum())
    union=tp+fp+fn;denom=2*tp+fp+fn
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'iou':tp/union if union else None,'dice':2*tp/denom if denom else None,'empty_reason':'no positive GT or prediction' if not union else None}


def pooled_confusion(rows,key):
    c={k:sum(r[key][k] for r in rows) for k in ['tp','fp','fn','tn']}
    union=c['tp']+c['fp']+c['fn'];denom=2*c['tp']+c['fp']+c['fn']
    return {**c,'iou':c['tp']/union if union else None,'dice':2*c['tp']/denom if denom else None,'empty_reason':'no positive GT or prediction' if not union else None}


def describe(values):
    a=np.asarray(values,dtype=float)
    if not a.size:return None
    if not np.isfinite(a).all():raise ValueError('Nonfinite summary input')
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),'p95':float(np.quantile(a,.95)),'min':float(a.min()),'max':float(a.max())}


def decision_summary(labels,clean,scores,threshold):
    y=np.asarray(labels);a=np.asarray(clean);b=np.asarray(scores)
    if len(y)==0:return {'count':0,'ranking':None,'threshold':None,'undefined_reason':'no eligible images'}
    ranking=binary_metrics(y,b);q=threshold_metrics(y,b,threshold);old=a>threshold;new=b>threshold
    return {'count':len(y),'ranking':ranking,'threshold':q,
        'score_delta':describe(b-a),'absolute_score_delta':describe(np.abs(b-a)),
        'decision_flip_rate':float((old!=new).mean()),'predicted_normal_to_anomaly':int((~old&new).sum()),
        'predicted_anomaly_to_normal':int((old&~new).sum()),
        'new_normal_false_alarms':int(((y==0)&~old&new).sum()),'persistent_normal_false_alarms':int(((y==0)&old&new).sum()),
        'resolved_normal_false_alarms':int(((y==0)&old&~new).sum()),'new_anomalous_misses':int(((y==1)&old&~new).sum()),
        'restored_anomaly_detections':int(((y==1)&~old&new).sum())}


def mask_motion(clean,pred,valid):
    a=clean&valid;b=pred&valid;intersection=int((a&b).sum());union=int((a|b).sum())
    center=None
    if a.any() and b.any():center=float(np.linalg.norm(np.mean(np.argwhere(a),axis=0)-np.mean(np.argwhere(b),axis=0)))
    return {'matched_clean_positive':int(a.sum()),'perturbed_valid_positive':int(b.sum()),'valid_pixels':int(valid.sum()),
            'prediction_mask_iou':intersection/union if union else None,'centroid_shift_pixels':center,
            'empty_reason':'one or both masks empty' if center is None else None}


def macro(rows,keys):
    result={}
    for k in keys:
        a=[r[k] for r in rows if r.get(k) is not None]
        result[k]={'macro_mean':float(np.mean(a)) if a else None,'defined_categories':len(a),'total_categories':len(rows),'weighting':'equal category weight'}
    return result


def analyze_rows(rows,threshold):
    y=[r['label'] for r in rows];clean=[r['clean_score'] for r in rows];scores=[r['score'] for r in rows]
    eligible=[r for r in rows if r['eligible']]
    pixel=[r for r in eligible if r['valid_pixels']>0]
    anomalies=[r for r in pixel if r['label']==1]
    def eligible_image(use_clean):return decision_summary([r['label'] for r in eligible],[r['clean_score'] for r in eligible],[r['clean_score'] if use_clean else r['score'] for r in eligible],threshold)
    return {'source_annotation_image':decision_summary(y,clean,scores,threshold),
        'eligible_image':eligible_image(False),'matched_clean_image':eligible_image(True),
        'eligible_images':len(eligible),'excluded_anomalous_images':sum(r['label']==1 and not r['eligible'] for r in rows),
        'known_crop_loss_images':sum(r['geometry']['lost_gt_pixels']>0 for r in rows),
        'full_frame_positive_area_delta':describe([r['area']-r['clean_area'] for r in rows]),
        'pixel_perturbed_confusion':pooled_confusion(pixel,'pixel_perturbed'),
        'pixel_matched_clean_confusion':pooled_confusion(pixel,'pixel_clean'),
        'anomalous_image_iou':describe([r['pixel_perturbed']['iou'] for r in anomalies if r['pixel_perturbed']['iou'] is not None]),
        'anomalous_image_dice':describe([r['pixel_perturbed']['dice'] for r in anomalies if r['pixel_perturbed']['dice'] is not None]),
        'matched_clean_anomalous_image_iou':describe([r['pixel_clean']['iou'] for r in anomalies if r['pixel_clean']['iou'] is not None]),
        'matched_clean_anomalous_image_dice':describe([r['pixel_clean']['dice'] for r in anomalies if r['pixel_clean']['dice'] is not None]),
        'timings':{k:describe([r['timing'][k] for r in rows]) for k in rows[0]['timing']} if rows else {},
        'label_scope':'All-image metrics use retained source annotations; annotation-supported/geometry-eligible metrics remove known geometric support loss and original256 NN-empty anomalous masks. Photometric visibility and semantic labels are not independently verified.'}
