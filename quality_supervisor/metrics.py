"""Selective reliability and fixed-threshold geometry-aware metrics."""
import math

import numpy as np

from baseline.metrics import binary_metrics
from robustness.metrics import confusion,rank_histogram,rank_metrics
from spatial_diagnosis.metrics import ratio,spatial_geometry


def rates(counts):
    tp,fp,fn,tn=(counts[k] for k in ('tp','fp','fn','tn'))
    return {**counts,'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),'fpr':ratio(fp,fp+tn)}


def image_metrics(labels,scores,cutoff):
    y=np.asarray(labels,dtype=bool)
    scores=np.asarray(scores,dtype=np.float64)
    counts=rates(confusion(y,scores>cutoff))
    rank=binary_metrics(y,scores) if len(y) else {'auroc':None,'average_precision':None,'undefined_reason':'no images','count':0,'positives':0}
    return {**counts,**rank}


def selective(labels,predicted,accepted):
    y,p,a=(np.asarray(x,dtype=bool) for x in (labels,predicted,accepted))
    if y.shape!=p.shape or y.shape!=a.shape or y.ndim!=1:
        raise ValueError('Unmatched image cohort')
    kept=confusion(y[a],p[a])
    count=int(a.sum())
    rejected=int((~a).sum())
    defect=int(y.sum())
    rej_def=int((~a&y).sum())
    rej_normal=rejected-rej_def
    tp,fp,fn,tn=(kept[k] for k in ('tp','fp','fn','tn'))
    assert count==tp+fp+fn+tn and tp+fn+rej_def==defect and fp+tn+rej_normal==len(y)-defect
    return {'images':len(y),'source_normals':len(y)-defect,'source_defective':defect,
            'accepted':count,'rejected':rejected,'coverage':ratio(count,len(y)),'rejection_rate':ratio(rejected,len(y)),
            'accepted_correctly_detected_defects':tp,'accepted_missed_defects':fn,'accepted_normal_false_alarms':fp,
            'accepted_correctly_normal':tn,'rejected_defects':rej_def,'rejected_normals':rej_normal,
            'accepted_image_error':ratio(fp+fn,count),'accepted_normal_fpr':ratio(fp,fp+tn),
            'accepted_defect_recall':ratio(tp,tp+fn),'full_cohort_defect_detection':ratio(tp,defect),
            'normal_rejection_rate':ratio(rej_normal,len(y)-defect),'defect_rejection_rate':ratio(rej_def,defect)}


def wilson(n,k,z=1.95996398454):
    if not n:
        return None
    p=k/n
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    span=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0,center-span),min(1,center+span)]


def risk_curve(labels,decision,score,cutoff):
    y,p=np.asarray(labels,bool),np.asarray(decision,bool)
    delta=np.asarray(score,np.float64)-np.asarray(cutoff,np.float64)
    if not (len(y) and y.shape==p.shape==delta.shape and np.isfinite(delta).all()):
        raise ValueError('Malformed risk-coverage evidence')
    order=np.argsort(delta,kind='stable')
    scores=delta[order]
    n=len(order)
    complete=np.r_[0,np.flatnonzero(scores[:-1]!=scores[1:])+1,n]
    if len(complete)>151:
        ids=np.unique(np.rint(np.linspace(0,len(complete)-1,151)).astype(int))
        complete=complete[ids]
    locked=int(np.searchsorted(scores,0,side='right'))
    lengths=np.unique(np.r_[complete,locked])
    wrong=np.r_[0,np.cumsum((p!=y)[order])]
    hits=np.r_[0,np.cumsum((p&y)[order])]
    def point(k):
        return {'accepted':int(k),'coverage':int(k)/n,'accepted_errors':int(wrong[k]),
                'accepted_risk':ratio(int(wrong[k]),int(k)),'detected_defects':int(hits[k]),
                'full_defect_detection':ratio(int(hits[k]),int(y.sum()))}
    return {'points':[point(k) for k in lengths], 'locked':point(locked),
            'scope':'Retrospective, equal normalized offset from category cutoff; ties accepted together; no threshold selection.'}


def pixel_metrics(gt,maps,cuts,valid,indices,geometries):
    n=len(indices)
    if not n:
        return {'images':0,'pixels':0,'tp':0,'fp':0,'fn':0,'tn':0,'iou':None,'dice':None,'recall':None,
                'precision':None,'fpr':None,'auroc':None,'average_precision':None,
                'normal_fp':0,'normal_pixels':0,'normal_fp_images':0,'normal_pixel_fpr':None,
                'fp_near':0,'fp_intermediate':0,'fp_far':0,'fp_bands':[0]*6,'eligible_fp_band_pixels':[0]*6},[]
    chosen=np.asarray(indices,np.int64)
    y=gt[chosen][:,valid]
    score=maps[chosen][:,valid]
    conf=rates(confusion(y,score>cuts))
    rank=rank_metrics(rank_histogram(y,score))
    rows=[]
    bands=np.zeros(6,np.int64)
    support=np.zeros(6,np.int64)
    normal_fp=normal_pixels=normal_fp_images=0
    for i in chosen:
        m=(maps[i]>cuts)&valid
        g=gt[i]&valid
        row=confusion(g[valid],m[valid])
        row['index']=int(i)
        if g.any():
            _,ge=geometries[i]
            neg=valid&~g
            f=np.bincount(ge[m&~g],minlength=6)
            bands+=f
            support+=np.bincount(ge[neg],minlength=6)
            row['fp_bands']=f.tolist()
        else:
            normal_fp+=row['fp']
            normal_pixels+=int(valid.sum())
            normal_fp_images+=int(row['fp']>0)
        rows.append(row)
    assert sum(bands)+normal_fp==conf['fp']
    return {**conf,**{k:rank[k] for k in ('auroc','average_precision')},'images':n,'pixels':int(y.size),
            'normal_fp':normal_fp,'normal_pixels':normal_pixels,'normal_fp_images':normal_fp_images,
            'normal_pixel_fpr':ratio(normal_fp,normal_pixels),'fp_near':int(bands[:2].sum()),
            'fp_intermediate':int(bands[2:4].sum()),'fp_far':int(bands[4:].sum()),
            'fp_bands':bands.tolist(),'eligible_fp_band_pixels':support.tolist()},rows


def geometric_support(gt):
    return [spatial_geometry(y) for y in gt]
