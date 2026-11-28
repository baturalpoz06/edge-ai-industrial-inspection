"""Native 256-pixel metrics shared by all three frozen model comparisons."""
import numpy as np
from baseline.metrics import binary_metrics,threshold_metrics
from robustness.metrics import confusion,pooled_confusion,describe,rank_histogram,rank_metrics


def summary(paths,scores,maps,masks,thresholds):
    a=np.asarray(maps);g=np.asarray(masks);s=np.asarray(scores,dtype=np.float64);labels=np.array(['/good/' not in p for p in paths],np.uint8)
    if a.shape!=(len(paths),256,256) or a.dtype!=np.float32 or g.shape!=a.shape or g.dtype!=np.uint8 or not np.isfinite(a).all() or not np.isin(g,[0,1]).all():raise ValueError('Malformed native prediction/GT arrays')
    if any(not g[i].any() and labels[i] for i in range(len(paths))):raise ValueError('Anomalous original mask has no 256NN support')
    def subset(indices):
        ix=np.array(indices,dtype=int);ys=labels[ix];ss=s[ix];aa=a[ix];gg=g[ix]
        rows=[{'pixel':confusion(gt,amap>thresholds['pixel']),'label':int(label),'area':int((amap>thresholds['pixel']).sum())} for amap,gt,label in zip(aa,gg,ys)]
        counts=pooled_confusion(rows,'pixel');image=threshold_metrics(ys,ss,thresholds['image']);cm=np.array(image['confusion_matrix']);tp=int(cm[1,1]);fp=int(cm[0,1]);image['precision']=tp/(tp+fp) if tp+fp else None
        return {'image':binary_metrics(ys,ss),'threshold':image,'pixel':rank_metrics(rank_histogram(gg,aa)),
            'pixel_micro':counts,'pixel_fpr':counts['fp']/(counts['fp']+counts['tn']) if counts['fp']+counts['tn'] else None,
            'pixel_recall':counts['tp']/(counts['tp']+counts['fn']) if counts['tp']+counts['fn'] else None,
            'anomaly_mean_iou':describe([r['pixel']['iou'] for r in rows if r['label'] and r['pixel']['iou'] is not None]),
            'anomaly_mean_dice':describe([r['pixel']['dice'] for r in rows if r['label'] and r['pixel']['dice'] is not None]),
            'all_defined_image_mean_iou':describe([r['pixel']['iou'] for r in rows if r['pixel']['iou'] is not None]),
            'mean_positive_area':describe([r['area'] for r in rows]),
            'normal_mean_positive_area':describe([r['area'] for r in rows if not r['label']]),
            'normal':int((ys==0).sum()),'anomalous':int(ys.sum())}
    result=subset(range(len(paths)));defects=sorted({p.split('/')[2] for p in paths if '/good/' not in p})
    result['per_defect_vs_shared_normals']={d:subset([i for i,p in enumerate(paths) if p.split('/')[2] in ['good',d]]) for d in defects}
    result['definition']='Native256NN annotations, all original images; category micro from pooledTPFPFN, anomalous-image means separate, empty union omitted/null; defects share original normals and cannot be summed; source annotations/photometric visibility not independently verified'
    return result
