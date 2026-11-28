"""Exact rank metrics and normal-only threshold policy."""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def checked(labels, scores):
    y, s = np.asarray(labels).reshape(-1), np.asarray(scores).reshape(-1)
    if not len(y) or y.shape != s.shape or not np.isfinite(s).all() or not np.isin(y,[0,1]).all():
        raise ValueError('Empty, mismatched, nonfinite or nonbinary metric inputs')
    return y.astype(np.uint8), s


def binary_metrics(labels, scores):
    y, s = checked(labels, scores)
    if len(np.unique(y)) != 2:
        return {'auroc':None,'average_precision':None,'undefined_reason':'both classes required','count':len(y),'positives':int(y.sum())}
    return {'auroc':float(roc_auc_score(y,s)), 'average_precision':float(average_precision_score(y,s)), 'count':len(y), 'positives':int(y.sum()), 'undefined_reason':None}


def normal_threshold(scores, quantile):
    s = np.asarray(scores)
    if not s.size or not np.isfinite(s).all() or not 0 < quantile < 1:
        raise ValueError('Invalid calibration scores/quantile')
    return float(np.quantile(s, quantile, method='higher'))


def threshold_metrics(labels, scores, threshold):
    y, s = checked(labels, scores)
    if not np.isfinite(threshold):
        raise ValueError('Nonfinite threshold')
    cm=confusion_matrix(y,s>threshold,labels=[0,1])
    tn,fp,fn,tp=(int(x) for x in cm.ravel())
    return {'threshold':float(threshold),'comparison':'>','confusion_matrix':cm.tolist(),'matrix_order':'rows true [normal,anomaly], columns predicted [normal,anomaly]','recall':tp/(tp+fn) if tp+fn else None,'fpr':fp/(fp+tn) if fp+tn else None}
