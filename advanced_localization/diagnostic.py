"""Retrospective fixed-ratio sweep of already frozen finalist scores."""
from pathlib import Path
import numpy as np

from inspection.registry import read
from multicategory.state import atomic_json,digest
from robustness.metrics import rank_histogram
from advanced_localization.protocol import CATEGORIES,ROOT


def sweep(hist, thresholds):
    levels,p,n=(hist[k] for k in ('score','positive','negative'))
    tail_p=np.r_[np.cumsum(p[::-1],dtype=np.int64)[::-1],0]
    tail_n=np.r_[np.cumsum(n[::-1],dtype=np.int64)[::-1],0]
    indices=np.searchsorted(levels,thresholds,side='right')
    tp,fp=tail_p[indices],tail_n[indices]
    return (tp/(tail_p[0]+fp)).tolist(),(tp/tail_p[0]).tolist()


def main():
    destination=ROOT/'retrospective-threshold-diagnostic.json'
    if destination.exists():
        raise FileExistsError(destination)
    assert read(ROOT/'final-run.json')['complete']
    finalist=read(ROOT/'finalists.json')['finalists']
    multipliers=np.linspace(0,1.25,101)
    evidence={}
    for c in CATEGORIES:
        base=ROOT/'analysis'/c
        report=read(base/'result.json')['models']
        with (np.load(Path('outputs/task014/capture')/c/'maps.npz',allow_pickle=False) as gt,
              np.load(base/'common.npz',allow_pickle=False) as score):
            truth=gt['gt']
            for f in finalist:
                alias=f['alias']
                if f['rule_settings']['mask']!='single':
                    raise ValueError('Only single-cutoff maps support this diagnostic')
                cut=report[alias]['thresholds']['256']
                iou,recall=sweep(rank_histogram(truth,score[f'{alias}_map']),multipliers*cut)
                evidence.setdefault(alias,{})[c]={'iou':iou,'recall':recall}
    envelope={}
    for alias,v in evidence.items():
        iou=np.mean([row['iou'] for row in v.values()],axis=0)
        recall=np.mean([row['recall'] for row in v.values()],axis=0)
        acceptable=recall>=.90
        envelope[alias]={'macro_iou':iou.tolist(),'macro_recall':recall.tolist(),
                         'diagnostic_max_iou_at_macro_recall_ge_90':float(iou[acceptable].max()) if acceptable.any() else None,
                         'reaches_both_60_iou_and_90_recall':bool(((iou>=.60)&acceptable).any())}
    atomic_json(destination,{'scope':'Retrospective test-label diagnostic only. 101 uniform cutoff multipliers from 0 to 1.25. No operating point is selected or changed.',
                'finalists_sha256':digest(ROOT/'finalists.json'),'multipliers':multipliers.tolist(),
                'category_curves':evidence,'macro':envelope})


if __name__=='__main__':
    main()
