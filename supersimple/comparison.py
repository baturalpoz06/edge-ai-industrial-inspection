"""Reconstruct native baseline localization metrics from immutable raw predictions."""
import hashlib
import numpy as np
from baseline.data import load_mask
from inspection.registry import REPO,SOURCE,TASK
from multicategory.state import atomic_json,inspect_stage,seal,publish,Inconsistent
from supersimple.state import ROOT,read,owner
from supersimple.metrics import summary


def retained(m,c,kind):
    entry=m['categories'][c]['historical_entries'][kind];exp=TASK/'experiments'/c/kind
    if inspect_stage(exp/'evaluation') is None:raise Inconsistent('Baseline evaluation not sealed')
    thresholds=read(exp/'calibration/result.json')['thresholds'];thresholds={k:thresholds[k] for k in ['image','pixel']}
    model_hash=read(exp/'fit/result.json')['model_sha256'];names=entry['test'];maps=[];masks=[];scores=[]
    if c=='bottle':
        path=SOURCE/'run/raw-predictions.npz' if kind=='patchcore' else REPO/'outputs/task006b/run/raw-predictions.npz'
        with np.load(path,allow_pickle=False) as d:
            if d['paths'].tolist()!=names:raise Inconsistent('Original Bottle raw path mismatch')
            for i,name in enumerate(names):maps.append(d['maps'][i].copy());masks.append(d['masks'][i].copy());scores.append(float(d['scores'][i]))
    else:
        for i,name in enumerate(names):
            with np.load(exp/'evaluation/samples'/f'{i:05d}.npz',allow_pickle=False) as d:
                a=d['map'].copy();g=d['mask'].copy();s=float(d['score']);h=hashlib.sha256(name.encode()+model_hash.encode()+np.float64(s).tobytes()+a.tobytes()+g.tobytes()).hexdigest()
                if str(d['path'])!=name or str(d['model_hash'])!=model_hash or str(d['payload_hash'])!=h:raise Inconsistent('Frozen baseline raw payload mismatch')
                maps.append(a);masks.append(g);scores.append(s)
    for name,g in zip(names,masks):
        if not np.array_equal(g,load_mask(SOURCE/'dataset',name,256)):raise Inconsistent('Baseline native256 GT mismatch')
    return names,np.asarray(scores),np.stack(maps),np.stack(masks),thresholds


def comparisons(m):
    for c in m['categories']:
        for kind in ['patchcore','padim']:
            final=ROOT/'comparisons'/c/kind;r=inspect_stage(final)
            if r is not None:
                if any(r.get(k)!=v for k,v in owner(c,'comparison-'+kind).items()):raise Inconsistent('Comparison owner mismatch')
                names,s,a,g,t=retained(m,c,kind);result=read(final/'result.json')
                if result['paths']!=names or result['thresholds']!=t or result['metrics']!=summary(names,s,a,g,t):raise Inconsistent('Baseline comparison reconstruction mismatch')
                continue
            names,s,a,g,t=retained(m,c,kind);q=summary(names,s,a,g,t)
            stage=final.with_name(kind+'.staging');stage.mkdir(parents=True,exist_ok=True)
            atomic_json(stage/'result.json',{'owner':owner(c,'comparison-'+kind),'model':kind,'thresholds':t,'paths':names,'metrics':q,'scope':'Recomputed native metrics from retained predictions; zero historical quality inference'})
            seal(stage,owner(c,'comparison-'+kind));publish(stage,final)
