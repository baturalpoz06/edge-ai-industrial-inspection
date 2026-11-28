"""Scientific training-loss figure from completed histories, never model selection."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from multicategory.state import atomic_file,atomic_json,digest,seal,inspect_stage,publish,Inconsistent
from supersimple.state import ROOT,read


def render():
    m=read(ROOT/'manifest.json');final=ROOT/'training-plots';stage=ROOT/'training-plots.staging'
    if final.exists():
        r=inspect_stage(final)
        if r is None or r['manifest_sha256']!=digest(ROOT/'manifest.json'):raise Inconsistent('Training plot receipt mismatch')
        print('Reused sealed loss figure',flush=True);return
    if stage.exists():raise Inconsistent('Inspect existing training plot staging')
    histories={}
    for c in m['categories']:
        folder=ROOT/'categories'/c/'train'
        if inspect_stage(folder) is None:raise Inconsistent('All four trained histories required before loss plotting')
        histories[c]=read(folder/'result.json')['history']
    stage.mkdir();fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,(c,history) in zip(axes.flat,histories.items()):
        for key in ['total','map_focal','map_truncated_l1','score_focal']:ax.plot([h['epoch'] for h in history],[h['loss'][key] for h in history],label=key,linewidth=1)
        for milestone in [240,270]:ax.axvline(milestone,color='gray',linestyle=':',linewidth=.8)
        ax.set(title=c,xlabel='Completed epoch',ylabel='Mean synthetic-training loss');ax.set_ylim(bottom=0);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Final-epoch300 selection; stochastic fitting losses are diagnostic, not validation performance')
    atomic_file(stage/'loss-components.png',lambda f:fig.savefig(f,format='png',dpi=150));plt.close(fig)
    atomic_json(stage/'index.json',{'histories':{c:digest(ROOT/'categories'/c/'train/result.json') for c in m['categories']},'epochs':300,'scope':'Mean batch losses, fixed300epochs; no loss-driven selection or independent quality claim'})
    seal(stage,{'manifest_sha256':digest(ROOT/'manifest.json'),'kind':'Task013 actual training-loss diagnostics'});publish(stage,final);print('Saved actual300epoch loss curves',flush=True)


if __name__=='__main__':render()
