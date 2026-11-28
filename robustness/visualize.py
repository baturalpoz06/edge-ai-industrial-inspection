"""Deterministic six-view comparisons from sealed stress diagnostics only."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from robustness.reference import Reference
from robustness.study import selected_indices
from robustness.state import read
from inspection.registry import SOURCE
from multicategory.state import atomic_file,atomic_json,digest,seal,inspect_stage


def validate_visualizations(path,root,m):
    receipt=inspect_stage(path)
    if receipt is None or receipt.get('manifest_sha256')!=digest(root/'manifest.json'):raise ValueError('Visualization manifest/receipt mismatch')
    index=read(path/'index.json');expected={(c,k['id'],i) for c in m['protocol']['diagnostics']['categories'] for k in m['protocol']['conditions'] for i in selected_indices(m,c)}
    actual=set()
    for row in index['records']:
        i=int(Path(row['file']).stem);key=(row['category'],row['condition'],i);actual.add(key)
        source=root/'conditions'/row['category']/row['condition']/'diagnostics'/f'{i:05d}.npz'
        if digest(source)!=row['source_diagnostic_sha256']:raise ValueError('Visualization diagnostic changed')
    if actual!=expected or len(index['records'])!=80 or index['count']!=80:raise ValueError('Visualization selection differs from frozen set')


def render(root):
    root=Path(root);destination=root/'visualizations';m=read(root/'manifest.json')
    if destination.exists():
        validate_visualizations(destination,root,m);print('Reused sealed visualization set; no new inference',flush=True);return
    stage=root/'visualizations.staging'
    if inspect_stage(stage) is not None:
        validate_visualizations(stage,root,m);stage.rename(destination);print('Promoted validated sealed visualizations',flush=True);return
    if stage.exists():stage.rename(root/('visualizations.incomplete-'+str(time.time_ns())))
    stage.mkdir();records=[]
    for c in m['protocol']['diagnostics']['categories']:
        info=m['categories'][c];ref=Reference(c,info['entry'],info['identity']);t=info['identity']['thresholds']
        for spec in m['protocol']['conditions']:
            folder=root/'conditions'/c/spec['id']
            if inspect_stage(folder) is None:raise ValueError('Cannot visualize incomplete condition')
            rows=read(folder/'rows.json')
            for i in selected_indices(m,c):
                row=rows[i];old,gt,score=ref.sample(i)
                with Image.open(SOURCE/'dataset'/row['path']) as original:rgb=np.array(original.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
                with np.load(folder/'diagnostics'/f'{i:05d}.npz',allow_pickle=False) as d:changed=d['rgb'].copy();amap=d['map'].copy()
                heat=lambda a:cv2.applyColorMap(np.clip(a/(2*t['pixel'])*255,0,255).astype(np.uint8),cv2.COLORMAP_INFERNO)
                mask=lambda a:np.repeat(((a>t['pixel'])*255).astype(np.uint8)[...,None],3,axis=2)
                tiles=[cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),cv2.cvtColor(changed,cv2.COLOR_RGB2BGR),heat(old),heat(amap),mask(old),mask(amap)]
                canvas=np.zeros((350,1536,3),np.uint8)
                for j,(a,label) in enumerate(zip(tiles,['Original input','Perturbed input','Native clean heatmap','Perturbed heatmap','Native clean mask','Perturbed full mask'])):
                    canvas[30:286,j*256:(j+1)*256]=a
                    cv2.putText(canvas,label,(j*256+6,21),cv2.FONT_HERSHEY_SIMPLEX,.45,(235,235,235),1,cv2.LINE_AA)
                old_pred='ANOMALY' if score>t['image'] else 'NORMAL';new_pred='ANOMALY' if row['decision'] else 'NORMAL'
                line=f"{row['path']} | {spec['id']} ({spec['value']}) | image cutoff {t['image']:.6f} | clean {score:.6f} {old_pred} -> stress {row['score']:.6f} {new_pred}"
                cv2.putText(canvas,line,(8,310),cv2.FONT_HERSHEY_SIMPLEX,.45,(235,235,235),1,cv2.LINE_AA)
                cv2.putText(canvas,f"Source annotations; eligible {row['eligible']}; GT crop loss {row['geometry']['lost_gt_pixels']}px | pixel cutoff {t['pixel']:.6f}; full masks shown | MVTec AD, CC BY-NC-SA4.0; noncommercial research",(8,335),cv2.FONT_HERSHEY_SIMPLEX,.43,(235,235,235),1,cv2.LINE_AA)
                ok,png=cv2.imencode('.png',canvas)
                if not ok:raise ValueError('Diagnostic PNG encoding failed')
                target=stage/c/spec['id']/f'{i:05d}.png';atomic_file(target,lambda f:f.write(png.tobytes()))
                records.append({'category':c,'condition':spec['id'],'path':row['path'],'file':str(target.relative_to(stage)),'source_diagnostic_sha256':digest(folder/'diagnostics'/f'{i:05d}.npz'),'eligibility':row['eligible'],'score':row['score'],'clean_score':score})
    atomic_json(stage/'index.json',{'count':len(records),'selection':m['protocol']['diagnostics'],'records':records,'renderer_sha256':digest(__file__),'scope':'Fixed selection; genuine newly inferred perturbed maps versus retained native clean reference. No outcome-based selection or fresh inference in this renderer.'})
    seal(stage,{'kind':'Task012 frozen-selection six-view stress visualizations','manifest_sha256':digest(root/'manifest.json')})
    stage.rename(destination);print('Rendered',len(records),'fixed visual comparisons',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('outputs/task012'));render(p.parse_args().root)
