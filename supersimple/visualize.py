"""Fixed genuine native-coordinate comparisons; no model inference or mask alteration."""
import json,time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from inspection.registry import SOURCE
from multicategory.state import atomic_file,atomic_json,digest,seal,inspect_stage,publish,Inconsistent
from supersimple.state import ROOT,read
from supersimple.comparison import retained
from supersimple.evaluate import saved_sample


def validate(path,m):
    r=inspect_stage(path)
    if r is None or r['manifest_sha256']!=digest(ROOT/'manifest.json'):raise Inconsistent('Visual receipt owner mismatch')
    index=read(path/'index.json');expected={(c,p) for c,info in m['categories'].items() for p in info['visuals']}
    if {(r['category'],r['path']) for r in index['records']}!=expected or len(index['records'])!=len(expected):raise Inconsistent('Fixed visual selection mismatch')
    for row in index['records']:
        if digest(ROOT/row['new_sample'])!=row['new_sample_sha256']:raise Inconsistent('Visual raw prediction changed')


def render():
    m=read(ROOT/'manifest.json');final=ROOT/'visualizations';stage=ROOT/'visualizations.staging'
    if final.exists():validate(final,m);print('Reused fixed native visual set; zero inference',flush=True);return
    if inspect_stage(stage) is not None:validate(stage,m);publish(stage,final);return
    if stage.exists():stage.rename(ROOT/('visualizations.incomplete-'+str(time.time_ns())))
    stage.mkdir();records=[]
    for c,info in m['categories'].items():
        if inspect_stage(ROOT/'categories'/c/'evaluation') is None:raise Inconsistent('Cannot visualize incomplete clean evaluation')
        names,old_scores,old_maps,gt,pc=retained(m,c,'patchcore');cal=read(ROOT/'categories'/c/'calibration/result.json');ssn=cal['thresholds']
        for name in info['visuals']:
            i=names.index(name);source=ROOT/'categories'/c/'evaluation/samples'/f'{i:05d}.npz';meta={'manifest_sha256':digest(ROOT/'manifest.json'),'category':c,'stage':'evaluation','path':name,'image_sha256':m['inputs'][str(SOURCE/'dataset'/name)],'model_sha256':cal['model_sha256']};score,amap,g=saved_sample(source,meta)
            if not np.array_equal(g,gt[i]):raise Inconsistent('Visual GT mismatch')
            with Image.open(SOURCE/'dataset'/name) as image:rgb=np.array(image.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
            heat=lambda a,high:cv2.applyColorMap(np.rint(np.clip(a/high,0,1)*255).astype(np.uint8),cv2.COLORMAP_INFERNO)
            binary=lambda x:np.repeat((x.astype(np.uint8)*255)[...,None],3,axis=2)
            old_mask=old_maps[i]>pc['pixel'];new_mask=amap>ssn['pixel'];tiles=[cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),binary(g>0),heat(old_maps[i],2*pc['pixel']),heat(amap,1),binary(old_mask),binary(new_mask)]
            labels=['Original RGB','Ground truth (diagnostic)','PatchCore native heatmap','SuperSimpleNet heatmap','PatchCore full mask','SuperSimpleNet full mask'];canvas=np.zeros((415,1536,3),np.uint8)
            for j,(tile,label) in enumerate(zip(tiles,labels)):
                canvas[30:286,j*256:(j+1)*256]=tile;cv2.putText(canvas,label,(j*256+5,21),cv2.FONT_HERSHEY_SIMPLEX,.42,(240,240,240),1,cv2.LINE_AA)
            predicted=lambda s,t:'ANOMALY' if s>t else 'NORMAL'
            lines=[f"{name} | Native256 coordinates; fixed predeclared selection, no outcome ranking",
                f"PC image {old_scores[i]:.9g} > {pc['image']:.9g}: {predicted(old_scores[i],pc['image'])}; SSN image {score:.9g} > {ssn['image']:.9g}: {predicted(score,ssn['image'])}",
                f"Separate scales: PC 0..{2*pc['pixel']:.9g} / cutoff {pc['pixel']:.9g}; SSN 0..1 / cutoff {ssn['pixel']:.9g}; mask pixels {int(old_mask.sum())} / {int(new_mask.sum())}",
                'Ground truth never enters inference; full masks shown. Smaller area alone is not better localization.',
                'MVTec AD, Copyright2019 MVTec Software GmbH; CC BY-NC-SA4.0; local noncommercial research']
            for j,line in enumerate(lines):cv2.putText(canvas,line,(8,310+21*j),cv2.FONT_HERSHEY_SIMPLEX,.41,(240,240,240),1,cv2.LINE_AA)
            ok,png=cv2.imencode('.png',canvas)
            if not ok:raise ValueError('Visual encoding failed')
            target=stage/c/f'{i:05d}.png';atomic_file(target,lambda f:f.write(png.tobytes()));records.append({'category':c,'path':name,'file':str(target.relative_to(stage)),'new_sample':str(source.relative_to(ROOT)),'new_sample_sha256':digest(source),'pc_score':float(old_scores[i]),'ssn_score':score,'pc_positive_pixels':int(old_mask.sum()),'ssn_positive_pixels':int(new_mask.sum())})
    atomic_json(stage/'index.json',{'records':records,'count':len(records),'renderer_sha256':digest(__file__),'selection':'Frozen manifest category.visuals; all retained, no outcome filter','scope':'Actual saved native model outputs; no new inference, map/mask changes or browser screenshots'})
    seal(stage,{'manifest_sha256':digest(ROOT/'manifest.json'),'kind':'Task013 fixed six-panel native comparisons'});validate(stage,m);publish(stage,final);print('Rendered',len(records),'fixed actual comparisons',flush=True)


if __name__=='__main__':render()
