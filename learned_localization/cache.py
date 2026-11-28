"""Capture compatible CUDA PatchCore and frozen feature inputs."""
import argparse
import gc
import time
from pathlib import Path

from inspection.service import decode
import numpy as np
from PIL import Image
import torch

from advanced_localization.gpu import frame,learn
from advanced_localization.synthetic import defect
from baseline import run as pc
from baseline.data import load_mask
from inspection.registry import SOURCE,TASK,read
from multicategory.state import atomic_file,atomic_json,digest
from learned_localization.protocol import BASE,CATEGORIES,ROOT,SIDE,create_plan,publish_stage,source,stage,storage,worker


def extractor(category):
    cfg=read(TASK/'manifest.json')['experiments'][category+'/patchcore']['config']
    m=pc.build_model(SOURCE,{**cfg,'layers':['layer1','layer2','layer3']})
    m.layers=['layer2','layer3']
    return m


def embed(model, feats):
    pooled={name:model.feature_pooler(feats[name]) for name in model.layers}
    return model.reshape_embedding(model.generate_embedding(pooled))


def compressed(feat):
    x=torch.nn.functional.adaptive_avg_pool2d(feat,(64,64))
    return torch.tanh(x.reshape(1,8,-1,64,64).mean(2))


def measure(model,rgb, features=True):
    x=frame(rgb,512)
    start=time.perf_counter()
    raw=model.feature_extractor(x)
    rows=embed(model,raw)
    torch.cuda.synchronize()
    t1=time.perf_counter()
    distance,indices=model.nearest_neighbors(rows,1)
    torch.cuda.synchronize()
    t2=time.perf_counter()
    values=distance.reshape(64,64).cpu().numpy().copy()
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite PatchCore map')
    extra=torch.cat([compressed(raw['layer1']),compressed(raw['layer2'])],1)[0].cpu().numpy().copy() if features else None
    return values,extra,{'features_ms':1000*(t1-start),'patch_search_ms':1000*(t2-t1),
                         'feature_shapes':{k:list(v.shape) for k,v in raw.items()}}


def bank(phase,c,paths,plan):
    owner={'phase':phase,'category':c,'kind':'normal-only PatchCore reference','protocol_sha256':digest(ROOT/'protocol.json')}
    final,temp=stage(Path('banks')/phase/c,owner)
    if temp is not None:
        if not all('/train/good/' in p for p in paths):
            raise ValueError('Only fitting normals may enter a bank')
        start=time.perf_counter()
        model=extractor(c)
        with torch.inference_mode():
            fitted, info=learn(model,BASE,paths,{'inputs':{str(SOURCE/'dataset'/n):h for n,h in plan['inputs'].items()}},
                                int(len(paths)*1024*.01))
            model.memory_bank=fitted.cuda()
            maxima=[float(measure(model,decode(source(n,plan)),False)[0].max()) for n in paths[:12]]
        scale=float(np.quantile(maxima,.95,method='higher'))
        if scale<=0:
            raise ValueError('Degenerate bank normalizer')
        atomic_file(temp/'bank.pt',lambda f:torch.save({'memory_bank':fitted},f))
        atomic_json(temp/'result.json',{'paths':paths,'scale':scale,'scale_fitting_paths':paths[:12],
                    'fit':info,'sha256':digest(temp/'bank.pt'),'wall_seconds':time.perf_counter()-start})
        publish_stage(final,temp,owner)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return final


def dev_records(tag,c,plan):
    if tag=='A':
        split=plan['tracks']['A'][c]['development']
        return [{'path':n,'role':role,'replica':j}
                for key,role in [('bank','train'),('val','val'),('devcal','calibration')]
                for n in split[key] for j in ((-1,0,1) if role!='calibration' else (-1,))]
    if tag=='B':
        spec=plan['tracks']['B'][c]
        return [{'path':n,'role':spec['scope'],'replica':-1} for n in spec['examples']]+[
            {'path':n,'role':'calibration','replica':-1} for n in spec['devcal'][:12]]
    raise ValueError(tag)


def input_pair(row, plan, take_mask=True):
    p=row['path']
    rgb=decode(source(p,plan))
    m=None
    meta={}
    if row['replica']>=0:
        rgb,mask,meta=defect(rgb,p,row['replica'])
        if take_mask:
            m=np.asarray(Image.fromarray(mask).resize((SIDE,SIDE),Image.Resampling.NEAREST))
    elif take_mask and '/test/' in p:
        from baseline.data import matching_mask
        original=matching_mask(p)
        if original:
            source(original,plan)
        m=load_mask(SOURCE/'dataset',p,SIDE)
    return rgb,np.zeros((SIDE,SIDE),np.uint8) if m is None else m,meta


def cache(tag,c,plan,phase='development'):
    if phase=='development':
        records=dev_records(tag,c,plan)
        paths=(plan['tracks']['A'][c]['development']['bank'] if tag=='A' else plan['tracks']['B'][c]['bank'])
        bank_phase=tag
    else:
        records=[{'path':n,'role':phase,'replica':-1} for n in plan['tracks']['A'][c][phase]]
        paths=plan['tracks']['A'][c]['full_fit']
        bank_phase='target'
    owner={'tag':tag,'category':c,'phase':phase,'protocol_sha256':digest(ROOT/'protocol.json')}
    if phase!='development':
        owner['finalists_sha256']=digest(ROOT/'finalists.json')
    final,temp=stage(Path('cache')/phase/tag/c,owner)
    if temp is None:
        return
    start=time.perf_counter()
    storage(len(records)*450000)
    b=bank(bank_phase,c,paths,plan)
    info=read(b/'result.json')
    model=extractor(c)
    model.memory_bank=torch.load(b/'bank.pt',map_location='cpu',weights_only=True)['memory_bank'].cuda()
    n=len(records)
    rgb=mem(temp,'rgb',(n,3,SIDE,SIDE),np.uint8)
    maps=mem(temp,'pc',(n,1,64,64),np.float16)
    extra=mem(temp,'feature',(n,16,64,64),np.float16)
    gt=mem(temp,'gt',(n,1,SIDE,SIDE),np.uint8)
    with torch.inference_mode():
        for i,row in enumerate(records):
            image,mask,meta=input_pair(row,plan,take_mask=(phase=='development'))
            raw,f,t=measure(model,image)
            rgb[i]=np.asarray(Image.fromarray(image).resize((SIDE,SIDE),Image.Resampling.BILINEAR)).transpose(2,0,1)
            maps[i,0]=np.clip(raw/info['scale'],0,4)
            extra[i]=f
            gt[i,0]=mask
            row.update(meta)
    for a in (rgb,maps,extra,gt):
        a.flush()
    atomic_json(temp/'result.json',{'records':records,'bank_sha256':info['sha256'],
                'shapes':t['feature_shapes'],'wall_seconds':time.perf_counter()-start})
    publish_stage(final,temp,owner)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print('CACHE',tag,c,phase,n,flush=True)


def mem(root,key,shape,dtype):
    return np.lib.format.open_memmap(root/(key+'.npy'),mode='w+',dtype=dtype,shape=shape)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=('A','B'))
    a=p.parse_args()
    with worker('cache-'+a.tag) as check:
        frozen=create_plan()
        for c in frozen['tracks'][a.tag]:
            check()
            cache(a.tag,c,frozen)
