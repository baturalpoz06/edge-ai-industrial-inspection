"""Pinned Meta ViT-S/14 safetensors loaded through installed timm."""
import argparse
import gc
import time
from pathlib import Path

from inspection.service import decode
import numpy as np
import torch
import timm
from safetensors.torch import load_file

from advanced_localization.gpu import frame
from inspection.registry import read
from multicategory.state import atomic_file,atomic_json,digest
from learned_localization.cache import dev_records,input_pair,mem
from learned_localization.protocol import ROOT,create_plan,publish_stage,source,stage,worker

EXPECTED='ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'


def loaded():
    p=ROOT/'weights/model.safetensors'
    if digest(p)!=EXPECTED or read(p.with_name('provenance.json'))['sha256']!=EXPECTED:
        raise ValueError('DINOv2 pretrained identity mismatch')
    incoming=load_file(str(p))
    model=timm.create_model('vit_small_patch14_dinov2',pretrained=False,num_classes=0,
                            img_size=518,dynamic_img_size=True)
    mapping={'cls_token':'embeddings.cls_token','pos_embed':'embeddings.position_embeddings',
             'norm.weight':'layernorm.weight','norm.bias':'layernorm.bias'}
    for kind in ('weight','bias'):
        mapping[f'patch_embed.proj.{kind}']=f'embeddings.patch_embeddings.projection.{kind}'
    dst={out:incoming.pop(inp) for out,inp in mapping.items()}
    for block in range(12):
        start=f'encoder.layer.{block}'
        out=f'blocks.{block}'
        for name in ('norm1','norm2','mlp.fc1','mlp.fc2'):
            for kind in ('weight','bias'):
                dst[f'{out}.{name}.{kind}']=incoming.pop(f'{start}.{name}.{kind}')
        for layer in (1,2):
            dst[f'{out}.ls{layer}.gamma']=incoming.pop(f'{start}.layer_scale{layer}.lambda1')
        for kind in ('weight','bias'):
            dst[f'{out}.attn.proj.{kind}']=incoming.pop(f'{start}.attention.output.dense.{kind}')
            dst[f'{out}.attn.qkv.{kind}']=torch.cat([incoming.pop(f'{start}.attention.attention.{v}.{kind}')
                                                    for v in ('query','key','value')])
    if set(incoming)!={'embeddings.mask_token'}:
        raise ValueError(f'Unconsumed DINOv2 tensors differ: {list(incoming)}')
    model.load_state_dict(dst,strict=True)
    return model.eval().requires_grad_(False)


def tokens(model,rgb,mode):
    x=frame(rgb,392)
    if mode=='local':
        x=torch.cat([x[...,y:y+196,z:z+196] for y in (0,196) for z in (0,196)])
    out=model.forward_intermediates(x,indices=[5,11],norm=True,intermediates_only=True)
    if mode=='full':
        grids=[f[0] for f in out]
    else:
        grids=[torch.cat([torch.cat([f[0],f[1]],-1),torch.cat([f[2],f[3]],-1)],-2) for f in out]
    rows=[torch.nn.functional.normalize(g.permute(1,2,0).reshape(-1,384),dim=1) for g in grids]
    assert all(r.shape==(784,384) for r in rows)
    return rows


def score_tokens(rows,bank):
    result=[]
    for r,n in zip(rows,bank,strict=True):
        distances=[1-(f@n.T).amax(1) for f in r.split(256)]
        result.append(torch.cat(distances).clamp_min(0).view(28,28))
    a=torch.stack(result).cpu().numpy()
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite token distance')
    return a


def reference(model,phase,c,paths,plan,mode):
    owner={'phase':phase,'category':c,'mode':mode,'protocol_sha256':digest(ROOT/'protocol.json'),'weights':EXPECTED}
    dst,temp=stage(Path('dino-bank')/phase/c/mode,owner)
    if temp is not None:
        if not all('/train/good/' in p for p in paths):
            raise ValueError('DINO reference requires fitting normals')
        start=time.perf_counter()
        ids=(np.arange(4)*7+3)
        lattice=(ids[:,None]*28+ids).ravel().tolist()
        data=[]
        for name in paths:
            rgb=decode(source(name,plan))
            data.append(torch.stack([r[lattice] for r in tokens(model,rgb,mode)]))
        bank=torch.cat(data,1)
        maxima=np.stack([score_tokens(tokens(model,decode(source(n,plan)),mode),bank).max(axis=(1,2)) for n in paths[:12]])
        scale=np.quantile(maxima,.95,axis=0,method='higher').tolist()
        if min(scale)<=0:
            raise ValueError('Degenerate DINO bank scale')
        atomic_file(temp/'bank.pt',lambda f:torch.save({'tokens':bank.cpu()},f))
        atomic_json(temp/'result.json',{'paths':paths,'scale':scale,'bank_shape':list(bank.shape),
                    'bank_sha256':digest(temp/'bank.pt'),'wall_seconds':time.perf_counter()-start,
                    'token_layers':[6,12],'native_stride':14,'weights_sha256':EXPECTED})
        publish_stage(dst,temp,owner)
    return (torch.load(dst/'bank.pt',map_location='cpu',weights_only=True)['tokens'].cuda(),
            np.asarray(read(dst/'result.json')['scale'],dtype=np.float32)[:,None,None])


def capture(model,tag,c,plan,phase='development',mode='full'):
    if phase=='development':
        p=plan['tracks'][tag][c]
        paths=p['development']['bank'] if tag=='A' else p['bank']
        rows=dev_records(tag,c,plan)
        if mode=='local':
            rows=[r for r in rows if r['role']!='train']
        bank_phase=tag
    else:
        p=plan['tracks']['A'][c]
        paths=p['full_fit']
        rows=[{'path':n,'replica':-1,'role':phase} for n in p[phase]]
        bank_phase='target'
    owner={'track':tag,'category':c,'phase':phase,'mode':mode,'protocol_sha256':digest(ROOT/'protocol.json'),'weights':EXPECTED}
    if phase!='development':
        owner['finalists_sha256']=digest(ROOT/'finalists.json')
    dst,temp=stage(Path('dino')/phase/tag/c/mode,owner)
    if temp is None:
        return
    start=time.perf_counter()
    bank,scale=reference(model,bank_phase,c,paths,plan,mode)
    cache=mem(temp,'dino',(len(rows),2,28,28),np.float16)
    times=[]
    for i,row in enumerate(rows):
        rgb,_,_=input_pair(row,plan,take_mask=False)
        tick=time.perf_counter()
        raw=score_tokens(tokens(model,rgb,mode),bank)
        times.append(1000*(time.perf_counter()-tick))
        cache[i]=np.clip(raw/scale,0,4)
    cache.flush()
    atomic_json(temp/'result.json',{'records':rows,'wall_seconds':time.perf_counter()-start,
                'processing_ms':float(np.median(times[2:])), 'grid':[28,28],'stride_pixels':14,
                'geometry':'392 whole or four 196 quadrants, token lattice stitched in order'})
    publish_stage(dst,temp,owner)
    print('DINO',tag,c,mode,phase,len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--strict-load-check',action='store_true')
    args=p.parse_args()
    if args.strict_load_check:
        t=loaded()
        print('DINOv2 strict tensor load',sum(x.numel() for x in t.parameters()))
    else:
        with worker('dino-discovery') as check, torch.inference_mode():
            plan=create_plan()
            model=loaded().cuda()
            for tag in ('A','B'):
                for c in plan['tracks'][tag]:
                    check()
                    capture(model,tag,c,plan)
                    if tag=='A':
                        capture(model,tag,c,plan,mode='local')
                    gc.collect()
                    torch.cuda.empty_cache()
