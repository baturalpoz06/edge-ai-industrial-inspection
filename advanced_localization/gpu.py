"""Sequential CUDA fitting and raw score capture with sealed local receipts."""
import argparse
import fcntl
import gc
import os
import time
from contextlib import contextmanager
from pathlib import Path

from inspection.service import decode
import torch
import numpy as np
from PIL import Image
from anomalib.models.components.dimensionality_reduction import SparseRandomProjection

from baseline.data import preprocess
from baseline import run as pc
from dashboard.lease import BackendLease
from high_resolution_patchcore.fit import sampler, seeded
from high_resolution_patchcore.runtime import admission, configure_cuda
from inspection.registry import SOURCE, read
from multicategory.state import atomic_file, atomic_json, digest
from advanced_localization.protocol import (
    BASE, CARDINALITY, CATEGORIES, CONFIGS, GPU_LIMIT, PER_IMAGE, REFERENCE, ROOT, budget,
    commit, freeze, now, source, stage, storage,
)
from advanced_localization.synthetic import defect

TILE_SIDE = 384
TILE_OFFSET = (0,192,384)


def axes(side, count):
    if count>side:
        raise ValueError('Fit lattice must have unique coordinates')
    return ((np.arange(count)+.5)*side/count).astype(int)


def frame(rgb,size):
    return torch.from_numpy(preprocess(Image.fromarray(rgb),size)).unsqueeze(0).cuda()


def slices(x,cfg):
    if not cfg['tile']:
        return [(0,0,x)]
    return [(y,x0,x[...,y:y+TILE_SIDE,x0:x0+TILE_SIDE]) for y in TILE_OFFSET for x0 in TILE_OFFSET]


def weight_grid(side,device):
    axis=torch.arange(side,device=device)
    taper=torch.minimum(axis+1,side-axis).clamp_max(8).float()/8
    return taper[:,None]*taper[None,:]


def extraction(model,x,cfg):
    raw=model.feature_extractor(x)
    layers={layer:model.feature_pooler(feature) if cfg['pool']==3 else feature for layer,feature in raw.items()}
    inner=model.generate_embedding(layers)
    rows=model.reshape_embedding(inner)
    if cfg['normalize']:
        rows=torch.nn.functional.normalize(rows,dim=1)
    return rows,inner.shape[-1],{k:list(v.shape) for k,v in raw.items()}


def fit_rows(model,x,cfg):
    result=[]
    for _,_,tensor in slices(x,cfg):
        rows,side,shapes=extraction(model,tensor,cfg)
        ids=axes(side,8 if cfg['tile'] else 24)
        selector=(ids[:,None]*side+ids).reshape(-1)
        result.append(rows[selector.tolist()])
    return torch.cat(result),shapes


def model_for(category,cfg):
    ref=read(Path('outputs/task015/protocol.json'))['categories'][category]['reference']['config']
    return pc.build_model(SOURCE,{**ref,'layers':[f'layer{i}' for i in cfg['layers']]})


def learn(model,cfg,paths,manifest,k):
    start=time.perf_counter()
    seeded()
    cache=None
    n=len(paths)*PER_IMAGE
    for i,p in enumerate(paths):
        rgb=decode(source(manifest,p))
        rows,shapes=fit_rows(model,frame(rgb,cfg['size']),cfg)
        if rows.shape[0]!=PER_IMAGE or not torch.isfinite(rows).all():
            raise ValueError('Lattice sample is incomplete')
        if cache is None:
            dim=rows.shape[1]
            projected_size=int(SparseRandomProjection._johnson_lindenstrauss_min_dim(n,.9))
            necessary=4*n*(dim+2*projected_size)+512*1024**2
            if torch.cuda.mem_get_info()[0]<necessary+1024**3:
                raise MemoryError(f'Fit allocation guard requires {necessary} bytes plus 1 GiB headroom')
            cache=torch.empty((n,dim),dtype=torch.float32,device='cuda')
        cache[i*PER_IMAGE:(i+1)*PER_IMAGE]=rows
    projector=SparseRandomProjection(eps=.9).fit(cache[:1].expand_as(cache))
    projected=torch.empty((n,projected_size),device='cuda')
    for i in range(0,n,4096):
        projected[i:i+4096]=projector.transform(cache[i:i+4096])
    torch.cuda.synchronize()
    feature_time=time.perf_counter()-start
    index=sampler(projected,k)
    if len(index)!=k or len(set(index))!=k:
        raise ValueError('Invalid k-center selection')
    bank=cache[index].cpu()
    return bank,{'fit_normal_count':len(paths),'fit_lattice_rows':n,'selected_indices':index,
                 'projected_dims':projected_size,'feature_shapes':shapes,
                 'fitting_seconds':time.perf_counter()-start,'feature_and_projection_seconds':feature_time,
                 'fit_cuda_memory':pc.memory()}


class Branch:
    def __init__(self,category,cfg,bank):
        self.cfg=cfg
        self.model=model_for(category,cfg)
        self.model.memory_bank=bank.cuda()

    def raw(self,rgb,measure=False):
        start=time.perf_counter()
        cfg=self.cfg
        x=frame(rgb,cfg['size'])
        model=self.model
        torch.cuda.synchronize() if measure else None
        beginning=time.perf_counter()
        times={'feature_ms':0.,'search_ms':0.,'post_ms':0.}
        grids=[]
        scores=[]
        shapes=None
        for row,col,patch in slices(x,cfg):
            checkpoint=time.perf_counter()
            rows,side,shapes=extraction(model,patch,cfg)
            if measure:
                torch.cuda.synchronize()
            feature_end=time.perf_counter()
            d,location=model.nearest_neighbors(rows,n_neighbors=1)
            if measure:
                torch.cuda.synchronize()
            search_end=time.perf_counter()
            image=model.compute_anomaly_score(d[None],location[None],rows)
            grids.append((row,col,d.reshape(side,side)))
            scores.append(image)
            times['feature_ms']+=1000*(feature_end-checkpoint)
            times['search_ms']+=1000*(search_end-feature_end)
        if cfg['tile']:
            stride=TILE_SIDE//side
            n=cfg['size']//stride
            weights=weight_grid(side,x.device)
            weighted=torch.zeros((n,n),device=x.device)
            total=torch.zeros_like(weighted)
            for y,z,grid in grids:
                section=(slice(y//stride,y//stride+side),slice(z//stride,z//stride+side))
                weighted[section]+=grid*weights
                total[section]+=weights
            if not bool((total>0).all()):
                raise ValueError('Incomplete tiled grid coverage')
            grid=weighted/total
        else:
            grid=grids[0][2]
        score=float(torch.stack(scores).max())
        out=grid.cpu().numpy().copy()
        if not np.isfinite(out).all() or not np.isfinite(score):
            raise ValueError('Nonfinite PatchCore output')
        end=time.perf_counter()
        times['native_ms']=1000*(end-beginning)
        times['decode_excluded_ms']=1000*(end-start)
        return out,score,shapes,times


def identity(phase,category,name,cfg):
    return {'phase':phase,'category':category,'name':name,'config':cfg,
            'protocol_sha256':digest(ROOT/'protocol.json')}


def fit_one(phase,category,name,cfg,paths,manifest):
    owner=identity(phase,category,name,cfg)
    dest,temp=stage(Path('banks')/phase/category/name,owner)
    if temp is not None:
        storage(128*1024**2)
        model=model_for(category,cfg)
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            bank,result=learn(model,cfg,paths,manifest,CARDINALITY[category]*cfg['bank_factor'])
        atomic_file(temp/'bank.pt',lambda f:torch.save({'memory_bank':bank},f))
        restored=torch.load(temp/'bank.pt',map_location='cpu',weights_only=True)['memory_bank']
        assert torch.equal(bank,restored)
        atomic_json(temp/'result.json',{**result,'normal_paths':paths,'shape':list(bank.shape),
                    'bank_bytes':(temp/'bank.pt').stat().st_size,'bank_sha256':digest(temp/'bank.pt')})
        commit(dest,temp,owner)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return torch.load(dest/'bank.pt',map_location='cpu',weights_only=True)['memory_bank']


def development(category,name,cfg,split,manifest):
    owner=identity('dev',category,name,cfg)
    dest,temp=stage(Path('development')/category/name,owner)
    if temp is None:
        return
    started=time.perf_counter()
    with torch.inference_mode():
        bank=fit_one('dev',category,name,cfg,split['development_fit'],manifest)
        branch=Branch(category,cfg,bank)
        output=[]
        rows=[]
        for role in ('calibration','validation'):
            for p in split[role]:
                rgb=decode(source(manifest,p))
                versions=[(rgb,None,{'role':role,'path':p,'replica':-1})]
                if role=='validation':
                    for i in range(2):
                        image,mask,meta=defect(rgb,p,i)
                        common=np.asarray(Image.fromarray(mask).resize((256,256),Image.Resampling.NEAREST)).copy()
                        versions.append((image,common,{'role':'synthetic','path':p,'replica':i,**meta}))
                for image,gt,meta in versions:
                    g,s,shape,t=branch.raw(image,measure=(role=='calibration'))
                    output.append((g,np.zeros((256,256),np.uint8) if gt is None else gt))
                    rows.append({**meta,'image_score':s,'timing':t})
        atomic_file(temp/'scores.npz',lambda f:np.savez(f,grids=np.stack([g for g,_ in output]),
                              gt=np.stack([g for _,g in output])))
        atomic_json(temp/'result.json',{'records':rows,'feature_shapes':shape,
                    'wall_seconds':time.perf_counter()-started,'cuda_memory':pc.memory()})
    commit(dest,temp,owner)


def safe_run(name,c,cfg,split,manifest):
    try:
        budget()
        development(c,name,cfg,split,manifest)
        print('DEV SEALED',c,name,flush=True)
    except (MemoryError,torch.cuda.OutOfMemoryError) as e:
        atomic_json(ROOT/'blocked'/f'dev-{c}-{name}.json',{'reason':str(e),'utc':now(),'config':cfg})
        print('DEV BLOCKED',c,name,str(e),flush=True)
    finally:
        gc.collect()
        torch.cuda.empty_cache()


@contextmanager
def worker(phase):
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'runner.lock').open('a') as lock, BackendLease():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        used=budget()
        configure_cuda()
        resources=admission()
        directory=ROOT/'workers'/f'{time.time_ns()}-{phase}'
        start=time.perf_counter()
        def remaining_check():
            if time.perf_counter()-start>=GPU_LIMIT-used:
                raise MemoryError('Cumulative GPU budget used')
        atomic_json(directory/'started.json',{'utc':now(),'resources':resources,'pid':os.getpid()})
        ok=False
        try:
            yield remaining_check
            ok=True
        finally:
            atomic_json(directory/'receipt.json',{'seconds':time.perf_counter()-start,'success':ok,'utc':now(),
                         'phase':phase})


def discovery():
    with worker('discovery') as check:
        plan,manifest=freeze()
        storage(1024**3)
        for name,cfg in CONFIGS.items():
            for c in CATEGORIES:
                check()
                block=ROOT/'blocked'/f'dev-{c}-{name}.json'
                if not block.exists():
                    safe_run(name,c,cfg,plan['development_splits'][c],manifest)
        atomic_json(ROOT/'discovery-run.json',{'passed':True,'completed_at_utc':now()})


if __name__=='__main__':
    discovery()
