"""Final bank fitting, sealed normal calibration, matched capture and timing."""
import gc
import time
from pathlib import Path

import numpy as np
import torch

from inspection.service import decode
from inspection.registry import SOURCE,read
from baseline import run as pc
from multicategory.state import atomic_file, atomic_json, digest, inspect_stage
from advanced_localization.gpu import Branch,fit_one,worker
from advanced_localization.maps import calibrate,gray_frame,mask,raster,score_map
from advanced_localization.protocol import BASE,CATEGORIES,ROOT,commit,freeze,now,source,stage,storage

REF15=Path('outputs/task015')


def owner(category,name,kind,config=None):
    return {'category':category,'name':name,'kind':kind,'config':config,
            'finalists_sha256':digest(ROOT/'finalists.json')}


def bank_file(category,name):
    return ROOT/'banks'/'final'/category/name/'bank.pt'


def new_branch(category,name,cfg):
    p=bank_file(category,name)
    if inspect_stage(p.parent) is None:
        raise ValueError('Candidate bank was not published')
    return Branch(category,cfg,torch.load(p,map_location='cpu',weights_only=True)['memory_bank'])


def anchor(category):
    p=REF15/'fit'/f'{category}-512'
    if inspect_stage(p) is None:
        raise ValueError('Task 015 anchor requires published memory bank')
    return Branch(category,BASE,torch.load(p/'memory-bank.pt',map_location='cpu',weights_only=True)['memory_bank'])


def capture(category,name,cfg,paths,manifest,split):
    ident=owner(category,name,split,cfg)
    final,temp=stage(Path('raw')/split/category/name,ident)
    if temp is None:
        return
    started=time.perf_counter()
    storage(64*1024**2)
    with torch.inference_mode():
        branch=new_branch(category,name,cfg)
        records=[branch.raw(decode(source(manifest,p))) for p in paths]
    atomic_file(temp/'scores.npz',lambda f:np.savez(f,paths=np.asarray(paths),grids=np.stack([v[0] for v in records]),
                                                 scores=np.asarray([v[1] for v in records])))
    atomic_json(temp/'result.json',{'paths':paths,'grid':list(records[0][0].shape),
                'feature_shapes':records[0][2],'wall_seconds':time.perf_counter()-started,
                'bank_sha256':digest(bank_file(category,name)),'completed_utc':now()})
    commit(final,temp,ident)
    del branch
    gc.collect()
    torch.cuda.empty_cache()


def stored(category,name,split,paths):
    base=ROOT/'raw'/split/category/name
    with np.load(base/'scores.npz',allow_pickle=False) as d:
        assert d['paths'].tolist()==paths
        return d['grids']


def sides(spec):
    return (256,max(cfg['size'] for cfg in spec['configs'].values()))


def apply(spec,category,grids,side,rgb):
    rule=spec['rule_settings']
    scales=spec['development']['categories'][category]['scales']
    guide=gray_frame(rgb,side) if rule.get('edge') else None
    return score_map(grids,spec['weights'],scales,side,rule,guide)


def calibrate_final(category,spec,paths,manifest):
    label=spec['alias']
    ident=owner(category,label,'cutoffs')
    final,temp=stage(Path('cutoffs')/category/label,ident)
    if temp is None:
        return
    assert all('/train/good/' in p for p in paths)
    grids=[stored(category,n,'calibration',paths) for n in spec['branches']]
    maxima={str(side):[] for side in sides(spec)}
    for i,p in enumerate(paths):
        rgb=decode(source(manifest,p)) if spec['rule_settings'].get('edge') else None
        for side in sides(spec):
            a=apply(spec,category,[g[i] for g in grids],side,rgb)
            maxima[str(side)].append(float(a.max()))
    q=spec['rule_settings']['quantile']
    cuts={side:float(np.quantile(v,q,method='higher')) for side,v in maxima.items()}
    atomic_json(temp/'result.json',{'paths':paths,'maxima':maxima,'thresholds':cuts,'completed_utc':now(),
                                  'strict_greater_than':True,'quantile':q})
    commit(final,temp,ident)


def rss():
    return {line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/self/status').read_text().splitlines()
            if line.startswith(('VmHWM:','VmRSS:'))}


def benchmark(category, specs, manifest, fit_paths):
    ident=owner(category,'matched','benchmark')
    final,temp=stage(Path('benchmark')/category,ident)
    if temp is None:
        return
    # Reversed ordering controls warmup direction; each arm uses the same paths.
    order=[None,*specs,*reversed(specs),None]
    chosen=fit_paths[:4]
    for path in chosen:
        decode(source(manifest,path))
    results=[]
    image_cut=read(REF15/'calibration'/f'{category}-512'/'result.json')['thresholds']['image']
    for spec in order:
        image_model=anchor(category)
        locals_=[] if spec is None else [new_branch(category,n,spec['configs'][n]) for n in spec['branches']]
        cut = (read(REF15/'calibration'/f'{category}-512'/'result.json')['thresholds']['common'] if spec is None else
               read(ROOT/'cutoffs'/category/spec['alias']/'result.json')['thresholds']['256'])
        samples=[]
        with torch.inference_mode():
            for i in range(24):
                torch.cuda.synchronize()
                begin=time.perf_counter()
                rgb=decode(SOURCE/'dataset'/chosen[i%4])
                shared=image_model.raw(rgb,measure=True)
                extra=[b.raw(rgb,measure=True) for b in locals_]
                post=time.perf_counter()
                a=raster(shared[0],256,4) if spec is None else apply(spec,category,[v[0] for v in extra],256,rgb)
                _=(shared[1]>image_cut,a>cut if spec is None else mask(a,cut,spec['rule_settings']))
                end=time.perf_counter()
                if i>=8:
                    parts=[shared,*extra]
                    values={k:sum(v[3][k] for v in parts) for k in ('feature_ms','search_ms','native_ms')}
                    samples.append({**values,'path':chosen[i%4],'post_ms':1000*(end-post),'end_to_end_ms':1000*(end-begin)})
                if i==7:
                    torch.cuda.reset_peak_memory_stats()
        results.append({'alias':'reference512' if spec is None else spec['alias'],'samples':samples,
                         'cuda_memory':pc.memory(),'host_memory':rss()})
        del image_model,locals_
        gc.collect()
        torch.cuda.empty_cache()
    atomic_json(temp/'result.json',{'blocks':results,'fit_paths':chosen,
                'scope':'Batch 1 float32 IEEE, 8 warmups and 16 measured per block, 2 mirrored blocks per arm.'})
    commit(final,temp,ident)


def diagnostics(category,case,manifest):
    ident=owner(category,'weak_scores','diagnostics')
    final,temp=stage(Path('diagnostics')/category,ident)
    if temp is None:
        return
    details=read(REF15/'analysis'/category/'per-image.json')
    pairs=details['paired_vs_256']['512']
    # Only investigated after finalist freeze. Use the largest observed pixel-recall losses.
    losses=sorted((r for r in pairs if r['recall'] is not None),key=lambda r:(r['recall'],r['path']))[:6]
    cut=read(REF15/'calibration'/f'{category}-512'/'result.json')['thresholds']['common']
    runner=anchor(category)
    with torch.inference_mode():
        grids=[runner.raw(decode(source(manifest,row['path'])))[0] for row in losses]
    atomic_file(temp/'grids.npz',lambda f:np.savez(f,paths=np.asarray([v['path'] for v in losses]),grids=np.stack(grids)))
    atomic_json(temp/'result.json',{'rule':'Six worst Task 015 paired pixel recall changes; lexicographic ties',
                                  'paths':[v['path'] for v in losses],'reference_cutoff':cut})
    commit(final,temp,ident)
    del runner
    gc.collect()
    torch.cuda.empty_cache()


def main():
    with worker('final') as check:
        _,manifest=freeze()
        frozen=read(ROOT/'finalists.json')
        assert frozen['state']=='FROZEN_BEFORE_RESERVED_CALIBRATION_AND_TEST'
        assert frozen['development_sha256']==digest(ROOT/'integrated-metrics.json')
        assert frozen['postprocessing_source_sha256']==digest('advanced_localization/maps.py')
        specs=frozen['finalists']
        configs={n:v for s in specs for n,v in s['configs'].items()}
        for c in CATEGORIES:
            case=manifest['categories'][c]
            for n,cfg in configs.items():
                check()
                fit_one('final',c,n,cfg,case['train'],manifest)
                capture(c,n,cfg,case['calibration'],manifest,'calibration')
            for s in specs:
                calibrate_final(c,s,case['calibration'],manifest)
            print('FINAL NORMAL CALIBRATION',c,flush=True)
        gate=ROOT/'calibration-gate.json'
        receipts={f'{c}/{s["alias"]}':digest(ROOT/'cutoffs'/c/s['alias']/'receipt.json') for c in CATEGORIES for s in specs}
        if gate.exists():
            assert read(gate)['cutoff_receipts']==receipts
        else:
            assert not (ROOT/'raw'/'test').exists()
            atomic_json(gate,{'utc':now(),'cutoff_receipts':receipts,'finalists_sha256':digest(ROOT/'finalists.json')})
        for c in CATEGORIES:
            case=manifest['categories'][c]
            for n,cfg in configs.items():
                check()
                capture(c,n,cfg,case['test'],manifest,'test')
            if c in ('bottle','carpet'):
                diagnostics(c,case,manifest)
            print('FINAL TEST SEALED',c,flush=True)
        for c in CATEGORIES:
            check()
            benchmark(c,specs,manifest,manifest['categories'][c]['train'])
            print('FINAL BENCHMARK',c,flush=True)
        atomic_json(ROOT/'final-run.json',{'complete':True,'utc':now()})


if __name__=='__main__':
    main()
