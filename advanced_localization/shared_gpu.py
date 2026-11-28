"""Parity-gated inference sharing for the 512 image and normalized pixel arms."""
import gc
import time
from pathlib import Path

import numpy as np
import torch

from baseline import run as pc
from high_resolution_patchcore.protocol import REFERENCE
from inspection.registry import read
from inspection.service import decode
from multicategory.state import atomic_json,digest
from robustness.metrics import describe
from advanced_localization.final_gpu import REF15,anchor,apply,bank_file,new_branch,owner
from advanced_localization.gpu import extraction,frame,worker
from advanced_localization.maps import mask
from advanced_localization.protocol import BASE,CATEGORIES,ROOT,commit,source,stage


def scores(model, rows, side, bank):
    reference=model.memory_bank
    model.memory_bank=bank
    try:
        raw,arg=model.nearest_neighbors(rows,n_neighbors=1)
        image=model.compute_anomaly_score(raw[None],arg[None],rows)
    finally:
        model.memory_bank=reference
    return raw.reshape(side,side).cpu().numpy(),float(image.item())


def shared(reference,norm_bank,rgb):
    model=reference.model
    x=frame(rgb,512)
    rows,side,_=extraction(model,x,BASE)
    _,image=scores(model,rows,side,model.memory_bank)
    local,_=scores(model,torch.nn.functional.normalize(rows,dim=1),side,norm_bank)
    return image,local


def setup(category,spec):
    config=spec['configs']['unit_norm']
    assert config=={**BASE,'normalize':True}
    norm=torch.load(bank_file(category,'unit_norm'),map_location='cpu',weights_only=True)['memory_bank'].cuda()
    extras={n:new_branch(category,n,spec['configs'][n]) for n in spec['branches'] if n!='unit_norm'}
    return anchor(category),norm,extras


def run(category,case,spec,manifest):
    alias=spec['alias']
    ident=owner(category,alias,'same-score shared inference')
    final,temp=stage(Path('shared-benchmark')/category/alias,ident)
    if temp is None:
        return
    paths=case['train'][:4]
    images=[decode(source(manifest,p)) for p in paths]
    cut=read(ROOT/'cutoffs'/category/alias/'result.json')['thresholds']['256']
    imagecut=read(REF15/'calibration'/f'{category}-512'/'result.json')['thresholds']['image']
    normal=spec['rule_settings']
    reference,norm,extras=setup(category,spec)
    isolated=new_branch(category,'unit_norm',spec['configs']['unit_norm'])
    error=0.
    masks_equal=True
    with torch.inference_mode():
        for rgb in images:
            i,g=shared(reference,norm,rgb)
            old=reference.raw(rgb)
            oldnorm=isolated.raw(rgb)[0]
            error=max(error,float(np.abs(oldnorm-g).max()),abs(i-old[1]))
            base={n:b.raw(rgb)[0] for n,b in extras.items()}
            original=apply(spec,category,[oldnorm if n=='unit_norm' else base[n] for n in spec['branches']],256,rgb)
            reusable=apply(spec,category,[g if n=='unit_norm' else base[n] for n in spec['branches']],256,rgb)
            masks_equal &= np.array_equal(mask(original,cut,normal),mask(reusable,cut,normal))
    if error>1e-7 or not masks_equal:
        atomic_json(temp/'result.json',{'status':'PARITY_REJECTED','parity_max_abs_error':error,
                    'masks_equal_on_four_fitting_normals':bool(masks_equal),'fitting_normal_paths':paths})
        commit(final,temp,ident)
        return
    del isolated
    gc.collect()
    torch.cuda.empty_cache()
    elapsed=[]
    with torch.inference_mode():
        for i in range(40):
            torch.cuda.synchronize()
            t=time.perf_counter()
            rgb=decode(source_dir/paths[i%4])
            image,a=shared(reference,norm,rgb)
            grids=[a if n=='unit_norm' else extras[n].raw(rgb)[0] for n in spec['branches']]
            decision=mask(apply(spec,category,grids,256,rgb),cut,normal)
            _=image>imagecut,decision
            end=time.perf_counter()
            if i>=8:
                elapsed.append(1000*(end-t))
            if i==7:
                torch.cuda.reset_peak_memory_stats()
    atomic_json(temp/'result.json',{'status':'COMPLETE','fitting_normal_paths':paths,'parity_max_abs_error':error,
                'masks_equal_on_four_fitting_normals':True,'latency_ms':describe(elapsed),'samples_ms':elapsed,
                'cuda_memory':pc.memory(),'scope':'Eight warmups, 32 synchronized batch-1 E2E trials. Same fit frames as the separate-branch benchmark. Separate session.'})
    commit(final,temp,ident)


if __name__=='__main__':
    from inspection.registry import SOURCE
    source_dir=SOURCE/'dataset'
    with worker('shared-benchmark') as check:
        m=read(REFERENCE)
        finalists=read(ROOT/'finalists.json')['finalists']
        assert read(ROOT/'final-run.json')['complete']
        for c in CATEGORIES:
            for s in finalists:
                if 'unit_norm' in s['branches']:
                    check()
                    run(c,m['categories'][c],s,m)
                    print('SHARED TIMING',c,s['alias'],flush=True)
                gc.collect()
                torch.cuda.empty_cache()
