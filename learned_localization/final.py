"""Finalist-only target normalization, captures, and matched live benchmarks."""
import gc
import time
from pathlib import Path

from inspection.service import decode
import numpy as np
from PIL import Image
import torch

from advanced_localization.gpu import frame
from advanced_localization.maps import raster
from baseline import run as pc
from high_resolution_patchcore.evaluate import Runner
from inspection.registry import SOURCE,read
from multicategory.state import atomic_json,digest,inspect_stage
from learned_localization.cache import cache,compressed,embed,extractor,measure,mem
from learned_localization.model import Decoder,INPUTS,make_input
from learned_localization.protocol import CATEGORIES,ROOT,create_plan,now,publish_stage,source,stage,storage,worker
from learned_localization.train import QUANTILES

REF15=Path('outputs/task015')


def make_decoder(s):
    if s['mode']=='dino_score':
        return None
    where=ROOT/'trained'/s['track']/s['published_arm']/'published'
    receipt=inspect_stage(where)
    if receipt is None:
        raise ValueError('Unpublished calibrated decoder')
    model=Decoder(s['mode']).cuda()
    model.load_state_dict(torch.load(where/'decoder.pt',map_location='cpu',weights_only=True),strict=True)
    return model.eval().requires_grad_(False)


def contract(c,phase,alias):
    return {'category':c,'phase':phase,'alias':alias,'finalists_sha256':digest(ROOT/'finalists.json')}


def dino_mode(s):
    return s['dino']['mode'] if s['mode']=='dino_score' else 'full' if s['mode']=='dino_hybrid' else None


def side_for(s):
    return 392 if s['mode']=='dino_score' else 512


def cut(scores,rule):
    return float(np.quantile(scores,.95,method='higher'))


def control_prob(model,s,b,side):
    if s['mode']=='dino_score':
        return raster(b['dino'][s['dino']['layer']],side,0).astype(np.float32)
    return model(make_input({k:torch.from_numpy(np.array(v)[None]) for k,v in b.items()},s['mode'],side)).sigmoid()[0,0].cpu().numpy()


def final_predictions(c,s,phase,plan):
    alias=s['alias']
    info=contract(c,phase,alias)
    destination,temp=stage(Path('predictions')/phase/c/alias,info)
    if temp is None:
        return
    start=time.perf_counter()
    cache_dir=ROOT/'cache'/phase/'A'/c
    rows=read(cache_dir/'result.json')['records']
    names=[r['path'] for r in rows]
    assert names==plan['tracks']['A'][c][phase]
    use_dino=dino_mode(s)
    keys=['dino'] if s['mode']=='dino_score' else list(INPUTS[s['mode']])
    src={k:cache_dir for k in keys}
    if use_dino:
        src['dino']=ROOT/'dino'/phase/'A'/c/use_dino
        assert [r['path'] for r in read(src['dino']/'result.json')['records']]==names
    records={k:np.load(v/(k+'.npy'),mmap_mode='r') for k,v in src.items()}
    side=side_for(s)
    output=None
    if phase=='test':
        storage(len(names)*4*(256**2+side**2))
        output={'common':mem(temp,'common',(len(names),256,256),np.float32),
                'native':mem(temp,'native',(len(names),side,side),np.float32)}
    model=make_decoder(s)
    q=QUANTILES[s['rule']]
    maxima={'common':[],'native':[]}
    with torch.inference_mode():
        for i,n in enumerate(names):
            bag={k:np.asarray(v[i],dtype=np.uint8 if k=='rgb' else np.float32) for k,v in records.items()}
            common=control_prob(model,s,bag,256)
            if 'rgb' in bag:
                rgb=decode(source(n,plan))
                bag['rgb']=np.asarray(Image.fromarray(rgb).resize((512,512),Image.Resampling.BILINEAR)).transpose(2,0,1)
            native=control_prob(model,s,bag,side)
            if not np.isfinite(common).all() or not np.isfinite(native).all():
                raise ValueError('Nonfinite finalist maps')
            for key,v in (('common',common),('native',native)):
                if output:
                    output[key][i]=v
                else:
                    maxima[key].append(float(np.quantile(v,q,method='higher')))
    meta={'paths':names,'utc':now(),'wall_seconds':time.perf_counter()-start,'common_side':256,'native_side':side}
    if output:
        for v in output.values():v.flush()
        meta['cutoff_receipt_sha256']=digest(ROOT/'predictions'/'calibration'/c/alias/'receipt.json')
    else:
        meta.update(maxima=maxima,thresholds={key:cut(v,s['rule']) for key,v in maxima.items()},
                    per_image_quantile=q,between_normal_quantile=.95,strict_greater_than=True)
    atomic_json(temp/'result.json',meta)
    publish_stage(destination,temp,info)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def saved_anchor(c):
    p=REF15/'fit'/f'{c}-512'/'memory-bank.pt'
    info=read(p.parent/'result.json')
    if digest(p)!=info['bank_sha256']:
        raise ValueError('Frozen image bank changed')
    return torch.load(p,map_location='cpu',weights_only=True)['memory_bank'].cuda()


def bank_score(model,rows,bank,need_image):
    model.memory_bank=bank
    scores,loc=model.nearest_neighbors(rows,1)
    image=model.compute_anomaly_score(scores[None],loc[None],rows) if need_image else None
    return scores,image


def bench_models(c,s,plan):
    return extractor(c),saved_anchor(c),make_decoder(s) if s is not None else None


def measure_live(model,anchor,rgb,s,decoder,pc_bank,scale,dino_tuple):
    from learned_localization import dino as alternate
    # Decode is timed outside this function. All stages are device-synchronized.
    before=time.perf_counter()
    x=frame(rgb,512)
    torch.cuda.synchronize()
    t0=time.perf_counter()
    feat=model.feature_extractor(x)
    rows=embed(model,feat)
    torch.cuda.synchronize()
    t1=time.perf_counter()
    scores,classification=bank_score(model,rows,anchor,True)
    guide=None
    mode=None if s is None else s['mode']
    uses_pc=mode is not None and mode!='dino_score' and 'pc' in INPUTS[mode]
    if uses_pc:
        guide=bank_score(model,rows,pc_bank,False)[0]
    torch.cuda.synchronize()
    t2=time.perf_counter()
    features_ms=1000*(t1-t0)
    patch_ms=1000*(t2-t1)
    bag={}
    dino_ms=0.
    if dino_tuple:
        d,b,scl,locality=dino_tuple
        start=time.perf_counter()
        drows=alternate.tokens(d,rgb,locality)
        torch.cuda.synchronize()
        end=time.perf_counter()
        dmap=alternate.score_tokens(drows,b)
        dino_ms=1000*(end-start)
        patch_ms+=1000*(time.perf_counter()-end)
        bag['dino']=np.clip(dmap/scl,0,4).astype(np.float16).astype(np.float32)
    decision_start=time.perf_counter()
    decoder_ms=0.
    if s is None:
        segmentation=model.anomaly_map_generator.compute_anomaly_map(scores.reshape(1,1,64,64),(256,256))[0,0].cpu().numpy()
    else:
        if mode!='dino_score':
            if 'rgb' in INPUTS[mode]:
                bag['rgb']=np.asarray(Image.fromarray(rgb).resize((256,256),Image.Resampling.BILINEAR)).transpose(2,0,1)
            if uses_pc:
                bag['pc']=np.clip(guide.view(1,64,64).cpu().numpy()/scale,0,4).astype(np.float16).astype(np.float32)
            if 'feature' in INPUTS[mode]:
                bag['feature']=torch.cat([compressed(feat['layer1']),compressed(feat['layer2'])],1)[0].cpu().numpy().astype(np.float16).astype(np.float32)
        if mode=='dino_score':
            segmentation=control_prob(decoder,s,bag,256)
        else:
            tensor=make_input({k:torch.from_numpy(np.array(v)[None]) for k,v in bag.items()},mode)
            torch.cuda.synchronize()
            decoding=time.perf_counter()
            segmentation=decoder(tensor).sigmoid()[0,0].cpu().numpy()
            decoder_ms=1000*(time.perf_counter()-decoding)
    score=float(classification.item())
    t3=time.perf_counter()
    return segmentation,score,{'features_ms':features_ms,'dino_features_ms':dino_ms,'patchcore_and_token_search_ms':patch_ms,
               'decoder_forward_ms':decoder_ms,
               'segmentation_ms':1000*(t3-decision_start),'native_forward_with_input_ms':1000*(t3-before)}


def benchmark(c,finalists,plan):
    from learned_localization import dino
    owner=contract(c,'benchmark','matched')
    final,temp=stage(Path('benchmark')/c,owner)
    if temp is None:
        return
    base=plan['tracks']['A'][c]
    paths=base['full_fit'][:4]
    order=[None,*finalists,*reversed(finalists),None]
    for n in paths:
        decode(source(n,plan))
    fitting=ROOT/'banks'/'target'/c
    scale=read(fitting/'result.json')['scale']
    patch_bank=torch.load(fitting/'bank.pt',map_location='cpu',weights_only=True)['memory_bank'].cuda()
    ref_thresholds=read(REF15/'calibration'/f'{c}-512'/'result.json')['thresholds']
    results=[]
    parity=[]
    for index,s in enumerate(order):
        alias=s['alias'] if s else 'patchcore512'
        model,anchor,decoder=bench_models(c,s,plan)
        threshold=(read(ROOT/'predictions'/'calibration'/c/alias/'result.json')['thresholds']['common'] if s else ref_thresholds['common'])
        dino_tuple=None
        mode=dino_mode(s) if s else None
        if mode:
            d=dino.loaded().cuda()
            b,sc=dino.reference(d,'target',c,base['full_fit'],plan,mode)
            dino_tuple=(d,b,sc,mode)
        if index==0:
            diffs=[]
            # Compare shared classifier path against the installed preserved forward.
            ref=read(REF15/'protocol.json')['categories'][c]
            with Runner(c,512,ref) as anchor_runner,torch.inference_mode():
                for p in paths:
                    rgb=decode(SOURCE/'dataset'/p)
                    _,score,_=measure_live(model,anchor,rgb,None,None,patch_bank,scale,None)
                    normal=float(anchor_runner.forward(frame(rgb,512)).pred_score.item())
                    diffs.append(abs(score-normal))
            parity=diffs
            if max(parity)>1e-6:
                raise ValueError('Shared WRN feature extraction changed image anchor')
            torch.cuda.empty_cache()
        measured=[]
        with torch.inference_mode():
            for i in range(20):
                torch.cuda.synchronize()
                t=time.perf_counter()
                rgb=decode(SOURCE/'dataset'/paths[i%4])
                m,z,rec=measure_live(model,anchor,rgb,s,decoder,patch_bank,scale,dino_tuple)
                _=(m>threshold,z>ref_thresholds['image'])
                end=time.perf_counter()
                if i>=8:
                    measured.append({**rec,'path':paths[i%4],'end_to_end_ms':1000*(end-t)})
                if i==7:
                    torch.cuda.reset_peak_memory_stats()
        mem_status={r.split(':')[0]:int(r.split()[1])*1024 for r in Path('/proc/self/status').read_text().splitlines()
                    if r.startswith(('VmRSS:','VmHWM:'))}
        results.append({'alias':alias,'measurements':measured,'cuda_memory':pc.memory(),'process_rss':mem_status})
        del model,anchor,decoder,dino_tuple
        if mode:
            del d,b,sc
        gc.collect()
        torch.cuda.empty_cache()
    atomic_json(temp/'result.json',{'blocks':results,'anchor_parity_max_abs_error':max(parity),
                    'warmups_per_block':8,'measured_frames_per_arm':24,
                    'scope':'Two mirrored blocks per arm, 4 fitting normals, synchronized batch 1 RTX 4050 float32.'})
    publish_stage(final,temp,owner)


def main():
    with worker('final') as check:
        plan=create_plan()
        final=read(ROOT/'finalists.json')
        frozen=digest(ROOT/'finalists.json')
        assert read(ROOT/'training-run.json')['finalists_sha256']==frozen
        assert final['benchmark_code_sha256']==digest(__file__)
        finalists=final['finalists']
        modes={dino_mode(s) for s in finalists}-{None}
        for phase in ('calibration','test'):
            if phase=='test':
                fingerprints={f'{c}/{s["alias"]}':digest(ROOT/'predictions'/'calibration'/c/s['alias']/'receipt.json')
                              for c in CATEGORIES for s in finalists}
                gate=ROOT/'calibration-gate.json'
                if gate.exists():
                    assert read(gate)['calibration_receipts']==fingerprints
                else:
                    assert not (ROOT/'cache'/'test').exists()
                    atomic_json(gate,{'finalists_sha256':frozen,'utc':now(),'calibration_receipts':fingerprints})
            for c in CATEGORIES:
                check()
                cache('A',c,plan,phase)
                if modes:
                    from learned_localization import dino
                    model=dino.loaded().cuda()
                    with torch.inference_mode():
                        for mode in sorted(modes):
                            dino.capture(model,'A',c,plan,phase=phase,mode=mode)
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
                for s in finalists:
                    check()
                    final_predictions(c,s,phase,plan)
                print('SEALED',phase,c,flush=True)
        for c in CATEGORIES:
            check()
            benchmark(c,finalists,plan)
            print('BENCHMARK',c,flush=True)
        atomic_json(ROOT/'final-run.json',{'complete':True,'finalists_sha256':frozen,'utc':now()})


if __name__=='__main__':
    main()
