"""Short CUDA pilots, adaptive coverage ablations, and checkpointed refit."""
import argparse
import gc
import time
from collections import Counter
from pathlib import Path

from inspection.service import decode  # offline runtime environment
import numpy as np
import cv2
import torch

from inspection.registry import read
from multicategory.state import atomic_file,atomic_json,digest,inspect_stage
from robustness.metrics import rank_metrics
from learned_localization.model import Decoder,INPUTS,make_input,segmentation_loss
from learned_localization.protocol import CATEGORIES,ROOT,SEED,create_plan,now,publish_stage,stage,worker

QUANTILES={'max':1.,'tail995':.995,'tail98':.98}
PROFILES={}


def arrays(root, keys):
    return {n:np.load(root/(n+'.npy'),mmap_mode='r') for n in keys}


def listed(tag, mode, roles, phase='development'):
    data=[]
    root=ROOT/'cache'/phase/tag
    for directory in sorted(p for p in root.iterdir() if p.is_dir() and (p/'receipt.json').is_file()):
        c=directory.name
        info=read(directory/'result.json')
        keys=[*INPUTS[mode],'gt']
        a=arrays(directory,[k for k in keys if k!='dino'])
        if 'dino' in keys:
            d=ROOT/'dino'/phase/tag/c/'full'
            di=read(d/'result.json')['records']
            assert [(r['path'],r['replica']) for r in di]==[(r['path'],r['replica']) for r in info['records']]
            a.update(arrays(d,['dino']))
        data.extend((c,a,i,r) for i,r in enumerate(info['records']) if r['role'] in roles)
    return data


def fetch(items, mode, rng=None):
    fields=[*INPUTS[mode],'gt']
    result={key:[] for key in fields}
    for _,a,i,_ in items:
        if rng is not None:
            k,flip,bright=int(rng.integers(4)),bool(rng.integers(2)),rng.uniform(.93,1.07)
        for key in fields:
            v=a[key][i]
            if rng is not None:
                v=np.rot90(v,k,axes=(-2,-1))
                if flip: v=v[...,::-1]
                if key=='rgb':
                    v=np.rint(np.clip(v.astype(np.float32)*bright,0,255)).astype(np.uint8)
            result[key].append(v)
    return {k:torch.from_numpy(np.stack(v)) for k,v in result.items()}


def batches(values,n):
    return (values[i:i+n] for i in range(0,len(values),n))


def decision_stats(tp,fp,fn,tn):
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'iou':tp/(tp+fp+fn),
            'dice':2*tp/(2*tp+fp+fn),'recall':tp/(tp+fn),'precision':tp/(tp+fp) if tp+fp else 0.,'fpr':fp/(fp+tn)}


def cuts_per_frame(prob):
    return {k:float(np.quantile(prob,q,method='higher')) for k,q in QUANTILES.items()}


def cut_from_rows(rows,rule):
    return float(np.quantile([r[rule] for r in rows],.95,method='higher'))


def dev_predict(model,mode,data):
    model.eval()
    result=[]
    with torch.inference_mode():
        for subset in batches(data,8):
            buf=fetch(subset,mode)
            a=model(make_input(buf,mode)).sigmoid().cpu().numpy()[:,0]
            gt=buf['gt'].numpy()[:,0].astype(bool)
            result.extend((r[0],x,y) for r,x,y in zip(subset,a,gt,strict=True))
    return result


def validation_regions(c, true, metadata):
    if c in PROFILES:
        return PROFILES[c]
    tag='A' if c in CATEGORIES else 'B'
    folder=ROOT/'cache'/'development'/tag/c
    reference=arrays(folder,('rgb','pc'))
    case={(r['path'],r['replica']):i for i,r in enumerate(read(folder/'result.json')['records'])}
    contrast=[]
    weak=[]
    kernel=np.ones((9,9),np.uint8)
    for m,row in zip(true,metadata,strict=True):
        if not m.any():
            contrast.append(False)
            weak.append(False)
            continue
        i=case[(row['path'],row['replica'])]
        gray=cv2.cvtColor(reference['rgb'][i].transpose(1,2,0),cv2.COLOR_RGB2GRAY)
        ring=cv2.dilate(m.astype(np.uint8),kernel).astype(bool)&~m
        contrast.append(bool(ring.any() and abs(float(gray[m].mean()-gray[ring].mean()))<8))
        pc=np.repeat(np.repeat(reference['pc'][i,0],4,axis=0),4,axis=1)
        weak.append(bool(np.mean(pc[m]<=1)>.75))
    PROFILES[c]={'low_local_mean_contrast':np.asarray(contrast),'weak_patch_response':np.asarray(weak)}
    return PROFILES[c]


def validate(model,mode,devcal,val):
    selected={}
    calibration={}
    for c,score,_ in dev_predict(model,mode,devcal):
        calibration.setdefault(c,[]).append(cuts_per_frame(score))
    val_data=dev_predict(model,mode,val)
    assert set(c for c,_,_ in val_data)<=calibration.keys()
    for c in sorted({c for c,_,_ in val_data}):
        local=[(score,y) for cc,score,y in val_data if c==cc]
        metadata=[v[3] for v in val if v[0]==c]
        true=np.stack([y for _,y in local])
        prob=np.stack([p for p,_ in local])
        ids=np.clip((prob*2048).astype(np.int32),0,2047)
        pos=np.bincount(ids[true],minlength=2048)
        neg=np.bincount(ids[~true],minlength=2048)
        keep=(pos+neg)>0
        rank=rank_metrics({'score':np.arange(2048)[keep].astype(np.float32),'positive':pos[keep],'negative':neg[keep]})
        out={'ranking':rank,'rules':{},'images':len(local)}
        areas=true.sum((1,2))
        types=[r.get('family',r['path'].split('/')[2]) for r in metadata]
        groups={'small':(areas>0)&(areas<=256),'large':areas>1024,
                'weak_synthetic_contrast':np.asarray([
                    r.get('family') in ('tint','scratch') and (r.get('seed',0)//16)%3==0 for r in metadata
                ])&(areas>0)}
        groups.update({f'defect:{k}':np.asarray([t==k for t in types])&(areas>0) for k in set(types)})
        groups.update(validation_regions(c,true,metadata))
        for rule in QUANTILES:
            cut=cut_from_rows(calibration[c],rule)
            p=prob>cut
            v=decision_stats(int((p&true).sum()),int((p&~true).sum()),int((~p&true).sum()),int((~p&~true).sum()))
            small=(true.sum((1,2))>0)&(true.sum((1,2))<=256)
            v['small_recall']=float((p[small]&true[small]).sum()/true[small].sum()) if small.any() else None
            v['strata']={
                key:{'images':int(chosen.sum()),'positive_pixels':int(true[chosen].sum()),
                     'pixel_recall':float((p[chosen]&true[chosen]).sum()/true[chosen].sum())}
                for key,chosen in sorted(groups.items()) if chosen.any()
            }
            v['threshold']=cut
            out['rules'][rule]=v
        selected[c]=out
    macro={}
    for rule in QUANTILES:
        values=[v['rules'][rule] for v in selected.values()]
        macro[rule]={k:float(np.mean([w[k] for w in values])) for k in ('iou','dice','precision','recall','fpr')}
        ss=[w['small_recall'] for w in values if w['small_recall'] is not None]
        macro[rule]['small_recall']=float(np.mean(ss)) if ss else None
    floor=max(v['recall'] for v in macro.values())-.025
    rule=max(macro,key=lambda n:(macro[n]['recall']>=floor,macro[n]['iou'],macro[n]['recall']))
    return {'categories':selected,'macro':macro,'rule':rule,'ranking_macro_ap':float(np.mean([v['ranking']['average_precision'] for v in selected.values()]))}


def performance(v):
    x=v['macro'][v['rule']]
    return x['iou']+.15*x['recall']+.1*v['ranking_macro_ap']


def train_one(tag,name,mode,kind,epochs,check,refit=False):
    out=ROOT/'trained'/tag/name
    owner={'track':tag,'arm':name,'mode':mode,'loss':kind,'epochs':epochs,'refit':refit,'protocol_sha256':digest(ROOT/'protocol.json')}
    final=out/'published'
    if final.exists():
        r=inspect_stage(final)
        if r is None or any(r[k]!=v for k,v in owner.items()):
            raise ValueError('Checkpoint arm ownership changed')
        return read(final/'result.json')
    out.mkdir(parents=True,exist_ok=True)
    train=listed(tag,mode,{'train','val'} if refit else {'train'})
    devcal=[] if refit else listed(tag,mode,{'calibration'})
    valid=[] if refit else listed(tag,mode,{'val'})
    # Aux validation is category-disjoint. Target synthetic validation is source-disjoint.
    if not refit:
        assert not {r[3]['path'] for r in train}&{r[3]['path'] for r in valid+devcal}
        if tag=='B':
            assert not {r[0] for r in train}&{r[0] for r in valid}
    torch.manual_seed(SEED)
    model=Decoder(mode).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=1e-4)
    checkpoints=sorted(out.glob('epoch-*.pt'))
    history=[]
    if checkpoints:
        p=torch.load(checkpoints[-1],map_location='cuda',weights_only=True)
        assert p['owner']==owner
        model.load_state_dict(p['model'])
        opt.load_state_dict(p['opt'])
        history=p['history']
    best=max((performance(v['validation']) for v in history),default=-1.) if not refit else -1.
    best_epoch=max((v['epoch'] for v in history if not refit and performance(v['validation'])==best),default=0)
    for epoch in range(len(history)+1,epochs+1):
        if not refit and name.startswith('expanded') and best_epoch and epoch-best_epoch>=3:
            break
        check()
        start=time.perf_counter()
        rng=np.random.default_rng(SEED+epoch)
        permutation=rng.permutation(len(train))
        model.train()
        torch.cuda.reset_peak_memory_stats()
        losses=[]
        touches=0
        for group in batches(permutation,8):
            bag=[train[i] for i in group]
            buf=fetch(bag,mode,rng=rng)
            x=make_input(buf,mode)
            y=buf['gt'].cuda().float()
            opt.zero_grad(set_to_none=True)
            loss=segmentation_loss(model(x),y,kind)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite decoder loss')
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
            touches+=len(bag)
        torch.cuda.synchronize()
        train_time=time.perf_counter()-start
        validation=None if refit else validate(model,mode,devcal,valid)
        row={'epoch':epoch,'loss':float(np.mean(losses)),'examples':touches,'updates':len(losses),
             'training_seconds':train_time,'wall_seconds':time.perf_counter()-start,'validation':validation,
             'peak_cuda_allocated':torch.cuda.max_memory_allocated(),'peak_cuda_reserved':torch.cuda.max_memory_reserved()}
        history.append(row)
        if not refit and performance(validation)>best:
            best,best_epoch=performance(validation),epoch
        state={'owner':owner,'model':model.state_dict(),'opt':opt.state_dict(),'history':history}
        atomic_file(out/f'epoch-{epoch:03}.pt',lambda f:torch.save(state,f))
        print('TRAIN',tag,name,epoch,'seconds',round(row['wall_seconds'],1),
              '' if refit else {k:round(v,3) for k,v in validation['macro'][validation['rule']].items() if v is not None},flush=True)
    best_epoch=(len(history) if refit else best_epoch)
    saved=torch.load(out/f'epoch-{best_epoch:03}.pt',map_location='cpu',weights_only=True)
    result={'owner':owner,'history':history,'selected_epoch':best_epoch,
             'selected_validation':history[best_epoch-1]['validation'],'training_examples':len(train),
             'training_paths':[{k:r[k] for k in ('path','replica')} for _,_,_,r in train],
             'cuda_updates':sum(v['updates'] for v in history),'trainable_parameters':sum(x.numel() for x in model.parameters()),
             'scope':'Refit uses the fixed selected epoch budget with all 11 auxiliary categories' if refit else 'Development only'}
    p,s=stage(Path('trained')/tag/name/'published',owner)
    atomic_file(s/'decoder.pt',lambda f:torch.save(saved['model'],f))
    result['decoder_sha256']=digest(s/'decoder.pt')
    atomic_json(s/'result.json',result)
    publish_stage(p,s,owner)
    del model,opt
    gc.collect()
    torch.cuda.empty_cache()
    return result


def has_dino(tag,plan):
    return all((ROOT/'dino'/'development'/tag/c/'full'/'receipt.json').is_file() for c in plan['tracks'][tag])


def normal_dino_proxy():
    output={}
    for mode in ('full','local'):
        output[mode]={}
        for c in CATEGORIES:
            loc=ROOT/'dino'/'development'/'A'/c/mode
            if not loc.exists():
                return None
            labels={(r['path'],r['replica']):i for i,r in enumerate(read(ROOT/'cache'/'development'/'A'/c/'result.json')['records'])}
            gt=np.load(ROOT/'cache'/'development'/'A'/c/'gt.npy',mmap_mode='r')
            grids=np.load(loc/'dino.npy',mmap_mode='r')
            records=read(loc/'result.json')['records']
            from advanced_localization.maps import raster
            output[mode][c]={'processing_ms':read(loc/'result.json')['processing_ms'],'layers':{}}
            for k in (0,1):
                maps=[raster(np.asarray(z[k],np.float32),256,0) for z in grids]
                norm=[cuts_per_frame(a) for a,r in zip(maps,records,strict=True) if r['role']=='calibration']
                selected=[(a,gt[labels[(r['path'],r['replica'])],0].astype(bool)) for a,r in zip(maps,records,strict=True) if r['role']=='val']
                scores=np.stack([x for x,_ in selected])
                masks=np.stack([y for _,y in selected])
                proposal={}
                for rule in QUANTILES:
                    cut=cut_from_rows(norm,rule)
                    p=scores>cut
                    proposal[rule]=decision_stats(int((p&masks).sum()),int((p&~masks).sum()),int((~p&masks).sum()),int((~p&~masks).sum()))
                output[mode][c]['layers'][str(k)]=proposal
    choices=[]
    for mode,v in output.items():
        for k in (0,1):
            for rule in QUANTILES:
                macro={j:float(np.mean([c['layers'][str(k)][rule][j] for c in v.values()])) for j in ('iou','recall')}
                delay=float(np.mean([c['processing_ms'] for c in v.values()]))
                choices.append({**macro,'mode':mode,'layer':k,'rule':rule,'processing_ms':delay})
    best=max(choices,key=lambda x:x['iou']+.15*x['recall']-.0003*x['processing_ms'])
    return {'results':output,'choices':choices,'selected':best}


def main():
    with worker('training') as check:
        plan=create_plan()
        all_results={}
        for tag in ('A','B'):
            candidates=[n for n in INPUTS if n!='dino_hybrid' or has_dino(tag,plan)]
            results={}
            for mode in candidates:
                name=f'pilot-{mode}'
                results[name]=train_one(tag,name,mode,'dice',3,check)
            ranked=sorted(candidates,key=lambda n:performance(results[f'pilot-{n}']['selected_validation']),reverse=True)
            adaptive={'expanded_modes':ranked[:2],'losses':['tversky','focal'],
                      'basis':{n:performance(results[n]['selected_validation']) for n in results},
                      'reason':'Expand the two highest pilot scores. Fixed six-epoch maximum and patience two for FN-weighted Tversky and focal.'}
            record=ROOT/f'expansion-{tag}.json'
            if record.exists():
                assert read(record)==adaptive
            else:
                atomic_json(record,adaptive)
            for mode in ranked[:2]:
                for loss in ('tversky','focal'):
                    name=f'expanded-{mode}-{loss}'
                    results[name]=train_one(tag,name,mode,loss,6,check)
            all_results[tag]=results
        dino=normal_dino_proxy()
        if dino: atomic_json(ROOT/'dino-development.json',dino)
        def chosen(results):
            top=max(v['selected_validation']['macro'][v['selected_validation']['rule']]['recall'] for v in results.values())
            return max(results.values(),key=lambda v:(v['selected_validation']['macro'][v['selected_validation']['rule']]['recall']>=top-.075,
                                                      performance(v['selected_validation'])))
        winners=[('normal-learned','A',chosen(all_results['A'])),('transfer','B',chosen(all_results['B']))]
        if has_dino('B',plan) and winners[1][2]['owner']['mode']!='dino_hybrid':
            h=max((v for v in all_results['B'].values() if v['owner']['mode']=='dino_hybrid'),
                    key=lambda v:performance(v['selected_validation']))
            winners.append(('transfer-hybrid','B',h))
        finalists=[]
        for alias,tag,v in winners:
            o=v['owner']
            # Freeze selected recipe before using all auxiliary labels.
            name=o['arm'] if tag=='A' else 'refit-'+alias
            finalists.append({'alias':alias,'track':tag,'mode':o['mode'],'selected_development_arm':o['arm'],
                  'fixed_epochs':v['selected_epoch'],'loss':o['loss'],'published_arm':name,
                  'rule':v['selected_validation']['rule']})
        if dino:
            finalists.append({'alias':'normal-dino','track':'A','mode':'dino_score','dino':dino['selected'],
                               'rule':dino['selected']['rule']})
        selected={'finalists':finalists,'selection_scope':'Target synthetic proxy for A, category-disjoint real auxiliary masks for B.',
                  'maximum_accepted_category_recall_drop':.02,
                  'benchmark_code_sha256':digest('learned_localization/final.py'),
                  'image_policy':'Reuse frozen Task 015 512 image scores, decisions, and cutoff. Pixel predictions ungated.'}
        file=ROOT/'finalists.json'
        if file.exists():
            saved=read(file)
            assert all(saved[k]==v for k,v in selected.items())
        else:
            assert not (ROOT/'cache'/'calibration').exists() and not (ROOT/'cache'/'test').exists()
            atomic_json(file,{**selected,'frozen_utc':now(),'training_source_sha256':digest(__file__),
                             'protocol_sha256':digest(ROOT/'protocol.json')})
        for s in finalists:
            if s['track']=='B':
                train_one('B',s['published_arm'],s['mode'],s['loss'],s['fixed_epochs'],check,refit=True)
        atomic_json(ROOT/'training-run.json',{'complete':True,'utc':now(),'finalists_sha256':digest(file)})


if __name__=='__main__':
    main()
