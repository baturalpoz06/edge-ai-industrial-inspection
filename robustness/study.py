"""One streamed condition, resumable committed samples and exact metric artifacts."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
from inspection.registry import SOURCE
from robustness.reference import Reference
from robustness.transforms import apply_rgb,annotation,seed_for,transport_clean_map
from robustness.metrics import confusion,mask_motion,rank_histogram,rank_metrics,analyze_rows
from robustness.state import read,owner,completed,cleanup_work,resources,check_sources
from multicategory.state import atomic_json,atomic_file,digest,seal,inspect_stage,publish,Inconsistent


def status(root,c,k,value,**more):atomic_json(Path(root)/'status'/c/(k+'.json'),{'status':value,'at_utc':datetime.datetime.now(datetime.UTC).isoformat(),**more})


def selected_indices(m,c):
    if c not in m['protocol']['diagnostics']['categories']:return []
    rows=m['categories'][c]['rows']
    return [next(i for i,r in enumerate(rows) if r['label']==x) for x in [0,1]]


def condition_summary(rows,identity,histograms):
    r=analyze_rows(rows,identity['thresholds']['image'])
    r.update(identity=identity,pixel_perturbed=rank_metrics(histograms['perturbed']),pixel_matched_clean=rank_metrics(histograms['clean']))
    return r


def row_digest(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def validate_row(r,original,identity,spec,c,ref,amap=None):
    if any(r.get(k)!=v for k,v in original.items()):raise Inconsistent('Committed row original-input linkage changed')
    if (r['condition']!=spec['id'] or r['seed']!=seed_for(c,spec['id'],r['path']) or not np.isfinite(r['score'])
            or type(r['decision']) is not bool or r['decision']!=(r['score']>identity['thresholds']['image'])):raise Inconsistent('Row condition/score/threshold mismatch')
    old,gt,score=ref.sample(r['index']);target,valid,g=annotation(gt,spec,original['label'])
    if (r['geometry']!=g or type(r['eligible']) is not bool or r['eligible']!=g['eligible']
            or r['valid_pixels']!=int(valid.sum()) or r['valid_gt_positive']!=int(target[valid].sum())):raise Inconsistent('Row geometry/eligibility/denominator mismatch')
    for key in ['pixel_perturbed','pixel_clean']:
        q=r[key]
        if any(type(q[k]) is not int or q[k]<0 for k in ['tp','fp','fn','tn']):raise Inconsistent('Invalid pixel counts')
        if q['tp']+q['fn']!=r['valid_gt_positive'] or sum(q[k] for k in ['tp','fp','fn','tn'])!=r['valid_pixels']:raise Inconsistent('Per-row confusion denominator mismatch')
        u=q['tp']+q['fp']+q['fn'];d=2*q['tp']+q['fp']+q['fn']
        if q['iou']!=(q['tp']/u if u else None) or q['dice']!=(2*q['tp']/d if d else None):raise Inconsistent('Per-row overlap mismatch')
    base=transport_clean_map(old,spec);t=identity['thresholds']['pixel']
    if r['pixel_clean']!=confusion(target[valid],(base>t)[valid]):raise Inconsistent('Matched clean confusion mismatch')
    if not 0<=r['area']<=65536 or any(not np.isfinite(v) or v<0 for v in r['timing'].values()):raise Inconsistent('Invalid row area/timing')
    if amap is not None:
        if (hashlib.sha256(np.asarray(amap).tobytes()).hexdigest()!=r['map_sha256'] or int((amap>t).sum())!=r['area']
                or r['pixel_perturbed']!=confusion(target[valid],(amap>t)[valid]) or r['motion']!=mask_motion(base>t,amap>t,valid)):raise Inconsistent('Committed map/row mismatch')
    return target,valid,g,base


def validate_stage(path,root,m,c,condition):
    path=Path(path);rows=read(path/'rows.json');info=m['categories'][c];identity=info['identity']
    if len(rows)!=len(info['rows']):raise Inconsistent('Saved row count mismatch')
    if condition=='clean':
        if rows!=info['rows']:raise Inconsistent('Reused clean rows changed')
        if read(path/'result.json')['identity']!=identity:raise Inconsistent('Clean identity changed')
        if read(path/'result.json')['historical_quality']!=info['historical_quality']:raise Inconsistent('Clean reference summary changed')
        return
    spec=next(x for x in m['protocol']['conditions'] if x['id']==condition)
    ref=Reference(c,info['entry'],identity)
    for i,(r,original) in enumerate(zip(rows,info['rows'])):
        validate_row(r,original,identity,spec,c,ref)
        if (r['index']!=i or r['path']!=original['path'] or r['image_sha256']!=original['image_sha256'] or r['label']!=original['label']
                or r['clean_score']!=original['clean_score'] or r['clean_area']!=original['clean_area'] or r['seed']!=seed_for(c,condition,r['path'])
                or r['decision']!=(r['score']>identity['thresholds']['image']) or not np.isfinite(r['score'])):raise Inconsistent('Row identity/threshold/linkage changed')
    hist={}
    for kind in ['perturbed','clean']:
        with np.load(path/(kind+'-ranks.npz'),allow_pickle=False) as raw:hist[kind]={k:raw[k].copy() for k in ['score','positive','negative']}
        if hist[kind]['score'].dtype!=np.float32 or hist[kind]['positive'].dtype!=np.uint32 or hist[kind]['negative'].dtype!=np.uint32:raise Inconsistent('Histogram dtype changed')
        expected=[r for r in rows if r['eligible']]
        metrics=rank_metrics(hist[kind]);positives=sum(r['valid_gt_positive'] for r in expected);total=sum(r['valid_pixels'] for r in expected)
        if metrics['positives']!=positives or metrics['count']!=total:raise Inconsistent('Histogram denominator differs from rows')
        h=hist[kind];above=h['score']>identity['thresholds']['pixel']
        tp=int(h['positive'][above].sum());fp=int(h['negative'][above].sum())
        key='pixel_perturbed' if kind=='perturbed' else 'pixel_clean'
        if tp!=sum(r[key]['tp'] for r in expected) or fp!=sum(r[key]['fp'] for r in expected):raise Inconsistent('Histogram fixed-threshold confusion differs from rows')
    if condition_summary(rows,identity,hist)!=read(path/'result.json'):raise Inconsistent('Saved metrics differ from sufficient statistics')
    for i in selected_indices(m,c):
        with np.load(path/'diagnostics'/f'{i:05d}.npz',allow_pickle=False) as d:
            r=rows[i];a=d['map'];rgb=d['rgb']
            if a.dtype!=np.float32 or a.shape!=(256,256) or not np.isfinite(a).all() or hashlib.sha256(a.tobytes()).hexdigest()!=r['map_sha256'] or hashlib.sha256(rgb.tobytes()).hexdigest()!=r['transform']['output_rgb_sha256'] or int((a>identity['thresholds']['pixel']).sum())!=r['area']:raise Inconsistent('Diagnostic prediction/input mismatch')


def _already_complete(root,m,c,k):
    if completed(root,c,k) is not None:
        validate_stage(Path(root)/'conditions'/c/k,root,m,c,k);cleanup_work(root,c,k);status(root,c,k,'COMPLETED');return True
    stage=Path(root)/'conditions'/c/(k+'.staging');receipt=inspect_stage(stage)
    if receipt is not None:
        if any(receipt.get(x)!=v for x,v in owner(root,c,k).items()):raise Inconsistent('Staged owner mismatch')
        validate_stage(stage,root,m,c,k);publish(stage,stage.with_name(k));cleanup_work(root,c,k);status(root,c,k,'COMPLETED');return True
    return False


def already_complete(root,m,c,k):
    try:return _already_complete(root,m,c,k)
    except BaseException as error:
        value='BLOCKED' if isinstance(error,MemoryError) else 'FAILED'
        status(root,c,k,value,error_type=type(error).__name__,error=str(error))
        atomic_json(Path(root)/'failures'/('verify-'+c+'-'+k+'-'+str(time.time_ns())+'.json'),{
            'type':type(error).__name__,'message':str(error),'scope':'Independent checkpoint verification; sealed artifacts preserved'})
        raise


def clean_reference(root,m,c):
    if already_complete(root,m,c,'clean'):return False
    final=Path(root)/'conditions'/c/'clean';stage=final.with_name('clean.staging');stage.mkdir(parents=True,exist_ok=True)
    info=m['categories'][c]
    atomic_json(stage/'rows.json',info['rows']);atomic_json(stage/'result.json',{'identity':info['identity'],'historical_quality':info['historical_quality'],
        'reference_kind':'Retained native clean predictions and original Task007 full-frame metrics; zero new clean benchmark inference',
        'pixel_fixed_confusion':{k:sum(r['clean_confusion'][k] for r in info['rows']) for k in ['tp','fp','fn','tn']}})
    validate_stage(stage,root,m,c,'clean');seal(stage,{**owner(root,c,'clean'),'reuse':True});publish(stage,final);status(root,c,'clean','COMPLETED');return True


def open_work(root,c,k,n):
    work=Path(root)/'work'/c/k;metadata=owner(root,c,k);work.mkdir(parents=True,exist_ok=True)
    if (work/'owner.json').exists():
        if read(work/'owner.json')!=metadata:raise Inconsistent('Scratch belongs to another experiment')
    else:
        if list(work.iterdir()):raise Inconsistent('Unowned existing scratch')
        atomic_json(work/'owner.json',metadata)
    target=work/'maps.bin';size=n*256*256*4
    if not target.exists():
        def allocate(f):f.truncate(size)
        atomic_file(target,allocate)
    if target.stat().st_size!=size:raise Inconsistent('Scratch map extent changed')
    return work,np.memmap(target,dtype=np.float32,mode='r+',shape=(n,256,256))


def seal_metrics(root,m,c,spec,ref,stage,work,maps,rows):
    n=len(rows);max_pixels=n*256*256;resources(root,additional=max_pixels*24+32*1024**2,metric_pixels=max_pixels)
    predicted=np.empty(max_pixels,np.float32);clean=np.empty(max_pixels,np.float32);labels=np.empty(max_pixels,np.uint8);cursor=0
    for i,row in enumerate(rows):
        a=np.asarray(maps[i])
        if hashlib.sha256(a.tobytes()).hexdigest()!=row['map_sha256'] or int((a>m['categories'][c]['identity']['thresholds']['pixel']).sum())!=row['area']:raise Inconsistent('Committed scratch prediction changed')
        target,valid,g,base=validate_row(row,m['categories'][c]['rows'][i],m['categories'][c]['identity'],spec,c,ref,a)
        if not row['eligible']:continue
        count=int(valid.sum())
        if g!=row['geometry'] or count!=row['valid_pixels']:raise Inconsistent('Transform annotation changed')
        predicted[cursor:cursor+count]=a[valid];clean[cursor:cursor+count]=base[valid];labels[cursor:cursor+count]=target[valid];cursor+=count
    hist={};metrics={}
    for kind,values in [('perturbed',predicted),('clean',clean)]:
        h=rank_histogram(labels[:cursor],values[:cursor]) if cursor else {'score':np.array([],np.float32),'positive':np.array([],np.uint32),'negative':np.array([],np.uint32)}
        atomic_file(stage/(kind+'-ranks.npz'),lambda f,h=h:np.savez_compressed(f,**h));metrics[kind]=rank_metrics(h)
        # Keep only compressed sufficient statistics on disk between passes.
        del h
    del predicted,clean,labels,values
    with np.load(stage/'perturbed-ranks.npz',allow_pickle=False) as r:hist['perturbed']={k:r[k].copy() for k in r.files}
    with np.load(stage/'clean-ranks.npz',allow_pickle=False) as r:hist['clean']={k:r[k].copy() for k in r.files}
    result=condition_summary(rows,m['categories'][c]['identity'],hist)
    atomic_json(stage/'rows.json',rows);atomic_json(stage/'result.json',result)


def _run_condition(root,m,c,spec,service,ref,retry_failed=False):
    k=spec['id']
    if already_complete(root,m,c,k):return False
    statusfile=Path(root)/'status'/c/(k+'.json')
    if statusfile.exists() and read(statusfile)['status'] in ['FAILED','BLOCKED'] and not retry_failed:raise Inconsistent('Prior failed/blocked condition requires diagnosed explicit --retry-failed')
    check_sources(m);info=m['categories'][c];n=len(info['rows'])
    resources(root,additional=n*256*256*24+32*1024**2,need_gpu=True)
    final=Path(root)/'conditions'/c/k;stage=final.with_name(k+'.staging');stage.mkdir(parents=True,exist_ok=True)
    work,maps=open_work(root,c,k,n);status(root,c,k,'RUNNING');started=time.perf_counter();rows=[];new_calls=0
    try:
        for i,original in enumerate(info['rows']):
            record=work/'rows'/f'{i:05d}.json'
            if record.exists():
                commit=read(record);r=commit['row']
                if row_digest(r)!=commit['row_sha256']:raise Inconsistent('Committed row digest mismatch')
                validate_row(r,original,info['identity'],spec,c,ref,np.asarray(maps[i]))
                if r['path']!=original['path'] or r['image_sha256']!=original['image_sha256'] or hashlib.sha256(np.asarray(maps[i]).tobytes()).hexdigest()!=r['map_sha256']:raise Inconsistent('Partial sample identity/hash mismatch')
                rows.append(r);continue
            if i%25==0:resources(root,need_gpu=True)
            image=SOURCE/'dataset'/original['path']
            if digest(image)!=original['image_sha256'] or digest(original['reference_path'])!=original['reference_sha256']:raise Inconsistent('Frozen image/reference changed')
            old,gt,_=ref.sample(i)
            start=time.perf_counter()
            with Image.open(image) as source:rgb=np.array(source.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
            decoded=time.perf_counter();seed=seed_for(c,k,original['path']);perturbed,meta,saturation=apply_rgb(rgb,spec,seed);transformed=time.perf_counter()
            prediction=service.predict(perturbed);new_calls+=1;end=time.perf_counter();amap=prediction['anomaly_map']
            target,valid,geometry=annotation(gt,spec,original['label']);base=transport_clean_map(old,spec);threshold=info['identity']['thresholds']['pixel']
            meta['new_saturation_defect_pixels']=None if spec['kind'] in ['rotation','translation'] else int((saturation&(gt>0)).sum());meta['source_defect_pixels']=int(gt.sum())
            meta['visibility']='Source-annotation conditioned; photometric visibility unverified; clipping alone is not an erasure criterion'
            r={**original,'score':prediction['score'],'decision':bool(prediction['score']>info['identity']['thresholds']['image']),
                'condition':k,'seed':seed,'transform':meta,'geometry':geometry,'eligible':geometry['eligible'],
                'valid_pixels':int(valid.sum()),'valid_gt_positive':int(target[valid].sum()),'area':int((amap>threshold).sum()),
                'pixel_perturbed':confusion(target[valid],(amap>threshold)[valid]),'pixel_clean':confusion(target[valid],(base>threshold)[valid]),
                'motion':mask_motion(base>threshold,amap>threshold,valid),
                'map_sha256':hashlib.sha256(amap.tobytes()).hexdigest(),
                'timing':{**prediction['timing'],'decode_resize_ms':(decoded-start)*1000,'perturbation_ms':(transformed-decoded)*1000,'stress_frame_ms':(end-start)*1000},'memory':prediction['memory']}
            maps[i]=amap;maps.flush()
            with (work/'maps.bin').open('rb') as f:os.fsync(f.fileno())
            if i in selected_indices(m,c):atomic_file(stage/'diagnostics'/f'{i:05d}.npz',lambda f:np.savez_compressed(f,map=amap,rgb=perturbed,gt=target,valid=valid,transported_clean_map=base))
            atomic_json(record,{'row':r,'row_sha256':row_digest(r)});rows.append(r)
        seal_metrics(root,m,c,spec,ref,stage,work,maps,rows)
        validate_stage(stage,root,m,c,k)
        snap=resources(root,need_gpu=True)
        seal(stage,{**owner(root,c,k),'worker_seconds':time.perf_counter()-started,'committed_predictions':n,'new_calls_this_attempt':new_calls,'resource_after':snap})
        publish(stage,final);status(root,c,k,'COMPLETED')
        del maps;maps=None;cleanup_work(root,c,k)
        print('COMPLETED',c,k,n,'new_calls',new_calls,flush=True);return True
    except BaseException:
        if maps is not None:maps.flush();del maps
        raise


def run_condition(root,m,c,spec,service,ref,retry_failed=False):
    try:return _run_condition(root,m,c,spec,service,ref,retry_failed)
    except BaseException as error:
        k=spec['id'];value='BLOCKED' if isinstance(error,MemoryError) else 'FAILED'
        status(root,c,k,value,error_type=type(error).__name__,error=str(error))
        work=Path(root)/'work'/c/k
        atomic_json(Path(root)/'failures'/(c+'-'+k+'-'+str(time.time_ns())+'.json'),{
            'type':type(error).__name__,'message':str(error),'committed_rows':len(list((work/'rows').glob('*.json'))) if work.exists() else 0})
        raise
