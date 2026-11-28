"""CUDA-only frozen model service and durable calibration/evaluation samples."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from baseline.data import preprocess,load_mask,matching_mask
from baseline.metrics import normal_threshold
from inspection.registry import SOURCE,TASK
from inspection.service import validate_rgb,decode
from multicategory.state import atomic_file,atomic_json,digest,seal,publish,inspect_stage,Inconsistent
from robustness.transforms import apply_rgb,seed_for
from supersimple.model import deterministic
from supersimple.train import trained_model
from supersimple.metrics import summary
from supersimple.state import ROOT,read,owner,complete,status,resource


class Service:
    def __init__(self,m,c,thresholds=None):
        if not torch.cuda.is_available() or '4050' not in torch.cuda.get_device_name(0):raise RuntimeError('RTX4050 CUDA required; no CPU fallback')
        deterministic();self.module=trained_model(m,c);self.thresholds=thresholds
        self.model_sha256=read(ROOT/'categories'/c/'train/result.json')['model_sha256'];self.category=c
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()

    def predict(self,rgb):
        validate_rgb(rgb)
        if self.module is None or not next(self.module.parameters()).is_cuda:raise RuntimeError('CUDA model unavailable')
        torch.cuda.synchronize();t0=time.perf_counter();cpu=torch.from_numpy(preprocess(Image.fromarray(rgb),256)).unsqueeze(0);t1=time.perf_counter();x=cpu.cuda();torch.cuda.synchronize();t2=time.perf_counter()
        with torch.inference_mode():out=self.module.model(x)
        torch.cuda.synchronize();t3=time.perf_counter()
        if out.pred_score.shape!=(1,) or out.anomaly_map.shape!=(1,1,256,256):raise ValueError('Supersimplenet output shape changed')
        score=float(out.pred_score.cpu().item());amap=out.anomaly_map[0,0].cpu().numpy().copy()
        if not np.isfinite(score) or not np.isfinite(amap).all() or not 0<=score<=1 or np.any(amap<0) or np.any(amap>1):raise FloatingPointError('Invalid sigmoid score/map')
        if self.thresholds:
            decision=score>self.thresholds['image'];mask=amap>self.thresholds['pixel']
        else:decision=None;mask=None
        end=time.perf_counter()
        return {'score':score,'map':amap,'decision':decision,'mask':mask,'timing':{'preprocessing_ms':(t1-t0)*1000,'h2d_ms':(t2-t1)*1000,'model_ms':(t3-t2)*1000,'postprocessing_ms':(end-t3)*1000,'processing_ms':(end-t0)*1000},'memory':{'allocated_bytes':torch.cuda.memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved(),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}}

    def close(self):
        self.module=None;torch.cuda.empty_cache()


def stage_paths(c,s):
    final=ROOT/'categories'/c/s;return final,final.with_name(s+'.staging')


def start_stage(c,s,validator=None):
    final,stage=stage_paths(c,s)
    receipt=inspect_stage(stage)
    if receipt is not None:
        if any(receipt.get(k)!=v for k,v in owner(c,s).items()):raise Inconsistent('Sealedstagedownermismatch')
        if validator is not None:validator(stage)
        publish(stage,final);status(c,s,'COMPLETED');return None
    stage.mkdir(parents=True,exist_ok=True)
    metadata=stage/'owner.json'
    if metadata.exists() and read(metadata)!=owner(c,s):raise Inconsistent('Unowned partial stage')
    atomic_json(metadata,owner(c,s));status(c,s,'RUNNING');return stage


def calibration(m,c):
    if complete(c,'calibration'):validate_calibration(m,c);status(c,'calibration','COMPLETED');return False
    stage=start_stage(c,'calibration',lambda p:validate_calibration(m,c,p))
    if stage is None:validate_calibration(m,c);return False
    service=Service(m,c);names=m['categories'][c]['calibration'];rows=[]
    try:
        for i,name in enumerate(names):
            p=stage/'samples'/f'{i:05d}.json';identity={'path':name,'image_sha256':m['inputs'][str(SOURCE/'dataset'/name)],'model_sha256':service.model_sha256,'owner':owner(c,'calibration')}
            if digest(SOURCE/'dataset'/name)!=identity['image_sha256']:raise Inconsistent('Calibration input changed')
            if p.exists():
                row=read(p)
                validate_calibration_row(row,identity)
            else:
                if digest(SOURCE/'dataset'/name)!=identity['image_sha256']:raise Inconsistent('Calibration input changed')
                resource(True);out=service.predict(decode(SOURCE/'dataset'/name));row={**identity,'score':out['score'],'pixel_max':float(out['map'].max()),'timing':out['timing']};row['payload_sha256']=calibration_hash(row);atomic_json(p,row)
            rows.append(row)
        thresholds={'image':normal_threshold([r['score'] for r in rows],.95),'pixel':normal_threshold([r['pixel_max'] for r in rows],.95)}
        atomic_json(stage/'result.json',{'owner':owner(c,'calibration'),'model_sha256':service.model_sha256,'paths':names,'scores':rows,'thresholds':thresholds,'quantile':.95,'method':'higher','comparison':'>','scope':'Normal calibration only, after final epoch300; no model selection or test access'})
        seal(stage,owner(c,'calibration'));publish(stage,stage_paths(c,'calibration')[0]);status(c,'calibration','COMPLETED');return True
    finally:service.close()


def calibration_hash(row):return hashlib.sha256(json.dumps({k:v for k,v in row.items() if k!='payload_sha256'},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def validate_calibration_row(row,identity):
    if any(row.get(k)!=v for k,v in identity.items()) or not all(np.isfinite(row[k]) and 0<=row[k]<=1 for k in ['score','pixel_max']) or row.get('payload_sha256')!=calibration_hash(row):raise Inconsistent('Calibration sample invalid')


def validate_calibration(m,c,path=None):
    path=Path(path) if path is not None else ROOT/'categories'/c/'calibration';r=read(path/'result.json')
    if r['paths']!=m['categories'][c]['calibration'] or r['model_sha256']!=read(ROOT/'categories'/c/'train/result.json')['model_sha256']:raise Inconsistent('Calibration model/split mismatch')
    for key,field in [('image','score'),('pixel','pixel_max')]:
        if r['thresholds'][key]!=normal_threshold([x[field] for x in r['scores']],.95):raise Inconsistent('Calibration quantile mismatch')
    for i,name in enumerate(r['paths']):
        row=read(path/'samples'/f'{i:05d}.json');identity={'path':name,'image_sha256':m['inputs'][str(SOURCE/'dataset'/name)],'model_sha256':r['model_sha256'],'owner':owner(c,'calibration')};validate_calibration_row(row,identity)
        if row!=r['scores'][i]:raise Inconsistent('Calibration sample/aggregate mismatch')


def sample_payload(meta,score,amap,gt):
    return hashlib.sha256(json.dumps(meta,sort_keys=True,separators=(',',':')).encode()+np.float64(score).tobytes()+amap.tobytes()+gt.tobytes()).hexdigest()


def saved_sample(path,expected):
    with np.load(path,allow_pickle=False) as p:
        meta=json.loads(str(p['metadata']));a=p['map'].copy();g=p['gt'].copy();s=float(p['score']);h=str(p['payload_hash'])
        if meta!=expected or a.shape!=(256,256) or a.dtype!=np.float32 or g.shape!=a.shape or g.dtype!=np.uint8 or not np.isfinite(a).all() or not np.isfinite(s) or not np.isin(g,[0,1]).all() or sample_payload(meta,s,a,g)!=h:raise Inconsistent('Invalid committed evaluation sample')
    return s,a,g


def evaluate(m,c,condition='evaluation'):
    if complete(c,condition):validate_evaluation(m,c,condition);status(c,condition,'COMPLETED');return False
    stage=start_stage(c,condition,lambda p:validate_evaluation(m,c,condition,p))
    if stage is None:validate_evaluation(m,c,condition);return False
    thresholds=read(ROOT/'categories'/c/'calibration/result.json')['thresholds'];service=Service(m,c,thresholds);names=m['categories'][c]['test'];rows=[]
    spec=None
    if condition!='evaluation':spec=next(s for s in read(ROOT.parent/'task012/frozen/manifest.json')['protocol']['conditions'] if s['id']==condition)
    try:
        for i,name in enumerate(names):
            p=stage/'samples'/f'{i:05d}.npz';meta={**owner(c,condition),'path':name,'image_sha256':m['inputs'][str(SOURCE/'dataset'/name)],'model_sha256':service.model_sha256}
            if digest(SOURCE/'dataset'/name)!=meta['image_sha256']:raise Inconsistent('Evaluation source image changed')
            mask=matching_mask(name)
            if mask and digest(SOURCE/'dataset'/mask)!=m['inputs'][str(SOURCE/'dataset'/mask)]:raise Inconsistent('Evaluation annotation changed')
            if p.exists():score,amap,gt=saved_sample(p,meta)
            else:
                resource(True)
                if digest(SOURCE/'dataset'/name)!=meta['image_sha256']:raise Inconsistent('Evaluation source image changed')
                rgb=decode(SOURCE/'dataset'/name)
                if spec:
                    rgb=np.array(Image.fromarray(rgb).resize((256,256),Image.Resampling.BILINEAR));rgb,transform,saturation=apply_rgb(rgb,spec,seed_for(c,condition,name))
                out=service.predict(rgb);score=out['score'];amap=out['map']
                # Annotation is loaded after inference and never passed to Service.
                gt=load_mask(SOURCE/'dataset',name,256)
                atomic_file(p,lambda f:np.savez_compressed(f,metadata=json.dumps(meta,sort_keys=True),score=np.float64(score),map=amap,gt=gt,payload_hash=sample_payload(meta,score,amap,gt)))
            if not np.array_equal(gt,load_mask(SOURCE/'dataset',name,256)):raise Inconsistent('Saved GT differs from original256NN mask')
            rows.append({'path':name,'score':score,'label':int('/good/' not in name),'positive_pixels':int((amap>thresholds['pixel']).sum())})
            if i%25==0:print('EVALUATE',c,condition,i,'/',len(names),flush=True)
        maps=[];masks=[];scores=[]
        resource(False,extra=len(names)*256*256*80)
        for i,name in enumerate(names):
            meta={**owner(c,condition),'path':name,'image_sha256':m['inputs'][str(SOURCE/'dataset'/name)],'model_sha256':service.model_sha256};s,a,g=saved_sample(stage/'samples'/f'{i:05d}.npz',meta);scores.append(s);maps.append(a);masks.append(g)
        result=summary(names,scores,np.stack(maps),np.stack(masks),thresholds)
        atomic_json(stage/'result.json',{'owner':owner(c,condition),'model_sha256':service.model_sha256,'thresholds':thresholds,'paths':names,'rows':rows,'metrics':result,'condition':spec,'scope':'Retrospective historical test set; photometric visibility unverified for synthetic degradation'})
        seal(stage,owner(c,condition));publish(stage,stage_paths(c,condition)[0]);status(c,condition,'COMPLETED');return True
    finally:service.close()


def validate_evaluation(m,c,condition='evaluation',path=None):
    path=Path(path) if path is not None else ROOT/'categories'/c/condition;r=read(path/'result.json');t=read(ROOT/'categories'/c/'calibration/result.json')
    if r['paths']!=m['categories'][c]['test'] or r['thresholds']!=t['thresholds'] or r['model_sha256']!=t['model_sha256'] or len(r['rows'])!=len(r['paths']):raise Inconsistent('Completed evaluation identity mismatch')
    maps=[];masks=[];scores=[]
    resource(False,extra=len(r['paths'])*256*256*80)
    for i,name in enumerate(r['paths']):
        meta={**owner(c,condition),'path':name,'image_sha256':m['inputs'][str(SOURCE/'dataset'/name)],'model_sha256':r['model_sha256']};s,a,g=saved_sample(path/'samples'/f'{i:05d}.npz',meta)
        row=r['rows'][i]
        if s!=row['score'] or row['path']!=name or row['label']!=int('/good/' not in name) or row['positive_pixels']!=int((a>r['thresholds']['pixel']).sum()) or not np.array_equal(g,load_mask(SOURCE/'dataset',name,256)):raise Inconsistent('Evaluation sample summary/GT mismatch')
        scores.append(s);maps.append(a);masks.append(g)
    spec=None if condition=='evaluation' else next(s for s in read(ROOT.parent/'task012/frozen/manifest.json')['protocol']['conditions'] if s['id']==condition)
    if r['condition']!=spec or summary(r['paths'],scores,np.stack(maps),np.stack(masks),r['thresholds'])!=r['metrics']:raise Inconsistent('Saved evaluation metric/condition reconstruction mismatch')
