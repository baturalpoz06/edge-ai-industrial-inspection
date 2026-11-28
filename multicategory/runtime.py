"""Single GPU stage worker. Fixed installed algorithms; durable per-image evaluation."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['MPLCONFIGDIR']='/tmp/task007-mpl'
os.environ['HF_HUB_OFFLINE']='1'
import argparse
import datetime
import fcntl
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import time
import hashlib
import numpy as np
import torch
from anomalib.models.components.sampling import KCenterGreedy
from anomalib.models.components.stats import MultiVariateGaussian
from baseline import run as pc
from padim_baseline import run as pd
from baseline.data import load_image,load_mask,verify_inputs
from baseline.metrics import binary_metrics,normal_threshold,threshold_metrics
from multicategory.protocol import SOURCE,BOTTLE,numerical_sources,STAGES
from multicategory.state import atomic_json,atomic_file,digest,seal,inspect_stage,publish,capacity,tree_bytes,Inconsistent,bound_stage,durable_mkdir,sync_dir


def read(p):return json.loads(Path(p).read_text())


def snapshot():
    return {'at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'ram_available_bytes':int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024,'gpu_free_total_bytes':list(torch.cuda.mem_get_info()),'nvidia_smi':subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free,temperature.gpu,power.draw,power.limit','--format=csv'],text=True)}


def checked_prediction(model,name,kind):
    x=torch.from_numpy(load_image(SOURCE/'dataset',name,256)).unsqueeze(0).cuda()
    return (pc.prediction if kind=='patchcore' else pd.prediction)(model,x,256)


def fit_gaussian_chunks(embeddings,chunk=256,device='cuda:0'):
    n,c,h,w=embeddings.shape
    if n<2 or c!=100 or not torch.isfinite(embeddings).all():raise ValueError('Invalid normal embedding matrix')
    mean=torch.empty(c,h*w);inverse=torch.empty(h*w,c,c)
    flat=embeddings.reshape(n,c,h*w)
    for start in range(0,h*w,chunk):
        end=min(start+chunk,h*w)
        g=MultiVariateGaussian().to(device)
        with torch.no_grad():g.fit(flat[:,:,start:end].reshape(n,c,1,end-start).to(device))
        if not torch.isfinite(g.mean).all() or not torch.isfinite(g.inv_covariance).all():raise ValueError('Nonfinite Gaussian')
        # Check positive definiteness at every saved location before accepting statistics.
        torch.linalg.cholesky(g.inv_covariance)
        mean[:,start:end]=g.mean.cpu();inverse[start:end]=g.inv_covariance.cpu()
    eig=torch.linalg.eigvalsh(inverse[::256])
    if (eig<=0).any():raise ValueError('Nonpositive inverse eigenvalue')
    return mean,inverse,{'empirical_covariance_rank_upper_bound':min(n-1,c),'regularization':.01001,'sampled_inverse_condition_max':float((eig[:,-1]/eig[:,0]).max()),'condition_sample_stride':256,'cholesky':'all patch inverse covariances passed','location_chunk':chunk}


def reference(exp,stage):
    r=read(exp/stage/'result.json')
    if 'external_model' in r:return Path(r['external_model'])
    return exp/stage/'model.pt'


def load_model(exp,kind,config):
    model=(pc.build_model(SOURCE,config) if kind=='patchcore' else pd.build_model(None,config))
    stage=read(exp/'fit/result.json');path=reference(exp,'fit')
    if digest(path)!=stage['model_sha256']:raise Inconsistent('Checkpoint changed')
    state=torch.load(path,map_location='cpu',weights_only=True)
    state=state.get('state',state)
    if kind=='patchcore':
        bank=state['memory_bank']
        if bank.ndim!=2 or bank.shape[1]!=1536 or bank.shape[0]<9 or not torch.isfinite(bank).all():raise Inconsistent('Invalid memory bank')
        model.memory_bank=bank.cuda()
    else:
        idx,mean,inv=[state[k] for k in ['idx','mean','inv_covariance']]
        if idx.shape!=(100,) or len(idx.unique())!=100 or idx.min()<0 or idx.max()>=1792 or mean.shape!=(100,4096) or inv.shape!=(4096,100,100) or not torch.isfinite(mean).all() or not torch.isfinite(inv).all():raise Inconsistent('Invalid PaDiM statistics')
        model.idx=idx.cuda();model.gaussian.mean=mean.cuda();model.gaussian.inv_covariance=inv.cuda()
    return model.eval().requires_grad_(False)


def preflight(out,exp,entry,manifest,root):
    rows=read(SOURCE/'dataset-validation.json')['files']
    verify_inputs(SOURCE/'dataset',rows,entry['train']+entry['calibration'])
    verify_inputs(SOURCE/'dataset',rows,entry['test'],with_masks=True)
    snap=snapshot();capacity(tree_bytes(root),shutil.disk_usage(root).free,snap['gpu_free_total_bytes'][0])
    atomic_json(out/'result.json',{'snapshot':snap,'counts':{k:len(entry[k]) for k in ['train','calibration','test']},'input_identity':'all selected image/mask SHA256 verified','config':entry['config']})


def fit(out,exp,entry,manifest,root):
    kind=entry['model'];category=entry['category'];config=entry['config']
    if category=='bottle':
        prior=BOTTLE[kind];path=prior/('memory-bank.pt' if kind=='patchcore' else 'statistics.pt')
        info=read(prior/'fit.json');expected=info['memory_bank_sha256' if kind=='patchcore' else 'statistics_sha256']
        if digest(path)!=expected:raise Inconsistent('Original Bottle checkpoint mismatch')
        atomic_json(out/'result.json',{'external_model':str(path.resolve()),'model_sha256':expected,'reuse':True,'original_fit':info,'bytes':path.stat().st_size})
        # Reopen and exercise the real model on an original fitting normal only.
        return
    if (out/'model.pt').exists():
        payload=torch.load(out/'model.pt',map_location='cpu',weights_only=True)
        metadata=payload['metadata'];state=payload['state']
        owner={'manifest_sha256':digest(root/'manifest.json'),'category':category,'model':kind,'config_sha256':entry['config_sha256']}
        if any(metadata.get(k)!=v for k,v in owner.items()) or metadata['tensor_hashes']!={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in state.items()}:raise Inconsistent('Unsealed checkpoint identity changed')
        if (out/'result.json').exists():
            result=read(out/'result.json')
            if result.get('model_sha256')!=digest(out/'model.pt') or any(result.get(k)!=v for k,v in metadata.items()):raise Inconsistent('Unsealed fit result differs from checkpoint metadata')
            return
        atomic_json(out/'result.json',{**metadata,'model_sha256':digest(out/'model.pt'),'bytes':(out/'model.pt').stat().st_size,'recovered_after_checkpoint_write':True});return
    model=(pc.build_model(SOURCE,config) if kind=='patchcore' else pd.build_model(None,config))
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    n=len(entry['train']);model.train();model.feature_extractor.eval()
    with torch.no_grad():
        if kind=='patchcore':
            embeddings=torch.empty(n*1024,1536,device='cuda')
            for i,name in enumerate(entry['train']):
                value=model(torch.from_numpy(load_image(SOURCE/'dataset',name,256)).unsqueeze(0).cuda())
                if value.shape!=(1024,1536) or not torch.isfinite(value).all():raise ValueError('PatchCore embedding invalid')
                embeddings[i*1024:(i+1)*1024]=value;model.embedding_store.clear()
            torch.cuda.synchronize();feature_seconds=time.perf_counter()-start;start_stats=time.perf_counter()
            # Same installed sampler as subsample_embedding, avoiding a second full embedding copy.
            bank=KCenterGreedy(embeddings,sampling_ratio=.01).sample_coreset()
            state={'memory_bank':bank.cpu()};conditioning=None
        else:
            embeddings=torch.empty(n,100,64,64)
            for i,name in enumerate(entry['train']):
                value=model(torch.from_numpy(load_image(SOURCE/'dataset',name,256)).unsqueeze(0).cuda())
                if value.shape!=(1,100,64,64) or not torch.isfinite(value).all():raise ValueError('PaDiM embedding invalid')
                embeddings[i]=value[0].cpu();model.memory_bank.clear()
            torch.cuda.synchronize();feature_seconds=time.perf_counter()-start;start_stats=time.perf_counter()
            mean,inv,conditioning=fit_gaussian_chunks(embeddings)
            state={'idx':model.idx.cpu(),'mean':mean,'inv_covariance':inv}
        torch.cuda.synchronize();stats_seconds=time.perf_counter()-start_stats
    metadata={'reuse':False,'category':category,'model':kind,'config_sha256':entry['config_sha256'],'manifest_sha256':digest(root/'manifest.json'),'tensor_hashes':{k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in state.items()},'shapes':{k:list(v.shape) for k,v in state.items()},'tensor_bytes':sum(v.numel()*v.element_size() for v in state.values()),'conditioning':conditioning,'feature_seconds':feature_seconds,'statistics_seconds':stats_seconds,'memory':pc.memory()}
    atomic_file(out/'model.pt',lambda f:torch.save({'state':state,'metadata':metadata},f))
    saved=torch.load(out/'model.pt',map_location='cpu',weights_only=True)['state']
    for key in state:torch.testing.assert_close(saved[key],state[key],rtol=0,atol=0)
    atomic_json(out/'result.json',{**metadata,'model_sha256':digest(out/'model.pt'),'bytes':(out/'model.pt').stat().st_size})


def calibration(out,exp,entry,manifest,root):
    if entry['category']=='bottle':
        thresholds=read(BOTTLE[entry['model']]/'fit.json')['thresholds']
        atomic_json(out/'result.json',{'thresholds':thresholds,'reuse':True,'paths':entry['calibration']});return
    model=load_model(exp,entry['model'],entry['config']);saved=read(out/'scores.json') if (out/'scores.json').exists() else []
    if [r['path'] for r in saved]!=entry['calibration'][:len(saved)]:raise Inconsistent('Calibration path mismatch')
    for name in entry['calibration'][len(saved):]:
        b=checked_prediction(model,name,entry['model']);saved.append({'path':name,'score':float(b.pred_score.item()),'pixel_max':float(b.anomaly_map.max().item())})
        atomic_json(out/'scores.json',saved)
    scores=[r['score'] for r in saved];maxima=[r['pixel_max'] for r in saved]
    atomic_json(out/'result.json',{'reuse':False,'paths':entry['calibration'],'thresholds':{'image':normal_threshold(scores,.95),'pixel':normal_threshold(maxima,.95),'image_scores':scores,'pixel_maxima':maxima,'rule':'higher .95 normal-only quantile; strict >; pixel on per-image maxima'}})


def payload_hash(path,model_hash,score,amap,mask):
    return hashlib.sha256(path.encode()+model_hash.encode()+np.float64(score).tobytes()+amap.tobytes()+mask.tobytes()).hexdigest()


def sample_read(path,expected_name,model_hash):
    with np.load(path,allow_pickle=False) as r:
        a,m,s=r['map'],r['mask'],float(r['score'])
        if a.shape!=m.shape or a.shape!=(256,256) or a.dtype!=np.float32 or m.dtype!=np.uint8 or not np.isfinite(a).all() or not np.isfinite(s) or not np.isin(m,[0,1]).all() or str(r['path'])!=expected_name or str(r['model_hash'])!=model_hash or str(r['payload_hash'])!=payload_hash(expected_name,model_hash,s,a,m):raise Inconsistent('Saved prediction identity/shape/hash mismatch')
        return a.copy(),m.copy(),s


def arrays(exp,entry,staging=None):
    evaluation=staging if staging is not None else exp/'evaluation'
    if entry['category']=='bottle':
        prior=BOTTLE[entry['model']];r=read(prior/'evaluation.json')
        if digest(prior/'raw-predictions.npz')!=r['raw_sha256']:raise Inconsistent('Bottle raw changed')
        with np.load(prior/'raw-predictions.npz',allow_pickle=False) as raw:
            if raw['paths'].tolist()!=entry['test']:raise Inconsistent('Bottle paths mismatch')
            return tuple(raw[k].copy() for k in ['maps','masks','scores','labels'])
    model_hash=read(exp/'fit/result.json')['model_sha256']
    rows=[sample_read(evaluation/'samples'/f'{i:05}.npz',name,model_hash) for i,name in enumerate(entry['test'])]
    return np.stack([r[0] for r in rows]),np.stack([r[1] for r in rows]),np.array([r[2] for r in rows]),np.array([int('/good/' not in p) for p in entry['test']])


def threshold_report(labels,scores,threshold):
    r=threshold_metrics(labels,scores,threshold);cm=r['confusion_matrix'];tp,fp=cm[1][1],cm[0][1]
    return {**r,'precision':tp/(tp+fp) if tp+fp else None}


def quality(maps,masks,scores,labels,entry,threshold):
    defects={}
    for defect in sorted({p.split('/')[2] for p in entry['test']}-{'good'}):
        idx=[i for i,p in enumerate(entry['test']) if p.split('/')[2] in ['good',defect]]
        defects[defect]={'image':binary_metrics(labels[idx],scores[idx]),'pixel':binary_metrics(masks[idx],maps[idx]),'threshold':threshold_report(labels[idx],scores[idx],threshold)}
    return {'image':binary_metrics(labels,scores),'pixel':binary_metrics(masks,maps),'threshold':threshold_report(labels,scores,threshold),'per_defect_vs_normal':defects,'test_normal':int((labels==0).sum()),'test_anomalous':int(labels.sum()),'calibration_normals':len(entry['calibration'])}


def evaluation(out,exp,entry,manifest,root):
    if entry['category']!='bottle':
        model=load_model(exp,entry['model'],entry['config']);model_hash=read(exp/'fit/result.json')['model_sha256']
        samples=out/'samples';durable_mkdir(samples)
        for i,name in enumerate(entry['test']):
            path=samples/f'{i:05}.npz'
            if path.exists():sample_read(path,name,model_hash);continue
            b=checked_prediction(model,name,entry['model']);score=float(b.pred_score.item());a=b.anomaly_map[0,0].cpu().numpy();mask=load_mask(SOURCE/'dataset',name,256)
            atomic_file(path,lambda f:np.savez_compressed(f,map=a,mask=mask,score=score,path=name,model_hash=model_hash,payload_hash=payload_hash(name,model_hash,score,a,mask)))
        del model;torch.cuda.empty_cache()
    data=arrays(exp,entry,out);threshold=read(exp/'calibration/result.json')['thresholds']['image']
    result=quality(*data,entry,threshold)
    if entry['category']=='bottle':
        prior=read(BOTTLE[entry['model']]/'evaluation.json')
        for key in ['image','pixel']:assert result[key]==prior[key]
        result['quality_reused_from']=str(BOTTLE[entry['model']]/'evaluation.json')
    atomic_json(out/'result.json',result)


def benchmark(out,exp,entry,manifest,root):
    model=load_model(exp,entry['model'],entry['config']);names=entry['test'];thresholds=read(exp/'calibration/result.json')['thresholds']
    before=snapshot()
    # Warm the entire sorted sequence for both models, not just the first file.
    for name in names:load_image(SOURCE/'dataset',name,256)
    x=torch.from_numpy(load_image(SOURCE/'dataset',names[0],256)).unsqueeze(0).cuda()
    for _ in range(10):
        with torch.inference_mode():model(x)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();samples=[]
    for i in range(100):
        torch.cuda.synchronize();start=time.perf_counter();a=load_image(SOURCE/'dataset',names[i%len(names)],256);pre=time.perf_counter()
        x=torch.from_numpy(a).unsqueeze(0).cuda();torch.cuda.synchronize();transfer=time.perf_counter()
        with torch.inference_mode():b=model(x)
        torch.cuda.synchronize();forward=time.perf_counter()
        score=float(b.pred_score.cpu().item());amap=b.anomaly_map[0,0].cpu().numpy()
        if not np.isfinite(score) or not np.isfinite(amap).all():raise ValueError('Nonfinite benchmark output')
        mask=amap>thresholds['pixel'];predicted=score>thresholds['image']
        torch.cuda.synchronize();end=time.perf_counter()
        samples.append(dict(zip(['preprocessing_ms','h2d_ms','model_ms','postprocessing_ms','end_to_end_ms'],[(pre-start)*1000,(transfer-pre)*1000,(forward-transfer)*1000,(end-forward)*1000,(end-start)*1000])))
    summary={key:{'median':float(np.median([r[key] for r in samples])),'p95':float(np.percentile([r[key] for r in samples],95)),'mean':float(np.mean([r[key] for r in samples]))} for key in samples[0]}
    atomic_json(out/'result.json',{'samples':samples,'summary':summary,'throughput_images_per_second':1000/summary['end_to_end_ms']['mean'],'memory':pc.memory(),'before':before,'after':snapshot(),'sequence':names,'warmup':10,'repetitions':100,'batch_size':1,'resolution':[256,256],'precision':'FP32 IEEE, no autocast','cpu_threads':torch.get_num_threads(),'warm_cache':'all sequence images decoded before warmup','throughput_definition':'100 / summed serial end-to-end seconds','benchmark_order':manifest['benchmark_order'][entry['category']],'session':os.environ.get('TASK007_SESSION','manual')})


def validation(out,exp,entry,manifest,root):
    model=load_model(exp,entry['model'],entry['config'])
    checked_prediction(model,entry['train'][0],entry['model'])
    del model;torch.cuda.empty_cache()
    maps,masks,scores,labels=arrays(exp,entry)
    for i,name in enumerate(entry['test']):
        if not np.array_equal(masks[i],load_mask(SOURCE/'dataset',name,256)):raise Inconsistent('Mask spatial alignment mismatch')
    thresholds=read(exp/'calibration/result.json')['thresholds']
    for key,values in [('image','image_scores'),('pixel','pixel_maxima')]:
        if len(thresholds[values])!=len(entry['calibration']) or normal_threshold(thresholds[values],.95)!=thresholds[key]:raise Inconsistent('Calibration mismatch')
    if quality(maps,masks,scores,labels,entry,thresholds['image'])!={k:v for k,v in read(exp/'evaluation/result.json').items() if k!='quality_reused_from'}:raise Inconsistent('Quality mismatch')
    b=read(exp/'benchmark/result.json')
    if len(b['samples'])!=100 or b['sequence']!=entry['test']:raise Inconsistent('Timing sequence mismatch')
    for row in b['samples']:
        if any(not np.isfinite(v) or v<0 for v in row.values()) or abs(sum(v for k,v in row.items() if k!='end_to_end_ms')-row['end_to_end_ms'])>1e-8:raise Inconsistent('Timing sums invalid')
    for key,summary in b['summary'].items():
        a=np.array([r[key] for r in b['samples']])
        if summary!={'median':float(np.median(a)),'p95':float(np.percentile(a,95)),'mean':float(a.mean())}:raise Inconsistent('Timing summary changed')
    if b['throughput_images_per_second']!=1000/b['summary']['end_to_end_ms']['mean']:raise Inconsistent('Throughput mismatch')
    atomic_json(out/'result.json',{'passed':True,'checks':['checkpoint reopened and fit-normal inference','all raw scores/maps finite and sample identities checked','all masks match original nearest-resized masks','all image/pixel/per-defect metrics recomputed','normal-only threshold quantile verified','benchmark samples/sums/distributions verified']})


def finalization(out,exp,entry,manifest,root):
    from PIL import Image
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    maps,masks,scores,labels=arrays(exp,entry);threshold=read(exp/'calibration/result.json')['thresholds']['pixel']
    for defect in sorted({p.split('/')[2] for p in entry['test']}):
        i=next(i for i,p in enumerate(entry['test']) if p.split('/')[2]==defect)
        with Image.open(SOURCE/'dataset'/entry['test'][i]) as img:rgb=np.array(img.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
        fig,axes=plt.subplots(1,4,figsize=(12,3));axes[0].imshow(rgb);axes[1].imshow(masks[i],vmin=0,vmax=1,cmap='gray');axes[2].imshow(maps[i],cmap='inferno',vmin=0,vmax=max(threshold,float(maps[i].max())));axes[3].imshow(rgb);mask=maps[i]>threshold;axes[3].imshow(np.ma.masked_where(~mask,mask),cmap='autumn',alpha=.5,vmin=0,vmax=1)
        for ax,title in zip(axes,['Original','Ground truth','Anomaly heatmap','Thresholded overlay']):ax.set_title(title);ax.axis('off')
        fig.suptitle(f"{entry['model']} | {entry['test'][i]} | score {scores[i]:.4f}");fig.tight_layout();fig.savefig(out/f'{defect}.png',dpi=110);plt.close(fig)
    (out/'ATTRIBUTION.txt').write_text('Images/masks: Copyright 2019 MVTec Software GmbH, Bergmann et al. CVPR 2019/IJCV 2021; CC BY-NC-SA 4.0. Source foersben/mvtec-ad revision c75b39616f84db43677bcc8228caaafaf5096d7f. Resized originals, masks, model overlays. https://creativecommons.org/licenses/by-nc-sa/4.0/\n')
    atomic_json(out/'result.json',{'panels':sorted(p.name for p in out.glob('*.png')),'selection':'first sorted filename per defect including good'})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',default='outputs/task007');parser.add_argument('--category',required=True);parser.add_argument('--model',required=True);parser.add_argument('--stage',required=True);a=parser.parse_args()
    root=Path(a.root);manifest=read(root/'manifest.json');entry=manifest['experiments'][a.category+'/'+a.model];exp=root/'experiments'/a.category/a.model
    with (root/'gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if manifest['numerical_sources']!=numerical_sources():raise Inconsistent('Numerical sources changed after freeze')
        for name,expected in manifest['inputs'].items():
            if digest(Path(name))!=expected:raise Inconsistent('Frozen input changed: '+name)
        verify_category_inputs(entry)
        execute_stages(root,entry,exp,manifest,a.stage)


def verify_category_inputs(entry):
    records=read(SOURCE/'dataset-validation.json')['files']
    verify_inputs(SOURCE/'dataset',records,entry['train']+entry['calibration'])
    verify_inputs(SOURCE/'dataset',records,entry['test'],with_masks=True)


def execute_stages(root,entry,exp,manifest,stage_choice):
    stages=STAGES if stage_choice=='pipeline' else [stage_choice]
    import gc
    for stage in stages:
        final=exp/stage
        if final.exists():
            if bound_stage(final,digest(root/'manifest.json'),entry['category'],entry['model'],stage) is None:raise Inconsistent('Published stage has no receipt')
            continue
        out=exp/(stage+'.staging');durable_mkdir(out)
        if bound_stage(out,digest(root/'manifest.json'),entry['category'],entry['model'],stage) is not None:
            publish(out,final);continue
        if stage in ['benchmark','finalization'] and any(out.iterdir()):
            archived=exp/f'{stage}.incomplete-{time.time_ns()}'
            os.rename(out,archived);sync_dir(exp);durable_mkdir(out)
        atomic_json(exp/'status.json',{'status':'RUNNING','stage':stage,'pid':os.getpid(),'session':os.environ.get('TASK007_SESSION','manual'),'at_utc':datetime.datetime.now(datetime.UTC).isoformat()})
        network=pc.initialize(entry['config']);start=time.perf_counter();before=snapshot()
        try:
            capacity(tree_bytes(root),shutil.disk_usage(root).free,before['gpu_free_total_bytes'][0])
            if before.get('ram_available_bytes',2*1024**3)<1536*1024**2:raise MemoryError('Insufficient available RAM for bounded stage')
            globals()[stage](out,exp,entry,manifest,root)
            seal(out,{'stage':stage,'category':entry['category'],'model':entry['model'],'manifest_sha256':digest(root/'manifest.json'),'seconds':time.perf_counter()-start,'network':network,'before':before,'after':snapshot(),'session':os.environ.get('TASK007_SESSION','manual'),'execution_sources':{str(p):digest(p) for p in Path('multicategory').glob('*.py')},'worker_pid':os.getpid(),'at_utc':datetime.datetime.now(datetime.UTC).isoformat()})
            publish(out,final)
            print('STAGE_COMPLETE',entry['category'],entry['model'],stage,flush=True)
        except BaseException as error:
            atomic_json(exp/f'failure-{stage}-{time.time_ns()}.json',{'type':type(error).__name__,'error':str(error),'memory':pc.memory(),'at_utc':datetime.datetime.now(datetime.UTC).isoformat()});raise
        finally:
            gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
