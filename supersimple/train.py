"""Seeded normal-only training with epoch commits, optimizer/RNG recovery and final selection."""
import hashlib,json,math,os,random,time
from pathlib import Path
import numpy as np
import torch
from baseline.data import load_image
from inspection.registry import SOURCE
from multicategory.state import atomic_json,atomic_file,digest,seal,publish,inspect_stage,sync_dir,Inconsistent
from supersimple.model import build,deterministic,training_mode,optimizer,loss_components
from supersimple.recovery import legacy_log_epochs,training_logs
from supersimple.state import ROOT,read,owner,complete,status,resource,check_sources


def rng_state():
    n=np.random.get_state()
    return {'python':random.getstate(),'numpy':[n[0],n[1].tolist(),n[2],n[3],n[4]],'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}


def restore_rng(r):
    random.setstate(r['python']);n=r['numpy'];np.random.set_state((n[0],np.asarray(n[1],np.uint32),n[2],n[3],n[4]));torch.set_rng_state(r['torch']);torch.cuda.set_rng_state_all(r['cuda'])


def tensor_hash(values):
    h=hashlib.sha256()
    for k,v in values.items():
        h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def finite_state(state):
    if not isinstance(state,dict) or not state:raise Inconsistent('Empty model state')
    for v in state.values():
        if not isinstance(v,torch.Tensor) or (v.is_floating_point() and not torch.isfinite(v).all()):raise Inconsistent('Malformed/nonfinite model state')
    for prefix in ['adaptor.projection.','segdec.seg_head.','segdec.cls_conv.','segdec.cls_fc.','feature_extractor.']:
        if not any(k.startswith(prefix) for k in state):raise Inconsistent('Missing checkpoint component '+prefix)


def load_payload(path,c,final=False):
    p=torch.load(path,map_location='cpu',weights_only=True)
    required={'schema','owner','epoch','updates','model','optimizer','scheduler','rng','history','initial_probes','initial_backbone_sha256','gradient_max','training_seconds'}
    if not required.issubset(p):raise Inconsistent('Incomplete optimizer/RNG/training checkpoint')
    if p['owner']!=owner(c,'train') or p['schema']!=1:raise Inconsistent('Training checkpoint owner/schema mismatch')
    finite_state(p['model'])
    if p['epoch']!=len(p['history']) or [r['epoch'] for r in p['history']]!=list(range(1,p['epoch']+1)) or p['updates']!=sum(r['updates'] for r in p['history']):raise Inconsistent('Training history/count mismatch')
    if final and p['epoch']!=300:raise Inconsistent('Not final trained epoch300')
    manifest=read(ROOT/'manifest.json');layout=manifest['model_layout'];epoch=p['epoch'];per_epoch=math.ceil(len(manifest['categories'][c]['train'])/manifest['batch_size'])
    if not 1<=epoch<=300 or p['updates']!=epoch*per_epoch or any(h['updates']!=per_epoch or h['cumulative_updates']!=h['epoch']*per_epoch for h in p['history']):raise Inconsistent('Checkpoint update/epoch position mismatch')
    actual_layout={k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in p['model'].items()}
    if actual_layout!=layout['state_layout']:raise Inconsistent('Checkpoint architecture shape/dtype mismatch')
    feature={k.removeprefix('feature_extractor.'):v for k,v in p['model'].items() if k.startswith('feature_extractor.')}
    if p['initial_backbone_sha256']!=layout['frozen_feature_sha256'] or tensor_hash(feature)!=layout['frozen_feature_sha256']:raise Inconsistent('Actual checkpoint backbone tensors changed')
    for key,name in layout['probe_parameters'].items():
        initial=torch.tensor(layout['initial_probes'][key],dtype=torch.float32)
        if key not in p['initial_probes'] or not torch.equal(p['initial_probes'][key],initial) or not np.isfinite(p['gradient_max'].get(key,float('nan'))) or p['gradient_max'][key]<=0 or not torch.any(p['model'][name].flatten()[:len(initial)]!=initial):raise Inconsistent('Checkpoint lacks meaningful component updates')
    opt=p['optimizer'];scheduler=p['scheduler'];lr_factor=.4**(int(epoch>=240)+int(epoch>=270))
    expected_lrs=[1e-4*lr_factor,2e-4*lr_factor]
    if scheduler['last_epoch']!=epoch or scheduler['_step_count']!=epoch+1 or scheduler['gamma']!=.4 or dict(scheduler['milestones'])!={240:1,270:1} or scheduler['base_lrs']!=[1e-4,2e-4] or len(scheduler['_last_lr'])!=2 or any(not math.isclose(actual,expected,rel_tol=1e-12) for actual,expected in zip(scheduler['_last_lr'],expected_lrs)):raise Inconsistent('Scheduler position/configuration mismatch')
    if len(opt['param_groups'])!=2:raise Inconsistent('Optimizer groups mismatch')
    all_ids=[]
    for group,names,lr,wd in zip(opt['param_groups'],layout['optimizer_parameter_names'],[1e-4,2e-4],[.01,1e-5]):
        if len(group['params'])!=len(names) or abs(group['lr']-lr*lr_factor)>1e-15 or group['weight_decay']!=wd or tuple(group['betas'])!=(.9,.999) or group['eps']!=1e-8:raise Inconsistent('Optimizer configuration mismatch')
        for identifier,name in zip(group['params'],names):
            state=opt['state'].get(identifier)
            if state is None or float(state['step'])!=p['updates']:raise Inconsistent('Optimizer update counter mismatch')
            for moment in ['exp_avg','exp_avg_sq']:
                value=state[moment]
                if value.shape!=p['model'][name].shape or not torch.isfinite(value).all() or (moment=='exp_avg_sq' and torch.any(value<0)):raise Inconsistent('Optimizer moment invalid')
            all_ids.append(identifier)
    if len(set(all_ids))!=len(all_ids) or set(opt['state'])!=set(all_ids):raise Inconsistent('Optimizer parameter-state coverage mismatch')
    rng=p['rng']
    if set(rng)!={'python','numpy','torch','cuda'} or not isinstance(rng['torch'],torch.Tensor) or rng['torch'].dtype!=torch.uint8 or rng['torch'].ndim!=1 or not isinstance(rng['cuda'],list) or not rng['cuda'] or any(not isinstance(x,torch.Tensor) or x.dtype!=torch.uint8 or x.ndim!=1 or x.numel()<16 for x in rng['cuda']):raise Inconsistent('Incomplete RNG state')
    try:
        random.Random().setstate(rng['python']);n=rng['numpy'];np.random.RandomState().set_state((n[0],np.asarray(n[1],np.uint32),n[2],n[3],n[4]));torch.Generator().set_state(rng['torch'])
    except (ValueError,TypeError,RuntimeError,IndexError) as error:raise Inconsistent('Malformed RNG state') from error
    if not np.isfinite(p['training_seconds']) or p['training_seconds']<0:raise Inconsistent('Invalid training duration')
    return p


def epoch_receipts(work, c):
    """Verify the complete receipt chain and the identities of retained generations."""
    identity=owner(c,'train');receipts=[];previous=None
    for epoch,path in enumerate(sorted(work.glob('epoch-*.json')),1):
        record=read(path)
        stem=f'epoch-{epoch:04d}'
        if (epoch>300 or path.name!=f'{stem}.json' or record['epoch']!=epoch
                or record['owner']!=identity or record['file']!=f'{stem}.pt'
                or record['parent_sha256']!=previous):
            raise Inconsistent(f'Rolling epoch name/parent/owner mismatch: {path}')
        previous=record['sha256'];receipts.append(record)
        if len(previous)!=64 or any(character not in '0123456789abcdef' for character in previous):
            raise Inconsistent(f'Invalid checkpoint SHA256: {path}')
        checkpoint=work/record['file']
        if checkpoint.exists() and digest(checkpoint)!=previous:
            raise Inconsistent(f'Rolling epoch hash mismatch: {checkpoint}')
    path=work/'checkpoint.json'
    if path.exists():
        pointer=read(path)
        if pointer not in receipts:
            raise Inconsistent(f'Rolling pointer has no matching epoch receipt: {path}')
    if receipts and not (work/receipts[-1]['file']).is_file():
        raise Inconsistent('Latest sealed checkpoint is missing')
    return receipts


def _latest_payload(work, c, receipts):
    if not receipts:
        return None, None
    current=receipts[-1]
    payload=load_payload(work/current['file'],c)
    if payload['epoch']!=current['epoch']:
        raise Inconsistent('Rolling cursor mismatch')
    return payload,current


def _publish_pointer(work, current):
    path=work/'checkpoint.json'
    if current and (not path.exists() or read(path)!=current):
        atomic_json(path,current)


def rolling(work,c,*,publish_pointer=True):
    payload,current=_latest_payload(work,c,epoch_receipts(work,c))
    if publish_pointer:
        _publish_pointer(work,current)
    return payload,current


def recover_training_logs(m, c, *, recover=False, preview=False):
    """Read the latest sealed training state. Recovery requires the runner lock."""
    work=ROOT/'work'/c
    receipts=epoch_receipts(work,c)
    payload,current=_latest_payload(work,c,receipts)
    per_epoch=math.ceil(len(m['categories'][c]['train'])/m['batch_size'])
    evidence=training_logs(ROOT,c,payload['history'] if payload else [],receipts,per_epoch,recover=recover,preview=preview,
                           reserve=lambda extra:resource(False,extra=extra),
                           legacy_epochs=legacy_log_epochs(c,owner(c,'train')['manifest_sha256']))
    if recover:
        _publish_pointer(work,current)
    return payload,current,evidence


def train(m,c):
    if complete(c,'train'):
        validate_training(m,c);status(c,'train','COMPLETED');return False
    final=ROOT/'categories'/c/'train';stage=final.with_name('train.staging')
    if inspect_stage(stage) is not None:
        if any(inspect_stage(stage).get(k)!=v for k,v in owner(c,'train').items()):raise Inconsistent('Stagedtrainingowner mismatch')
        validate_training(m,c,stage);publish(stage,final);status(c,'train','COMPLETED');return False
    check_sources(m);names=m['categories'][c]['train'];batch=m['batch_size'];epochs=m['protocol']['epochs'];work=ROOT/'work'/c
    work.mkdir(parents=True,exist_ok=True)
    if (work/'owner.json').exists() and read(work/'owner.json')!=owner(c,'train'):raise Inconsistent('Unowned training work')
    atomic_json(work/'owner.json',owner(c,'train'));resource(True,extra=len(names)*3*256*256*4+512*1024**2)
    payload,pointer,_=recover_training_logs(m,c,recover=True)
    status(c,'train','RUNNING');started=time.perf_counter();deterministic(training=True)
    for name in names:
        if digest(SOURCE/'dataset'/name)!=m['inputs'][str(SOURCE/'dataset'/name)]:raise Inconsistent('Fitting image changed before cache admission')
    cache=torch.from_numpy(np.stack([load_image(SOURCE/'dataset',n,256) for n in names]))
    module=build().cuda();training_mode(module);opt,scheduler=optimizer(module,epochs)
    prefixes={'adaptor':'adaptor.projection.weight','segmentation':'segdec.seg_head.0.weight','classification_conv':'segdec.cls_conv.0.weight','classification_fc':'segdec.cls_fc.weight'}
    parameters=dict(module.model.named_parameters())
    if payload:
        module.model.load_state_dict(payload['model'],strict=True);opt.load_state_dict(payload['optimizer']);scheduler.load_state_dict(payload['scheduler']);restore_rng(payload['rng'])
        epoch=payload['epoch'];updates=payload['updates'];history=payload['history'];probes=payload['initial_probes'];backbone_hash=payload['initial_backbone_sha256'];grad_max=payload['gradient_max'];elapsed_prior=payload['training_seconds']
        del payload
        print('RESUME TRAIN',c,'epoch',epoch,'updates',updates,flush=True)
    else:
        epoch=0;updates=0;history=[];probes={k:parameters[v].detach().flatten()[:2048].cpu().clone() for k,v in prefixes.items()};backbone_hash=tensor_hash(module.model.feature_extractor.state_dict());grad_max={k:0. for k in prefixes};elapsed_prior=0.
    delta=history[-1]['parameter_probe_max_changes'] if history else {k:0. for k in prefixes}
    torch.cuda.reset_peak_memory_stats();attempt=str(time.time_ns());log=ROOT/'logs'/f'{c}-updates-{attempt}.jsonl';log.parent.mkdir(exist_ok=True)
    try:
        with log.open('xb') as stream:
            sync_dir(log.parent)
            for e in range(epoch,epochs):
                resource(True);tick=time.perf_counter();losses=[];durations=[];synthetic=0;lr_before=[x['lr'] for x in opt.param_groups]
                log_start=stream.tell();epoch_log_hash=hashlib.sha256()
                indices=np.random.Generator(np.random.PCG64(42+e)).permutation(len(names))
                for offset in range(0,len(names),batch):
                    begin=time.perf_counter();x=cache[indices[offset:offset+batch].tolist()].cuda();opt.zero_grad(set_to_none=True)
                    loss,parts,meta=loss_components(module,x);loss.backward()
                    for p in parameters.values():
                        if p.grad is not None and not torch.isfinite(p.grad).all():raise FloatingPointError('Nonfinite training gradient')
                    for k,name in prefixes.items():
                        if parameters[name].grad is not None:grad_max[k]=max(grad_max[k],float(parameters[name].grad.detach().abs().max()))
                    opt.step();torch.cuda.synchronize();updates+=1;duration=time.perf_counter()-begin
                    row={'attempt':attempt,'epoch':e+1,'update':updates,'total':float(loss.detach()),**{k:float(v.detach()) for k,v in parts.items()},**meta,'seconds':duration}
                    encoded=(json.dumps(row,allow_nan=False)+'\n').encode('utf-8')
                    stream.write(encoded);stream.flush();epoch_log_hash.update(encoded);losses.append(row);durations.append(duration);synthetic+=meta['synthetic_anomalous']
                    del x,loss,parts
                os.fsync(stream.fileno())
                epoch_log={'file':log.name,'start':log_start,'end':stream.tell(),'sha256':epoch_log_hash.hexdigest()}
                scheduler.step()
                if not all(torch.isfinite(p).all() for p in parameters.values()):raise FloatingPointError('Nonfinite model parameters after epoch')
                delta={k:float((parameters[name].detach().flatten()[:2048].cpu()-probes[k]).abs().max()) for k,name in prefixes.items()}
                history.append({'epoch':e+1,'updates':len(losses),'cumulative_updates':updates,'loss':{k:float(np.mean([r[k] for r in losses])) for k in ['total','map_focal','map_truncated_l1','score_focal']},'lr_used':lr_before,'lr_next':[g['lr'] for g in opt.param_groups],'synthetic_anomalous':synthetic,'epoch_compute_seconds':time.perf_counter()-tick,'update_seconds_mean':float(np.mean(durations)),'parameter_probe_max_changes':delta,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()})
                state=module.model.state_dict();finite_state(state)
                payload={'schema':1,'owner':owner(c,'train'),'epoch':e+1,'updates':updates,'model':state,'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'rng':rng_state(),'history':history,'initial_probes':probes,'initial_backbone_sha256':backbone_hash,'gradient_max':grad_max,'training_seconds':elapsed_prior+time.perf_counter()-started}
                checkpoint=work/f'epoch-{e+1:04d}.pt';atomic_file(checkpoint,lambda f:torch.save(payload,f));q={'owner':owner(c,'train'),'epoch':e+1,'file':checkpoint.name,'sha256':digest(checkpoint),'parent_sha256':pointer['sha256'] if pointer else None,'log':epoch_log}
                atomic_json(checkpoint.with_suffix('.json'),q);atomic_json(work/'checkpoint.json',q);pointer=q
                # Rolling recovery state is explicitly mutable, not a frozen
                # successful category-stage artifact. Retain two full generations.
                for old in work.glob('epoch-*.pt'):
                    if int(old.stem.split('-')[1])<e:old.unlink()
                print('TRAIN',c,e+1,'/300','updates',updates,'loss',history[-1]['loss']['total'],'seconds',history[-1]['epoch_compute_seconds'],flush=True)
        if tensor_hash(module.model.feature_extractor.state_dict())!=backbone_hash:raise Inconsistent('Frozen backbone changed during fitting')
        if any(v<=0 for v in grad_max.values()) or any(v<=0 for v in delta.values()):raise Inconsistent('Missing meaningful component gradient/update')
        payload={'schema':1,'owner':owner(c,'train'),'epoch':epochs,'updates':updates,'model':module.model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'rng':rng_state(),'history':history,'initial_probes':probes,'initial_backbone_sha256':backbone_hash,'gradient_max':grad_max,'training_seconds':elapsed_prior+time.perf_counter()-started}
        stage.mkdir(parents=True,exist_ok=True)
        atomic_file(stage/'model.pt',lambda f:torch.save(payload,f))
        atomic_json(stage/'result.json',{'owner':owner(c,'train'),'epochs':300,'updates':updates,'expected_updates':epochs*math.ceil(len(names)/batch),'batch_size':batch,'fitting_paths':names,'history':history,'gradient_max':grad_max,'final_parameter_probe_max_changes':delta,'frozen_backbone_sha256':backbone_hash,'backbone_unchanged':True,'model_sha256':digest(stage/'model.pt'),'trainable_parameters':sum(p.numel() for p in module.parameters() if p.requires_grad),'all_parameters':sum(p.numel() for p in module.parameters()),'training_seconds':elapsed_prior+time.perf_counter()-started,'peak_allocated_bytes':max([h['peak_allocated_bytes'] for h in history]+[torch.cuda.max_memory_allocated()]),'peak_reserved_bytes':max([h['peak_reserved_bytes'] for h in history]+[torch.cuda.max_memory_reserved()]),'hardware':{'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,'torch':str(torch.__version__),'precision':'float32 IEEE','cpu_threads':torch.get_num_threads()},'checkpoint_selection':'Final epoch300; no validation/calibration/test selection','training_nondeterminism':'CUDA adaptive-max-pooling backward lacks deterministic kernel; seeded best effort, warn_only=True'})
        p=load_payload(stage/'model.pt',c,final=True)
        if p['updates']!=epochs*math.ceil(len(names)/batch):raise Inconsistent('Final optimizer update count mismatch')
        training_logs(ROOT,c,p['history'],epoch_receipts(work,c),math.ceil(len(names)/batch),
                      legacy_epochs=legacy_log_epochs(c,p['owner']['manifest_sha256']))
        del p;seal(stage,owner(c,'train'));publish(stage,final);status(c,'train','COMPLETED');print('TRAIN COMPLETE',c,updates,flush=True)
        return True
    finally:
        # Drop state_dict/optimizer/gradient aliases before empty_cache, rather
        # than leaving live tensors in this frame until its eventual return.
        if 'payload' in locals() and isinstance(payload,dict):payload.clear()
        if 'state' in locals() and isinstance(state,dict):state.clear()
        parameters.clear();opt.state.clear();p=None;x=None;loss=None;parts=None
        del module,opt,scheduler,cache
        __import__('gc').collect();torch.cuda.empty_cache()


def validate_training(m,c,path=None):
    path=Path(path) if path is not None else ROOT/'categories'/c/'train';r=read(path/'result.json')
    if r['owner']!=owner(c,'train') or r['epochs']!=300 or r['updates']!=300*math.ceil(len(m['categories'][c]['train'])/m['batch_size']) or digest(path/'model.pt')!=r['model_sha256'] or not r['backbone_unchanged']:raise Inconsistent('Completed training record invalid')
    p=load_payload(path/'model.pt',c,final=True)
    if p['updates']!=r['updates'] or p['history']!=r['history']:raise Inconsistent('Training checkpoint/history mismatch')
    if r['fitting_paths']!=m['categories'][c]['train'] or r['batch_size']!=m['batch_size'] or r['frozen_backbone_sha256']!=p['initial_backbone_sha256'] or r['gradient_max']!=p['gradient_max']:raise Inconsistent('Training summary configuration/proof mismatch')
    for k,name in m['model_layout']['probe_parameters'].items():
        actual=float((p['model'][name].flatten()[:len(p['initial_probes'][k])]-p['initial_probes'][k]).abs().max())
        if actual!=r['final_parameter_probe_max_changes'][k]:raise Inconsistent('Training parameter update summary mismatch')
    for key in ['peak_allocated_bytes','peak_reserved_bytes']:
        if r[key]<max(h[key] for h in p['history']):raise Inconsistent('Training peak omits a prior attempt')


def trained_model(m,c):
    if complete(c,'train') is None:raise Inconsistent('Model fitting incomplete')
    p=load_payload(ROOT/'categories'/c/'train/model.pt',c,final=True)
    module=build();module.model.load_state_dict(p['model'],strict=True);del p
    module=module.cuda().eval().requires_grad_(False);return module
