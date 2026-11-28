"""Sequential refbank, normal parity, calibration, test and CUDA timing."""
from contextlib import contextmanager
import functools
import gc
from pathlib import Path
import time

from inspection.service import decode
import numpy as np
from PIL import Image
import torch

from baseline import run as pc
from baseline.data import preprocess
from dashboard.lease import BackendLease
from high_resolution_patchcore.evaluate import Runner
from high_resolution_patchcore.runtime import admission, configure_cuda
from learned_localization.cache import embed, extractor
from multicategory.state import atomic_file, atomic_json, digest
from reference_localization.audit import historical
from reference_localization.fine import (OFFSETS, contrast, coordinates, descriptor, fuse, layer_vectors,
                                        local_match, parameters, retrieve, sparse_reference)
from reference_localization.protocol import (CATEGORIES, DATA, GPU_LIMIT, ROOT, check, finish, freeze, lock,
                                            now, owner, read, source, space, stage)


def rss():
    result = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:', 'VmHWM:')):
            label,val,_ = line.split()
            result[label[:-1]] = int(val)*1024
    return result


@contextmanager
def worker():
    gate = ROOT/'audit/summary'
    with lock(), BackendLease():
        check(gate,owner('historical-summary'))
        t = time.perf_counter()
        prior = sum(read(p)['seconds'] for p in (ROOT/'workers').glob('*/receipt.json'))
        if prior >= GPU_LIMIT:
            raise MemoryError('GPU worker time exhausted')
        configure_cuda()
        info = admission()
        path = ROOT/'workers'/str(time.time_ns())
        atomic_json(path/'started.json',{'utc':now(),'resources':info})
        def bound():
            if prior+time.perf_counter()-t >= GPU_LIMIT:
                raise MemoryError('60 minute cumulative GPU worker budget exhausted')
        success = False
        try:
            yield bound
            success = True
        finally:
            atomic_json(path/'receipt.json',{'success':success,'seconds':time.perf_counter()-t,'utc':now()})


def sync_times(call, times, key):
    torch.cuda.synchronize()
    s = time.perf_counter()
    r = call()
    torch.cuda.synchronize()
    times[key] = 1000*(time.perf_counter()-s)
    return r


def frame(path):
    rgb = decode(path)
    return torch.from_numpy(preprocess(Image.fromarray(rgb),512)).unsqueeze(0).cuda()


def mem(path,key,shape,dtype=np.float32):
    return np.lib.format.open_memmap(path/(key+'.npy'),mode='w+',dtype=dtype,shape=shape)


def clear():
    gc.collect()
    torch.cuda.empty_cache()


class Engine:
    def __init__(self,c,config):
        self.category = c
        self.config = config
        self.model = extractor(c)
        p = historical(15)/'fit'/f'{c}-512'
        claimed = read(p/'result.json')['bank_sha256']
        if digest(p/'memory-bank.pt') != claimed or read(p/'receipt.json')['artifacts']['memory-bank.pt']['sha256'] != claimed:
            raise ValueError('Frozen PatchCore bank mismatch')
        self.model.memory_bank = torch.load(p/'memory-bank.pt',map_location='cpu',weights_only=True)['memory_bank'].cuda()
        self.runner = None
        self.indices = coordinates(128,128,'cuda')

    def separate(self):
        if self.runner is None:
            self.runner = Runner(self.category,512,self.config)
        return self.runner

    def close(self):
        if self.runner is not None:
            self.runner.__exit__(None,None,None)
        self.runner = None
        self.model = None
        self.indices = None
        clear()

    def features(self,x):
        return self.model.feature_extractor(x)

    def shared_base(self,features):
        rows = embed(self.model,features)
        score,loc = self.model.nearest_neighbors(rows,1)
        image = self.model.compute_anomaly_score(score[None],loc[None],rows).reshape(())
        grid = score.reshape(1,1,64,64)
        common = self.model.anomaly_map_generator.compute_anomaly_map(grid,(256,256))[0,0]
        return common,image,grid[0,0]

    def original_base(self,x):
        runner = self.separate()
        output = runner.forward(x)
        return runner.common(output)[0,0],output.pred_score.reshape(()),runner.grid[0,0]

def bank(c,plan,engine,bound):
    identity = owner('normal-reference-bank',c)
    final,temp = stage(Path('reference')/c,identity)
    if temp is None:
        return final
    start = time.perf_counter()
    names = plan['categories'][c]['references']
    space(64*128*128*256*2 + 2*1024**2)
    references = mem(temp,'features',(64,128,128,256),np.float16)
    descriptions = mem(temp,'descriptors',(64,4096))
    zero_vectors = 0
    for i,name in enumerate(names):
        bound()
        vectors = layer_vectors(engine.features(frame(source(name,plan)))['layer1'])
        references[i] = vectors.to(torch.float16).cpu().numpy()
        descriptions[i] = descriptor(vectors).cpu().numpy()
        zero_vectors += int((torch.count_nonzero(vectors,dim=-1)==0).sum())
    references.flush()
    descriptions.flush()
    finish(final,temp,identity,{'paths':names,'shape':list(references.shape),'layout':'NHWC unit vectors',
          'storage_dtype':'float16','matching_dtype':'float32 IEEE','descriptor_shape':list(descriptions.shape),
          'zero_vectors':zero_vectors,'seconds':time.perf_counter()-start})
    print('REFERENCE SEALED',c,flush=True)
    return final


class NormalBank:
    def __init__(self,c,where,plan):
        self.names = read(where/'result.json')['paths']
        if self.names != plan['categories'][c]['references']:
            raise ValueError('Reference paths differ from frozen plan')
        self.values = np.load(where/'features.npy',mmap_mode='r')
        self.desc = torch.from_numpy(np.load(where/'descriptors.npy')).cuda()
        self.input_hashes = plan['inputs']
        self.lex = sorted(range(len(self.names)),key=self.names.__getitem__)

    def load(self,vec,name):
        eligible = [i for i in self.lex if self.input_hashes[self.names[i]]!=self.input_hashes[name]]
        ids,cos = retrieve(descriptor(vec),self.desc,eligible)
        ref = torch.from_numpy(self.values[ids]).cuda()
        return ref,ids,cos


def normal_preflight(c,plan,engine,normals,bound):
    identity = owner('normal-scaling-and-numerics',c)
    final,temp = stage(Path('development')/c,identity)
    if temp is None:
        return read(final/'result.json')
    t = time.perf_counter()
    names = plan['categories'][c]['development']
    if len(names)!=16:
        raise ValueError('Frozen normal development count changed')

    @functools.lru_cache(maxsize=8)
    def raw_reference(i):
        name = normals.names[i]
        return layer_vectors(engine.features(frame(source(name,plan)))['layer1']).cpu()

    arrays = {k:[] for k in ('P','L','D','D32')}
    retrieval = []
    paths = []
    pos = ((0,0),(0,63),(14,27),(64,64),(125,126),(127,127))
    shape = None
    zeros = 0
    for name in names:
        bound()
        x = frame(source(name,plan))
        features = engine.features(x)
        shape = {k:list(f.shape) for k,f in features.items()}
        vec = layer_vectors(features['layer1'])
        shared = engine.shared_base(features)
        original = engine.original_base(x)
        paths.append([float((a-b).abs().max()) for a,b in zip(shared,original,strict=True)])
        p,_,_ = original
        l = contrast(vec)
        ref,ids,cos = normals.load(vec,name)
        d,w = local_match(vec,ref,*engine.indices,trace=True)
        exact_refs = torch.stack([raw_reference(i) for i in ids]).cuda()
        d32,_ = local_match(vec,exact_refs,*engine.indices)
        direct = sparse_reference(vec,exact_refs,pos)
        sparse_error = float((direct-torch.stack([d32[y,x] for y,x in pos])).abs().max())
        zeros += int((torch.count_nonzero(vec,dim=-1)==0).sum())
        for key,v in zip(arrays,(p,l,d,d32),strict=True):
            arrays[key].append(v.cpu().numpy())
        winning = w.cpu().numpy()
        shift_ids = winning%len(OFFSETS)
        near_limit = [j for j,(y,x) in enumerate(OFFSETS) if max(abs(y),abs(x))==2]
        retrieval.append({'path':name,'references':[normals.names[i] for i in ids],
                          'global_cosine':cos,'winner_counts':np.bincount(winning.flatten()//len(OFFSETS),minlength=4).tolist(),
                          'offset_counts':np.bincount(shift_ids.flatten(),minlength=25).tolist(),
                          'search_radius_boundary_fraction':float(np.isin(shift_ids,near_limit).mean()),
                          'sparse_float32_error':sparse_error})
    raw_error = float(np.abs(np.asarray(arrays['D'])-np.asarray(arrays['D32'])).max())
    scaling = parameters({k:np.asarray(arrays[k]) for k in ('P','L','D')})
    b = []
    cs = []
    cs_exact = []
    for p,l,d,d32 in zip(*arrays.values(),strict=True):
        b0,c0 = fuse(torch.from_numpy(p),torch.from_numpy(l),torch.from_numpy(d),scaling)
        _,c32 = fuse(torch.from_numpy(p),torch.from_numpy(l),torch.from_numpy(d32),scaling)
        b.append(b0.numpy())
        cs.append(c0.numpy())
        cs_exact.append(c32.numpy())
    b,cs,cs_exact = np.asarray(b),np.asarray(cs),np.asarray(cs_exact)
    diff = np.abs(cs-cs_exact)
    parity = []
    for i in range(len(cs)):
        rest = np.arange(len(cs))!=i
        t0 = float(np.quantile(cs[rest].max(axis=(1,2)),.95,method='higher'))
        t1 = float(np.quantile(cs_exact[rest].max(axis=(1,2)),.95,method='higher'))
        parity.append(float(((cs[i]>t0)==(cs_exact[i]>t1)).mean()))
    pooled95 = float(np.quantile(cs_exact,.95))
    diagnostic_parity = float(((cs>pooled95)==(cs_exact>pooled95)).mean())
    design = plan['design']
    if max(r['sparse_float32_error'] for r in retrieval)>2e-6 or raw_error>design['raw_parity_max_error'] or diff.max()>design['score_parity_max_error'] or min(min(parity),diagnostic_parity)<design['development_decision_parity_min']:
        raise ArithmeticError(f'Normal numerical preflight failed for {c}: raw={raw_error}, fused={diff.max()}, parity={parity}')
    deltas = {k:v['scale'] for k,v in parameters({'A':np.asarray(arrays['P']),'B':b,'C':cs}).items()}
    result = {'paths':names,'scaling':scaling,'diagnostic_deltas':deltas,'feature_shapes':shape,
              'zero_query_vectors':zeros,'raw_discrepancy_abs_error_max':raw_error,
              'common_C_abs_error_max':float(diff.max()),'common_C_abs_error_p99':float(np.quantile(diff,.99)),
              'leave_one_out_maxima_decision_parity':parity,'fixed_pooled_q95_decision_parity':diagnostic_parity,
              'shared_exact_normal_samples':sum(all(a==0 for a in d) for d in paths),
              'route_errors_p_image_grid':paths,'route':'shared' if all(max(p)==0 for p in paths) else 'separate',
              'reference_retrieval':retrieval,
              'normal_residual_percentiles':{k:np.quantile(v,[0,.5,.9,.95,.99,1]).tolist() for k,v in arrays.items()},
              'seconds':time.perf_counter()-t}
    atomic_file(temp/'normal-development-maxima.npz',lambda fp:np.savez(fp,A=np.asarray(arrays['P']).max(axis=(1,2)),
                                                                      B=b.max(axis=(1,2)),C=cs.max(axis=(1,2))))
    finish(final,temp,identity,result)
    print('NORMAL PREFLIGHT SEALED',c,result['route'],raw_error,flush=True)
    return result


def predict(engine,normals,p,vec,n,scaling,trace=True):
    l = contrast(vec)
    ref,ids,cos = normals.load(vec,n)
    d,w = local_match(vec,ref,*engine.indices,trace=trace)
    b,c = fuse(p,l,d,scaling)
    if not (torch.isfinite(b).all() and torch.isfinite(c).all()):
        raise ValueError('Non-finite finalist score')
    return (b,c,l,d,w),[normals.names[i] for i in ids],cos


def run_split(c,phase,plan,engine,normals,development,bound):
    identity = owner(phase,c)
    final,temp = stage(Path(phase)/c,identity)
    if temp is None:
        return
    t = time.perf_counter()
    case = plan['categories'][c]
    rows = []
    names = case[phase]
    test = phase=='test'
    ref = historical(15)/'evaluation'/f'{c}-512'/'predictions.npz'
    baseline_dir = historical(15)/'calibration'/f'{c}-512'
    a_cuts = read(baseline_dir/'result.json')['thresholds']
    if test:
        gate = read(ROOT/'calibration-gate.json')
        assert gate['calibration_receipts'][c]==digest(ROOT/'calibration'/c/'receipt.json')
        initial = read(ref.with_name('receipt.json'))['artifacts']['predictions.npz']['sha256']
        if digest(ref)!=initial:
            raise ValueError('Historical PatchCore prediction identity changed')
        with np.load(ref,allow_pickle=False) as f:
            if f['paths'].tolist()!=names:
                raise ValueError('Reference path order changed')
            original_image,original_map = f['image'],f['common']
        space(len(names)*660000)
        maps = {key:mem(temp,key,(len(names),side,side),dtype)
                for key,side,dtype in (('B',256,np.float32),('C',256,np.float32),('L',128,np.float32),
                                       ('D',128,np.float32),('winner',128,np.uint8),('raw_A',64,np.float32))}
        image_scores = []
        decisions = []
    scaling = development['scaling']
    for i,n in enumerate(names):
        bound()
        x = frame(source(n,plan))
        f = engine.features(x)
        v = layer_vectors(f['layer1'])
        base_fn = engine.shared_base if development['route']=='shared' else lambda _:engine.original_base(x)
        p,z,grid = base_fn(f)
        (b,c_map,l,d,w),refs,cos = predict(engine,normals,p,v,n,scaling,trace=test)
        if test:
            value = float(z.item())
            pmap = p.cpu().numpy()
            if value!=float(original_image[i]) or not np.array_equal(pmap,original_map[i]):
                raise ValueError(f'Exact saved PatchCore score/map parity failed: {n}')
            image_scores.append(value)
            decisions.append(value>a_cuts['image'])
            for key,a in zip(maps,(b,c_map,l,d,w,grid),strict=True):
                maps[key][i] = a.cpu().numpy()
        rows.append({'path':n,'references':refs,'global_cosine':cos,'maxima':{'B':float(b.max()),'C':float(c_map.max())}})
    result = {'paths':names,'rows':rows,'route':development['route'],'utc':now(),'seconds':time.perf_counter()-t}
    if test:
        for a in maps.values():
            a.flush()
        result.update(image_scores=image_scores,image_decisions=decisions,
                      exact_image_and_common_map_matches=len(names),baseline_file_sha256=initial,
                      calibration_receipt_sha256=digest(ROOT/'calibration'/c/'receipt.json'))
    else:
        result['thresholds'] = {k:float(np.quantile([r['maxima'][k] for r in rows],.95,method='higher')) for k in ('B','C')}
        result['cutoff_rule'] = 'strict greater than higher Q95 of normal maxima'
    finish(final,temp,identity,result)
    print('SEALED',phase,c,flush=True)


def benchmark(c,plan,anchor_config,development,bound):
    identity = owner('matched-benchmark',c)
    final,temp = stage(Path('benchmark')/c,identity)
    if temp is None:
        return
    paths = plan['categories'][c]['benchmark']
    cal = read(ROOT/'calibration'/c/'result.json')['thresholds']
    a = read(historical(15)/'calibration'/f'{c}-512'/'result.json')['thresholds']
    cuts = {'A':a['common'],**cal}
    scaling = development['scaling']
    for p in paths:
        source(p,plan)
    results = []
    for arm in 'ABCCBA':
        bound()
        clear()
        prepare_start = time.perf_counter()
        engine = Engine(c,anchor_config) if arm!='A' else None
        runner = Runner(c,512,anchor_config) if arm=='A' else None
        if engine is not None and development['route']=='separate':
            runner = engine.separate()
        paths_dir = ROOT/'reference'/c
        refs = NormalBank(c,paths_dir,plan) if arm=='C' else None
        torch.cuda.synchronize()
        init = time.perf_counter()-prepare_start
        records = []
        for j in range(35):
            path = paths[j%len(paths)]
            times = {}
            torch.cuda.synchronize()
            start = time.perf_counter()
            rgb = sync_times(lambda:decode(DATA/'dataset'/path),times,'decode_ms')
            data = sync_times(lambda:torch.from_numpy(preprocess(Image.fromarray(rgb),512)).unsqueeze(0),times,'preprocess_ms')
            x = sync_times(lambda:data.cuda(),times,'h2d_ms')
            if runner is not None:
                raw = sync_times(lambda:runner.model.feature_extractor(x),times,'backbone_ms')
                p,z,_ = sync_times(lambda:original_score(runner.model,raw),times,'patchcore_ms')
                del raw
            if arm!='A':
                shared_features = sync_times(lambda:engine.features(x),times,'shared_fine_extraction_ms')
                if development['route']=='shared':
                    times['backbone_ms'] = times.pop('shared_fine_extraction_ms')
                    p,z,_ = sync_times(lambda:engine.shared_base(shared_features),times,'patchcore_ms')
                v,l = sync_times(lambda:fine_contrast(shared_features),times,'contrast_ms')
                if arm=='C':
                    r,_,_ = sync_times(lambda:refs.load(v,path),times,'retrieval_ms')
                    d,_ = sync_times(lambda:local_match(v,r,*engine.indices),times,'local_match_ms')
                else:
                    d = None
                b,cs = sync_times(lambda:fuse(p,l,d,scaling),times,'resize_fusion_ms')
                result = b if arm=='B' else cs
            else:
                result = p
            mask,image_call = sync_times(lambda:(result>cuts[arm],z>a['image']),times,'threshold_ms')
            sync_times(lambda:(mask.cpu().numpy(),float(z.item()),bool(image_call.item())),times,'output_transfer_ms')
            times['end_to_end_ms'] = 1000*(time.perf_counter()-start)
            if j>=10:
                records.append({'path':path,**times})
            else:
                if j==9:
                    torch.cuda.reset_peak_memory_stats()
        results.append({'alias':arm,'measurements':records,'initialization_seconds':init,'cuda_memory':pc.memory(),
                        'rss':rss(),'resident_scope':'Arm-specific modules, bank and buffers only; host VmHWM is process-lifetime.'})
        if engine is not None:
            engine.close()
        else:
            runner.__exit__(None,None,None)
        del refs,runner,engine,x,p,z,data,result
        if arm!='A':
            del shared_features,v,l,b,cs
        if arm=='C':
            del r,d
    finish(final,temp,identity,{'blocks':results,'warmups_per_block':10,'measured_per_block':25,
          'paths':paths,'dtype':'float32 IEEE; stored reference vectors float16',
          'network_namespace':Path('/proc/self/ns/net').readlink().as_posix(),
          'desc':'Matching timing includes reference bank mapping, retrieval, CPU gather and H2D transfer.'})
    print('BENCHMARK SEALED',c,flush=True)


def fine_contrast(features):
    v = layer_vectors(features['layer1'])
    return v,contrast(v)


def original_score(model,features):
    rows = embed(model,features)
    value,locations = model.nearest_neighbors(rows,1)
    image = model.compute_anomaly_score(value[None],locations[None],rows).reshape(())
    grid = value.reshape(1,1,64,64)
    return model.anomaly_map_generator.compute_anomaly_map(grid,(256,256))[0,0],image,grid[0,0]


def main():
    plan = freeze()
    protocol15 = read(historical(15)/'protocol.json')
    with worker() as bound, torch.inference_mode():
        phase = 'calibration'
        for c in CATEGORIES:
            bound()
            engine = Engine(c,protocol15['categories'][c])
            refs = NormalBank(c,bank(c,plan,engine,bound),plan)
            rest = normal_preflight(c,plan,engine,refs,bound)
            run_split(c,phase,plan,engine,refs,rest,bound)
            del refs
            engine.close()
        frozen = {c:digest(ROOT/'calibration'/c/'receipt.json') for c in CATEGORIES}
        gate = ROOT/'calibration-gate.json'
        if gate.exists():
            assert read(gate)['calibration_receipts']==frozen
        else:
            if (ROOT/'test').exists():
                raise ValueError('Test output exists before gate')
            atomic_json(gate,{'utc':now(),'calibration_receipts':frozen,'protocol_sha256':digest(ROOT/'protocol.json'),
                              'scoring_source_sha256':{p:digest(p) for p in ('reference_localization/gpu.py','reference_localization/fine.py')}})
        print('ALL CALIBRATION SEALED',flush=True)
        for c in CATEGORIES:
            bound()
            engine = Engine(c,protocol15['categories'][c])
            refs = NormalBank(c,ROOT/'reference'/c,plan)
            rest = read(ROOT/'development'/c/'result.json')
            run_split(c,'test',plan,engine,refs,rest,bound)
            del refs
            engine.close()
            benchmark(c,plan,protocol15['categories'][c],rest,bound)
        atomic_json(ROOT/'gpu-complete.json',{'utc':now(),'protocol_sha256':digest(ROOT/'protocol.json'),'complete':True})


if __name__=='__main__':
    main()
