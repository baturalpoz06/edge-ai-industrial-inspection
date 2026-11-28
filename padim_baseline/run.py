"""Task 006B PaDiM: offline fitting and frozen-protocol evaluation."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
import argparse
import datetime
import fcntl
import struct
import hashlib
import importlib.metadata
import json
from pathlib import Path
from inspection.artifacts import research_source_root
import random
import socket
import time
import numpy as np
from PIL import Image
import torch
from torchvision.models import wide_resnet50_2
from anomalib.models.image.padim.torch_model import PadimModel
from baseline.acquire import REVISION
from baseline.configuration import sha256_file, write_json
from padim_baseline.core import validate_splits, checked_gaussian_fit, check_resources, save_statistics, load_statistics
from baseline.data import load_image, load_mask, split_normals, verify_inputs, assert_no_content_leakage
from baseline.metrics import binary_metrics, normal_threshold, threshold_metrics


def initialize(c):
    if importlib.metadata.version('anomalib')!='2.7.0':
        raise RuntimeError('Anomalib version mismatch')
    # Inspect isolated namespace topology as well as a bounded connection probe.
    # This controls direct IP egress, not host interop/Unix-socket relays.
    # /sys may remain mounted for the outer network namespace under unshare.
    # /proc/net and SIOCGIFFLAGS inspect the process's actual network namespace.
    names=[line.split(':')[0].strip() for line in Path('/proc/net/dev').read_text().splitlines()[2:]]
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as control:
        links={name:struct.unpack_from('H',fcntl.ioctl(control.fileno(),0x8913,struct.pack('256s',name.encode())),16)[0] for name in names}
    if set(links)!={'lo'} or any(flags & 1 for flags in links.values()):
        raise RuntimeError('Expected only loopback DOWN in isolated namespace')
    if os.readlink('/proc/self/ns/net')=='net:[4026531840]':
        raise RuntimeError('Outer host namespace was not isolated')
    network={'namespace':os.readlink('/proc/self/ns/net'),'links_flags':links,'ipv4_routes':Path('/proc/net/route').read_text(),'ipv6_routes':Path('/proc/net/ipv6_route').read_text()}
    ipv6=socket.socket(socket.AF_INET6,socket.SOCK_STREAM);ipv6.settimeout(1)
    try:
        ipv6.connect(('2606:4700:4700::1111',443))
    except OSError as error:
        if error.errno not in {101,99}:raise RuntimeError('Unexpected IPv6 probe result') from error
        network['ipv6_probe_errno']=error.errno
    else:raise RuntimeError('IPv6 external connection succeeded')
    finally:ipv6.close()
    probe=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    probe.settimeout(1)
    try:
        probe.connect(('1.1.1.1',443))
    except OSError as e:
        if e.errno!=101:
            raise RuntimeError(f'Expected ENETUNREACH offline namespace, got {e!r}') from e
    else:
        raise RuntimeError('Runtime network isolation absent')
    finally:
        probe.close()
    random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed']);torch.cuda.manual_seed_all(c['seed'])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.fp32_precision='ieee'
    torch.backends.cudnn.conv.fp32_precision='ieee'
    if not torch.cuda.is_available() or '4050' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Required RTX 4050 unavailable')
    network['ipv4_probe_errno']=101
    return network


SOURCE=research_source_root()  # Historical research store; see inspection.artifacts.
CONFIG=Path('padim_baseline/config.json')


def source_hashes():
    paths=list(Path('padim_baseline').glob('*.py'))+[CONFIG]+list(Path('baseline').glob('*.py'))
    package=Path(importlib.metadata.distribution('anomalib').locate_file('anomalib'))
    paths += [package/p for p in ['models/image/padim/torch_model.py','models/image/padim/anomaly_map.py','models/components/stats/multi_variate_gaussian.py','models/components/feature_extractors/timm.py']]
    return {str(p):sha256_file(p) for p in sorted(paths)}


def read_config(path):
    c=json.loads(Path(path).read_text())
    expected=json.loads(CONFIG.read_text())
    if c!=expected or c['n_features']!=100 or c['layers']!=['layer1','layer2','layer3'] or c['covariance_diagonal']!=.01001:
        raise ValueError('Outside fixed Task 006B protocol')
    return c


def build_model(store,c):
    info=json.loads((SOURCE/'weights/backbone.json').read_text())
    path=SOURCE/'weights/wide_resnet50_2-95faca4d.pth'
    if sha256_file(path)!=info['sha256'] or not info['sha256'].startswith('95faca4d'):
        raise ValueError('Backbone identity changed')
    backbone=wide_resnet50_2(weights=None)
    backbone.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    backbone.eval().requires_grad_(False)
    model=PadimModel(backbone=backbone,layers=c['layers'],pre_trained=False,n_features=c['n_features'])
    return model.to(c['device']).float().eval().requires_grad_(False)


def tensor(root,name,c):
    return torch.from_numpy(load_image(root,name,c['image_size'])).unsqueeze(0).to(c['device'])


def prediction(model,x,size):
    if x.shape!=(1,3,size,size) or x.dtype!=torch.float32 or x.device.type!='cuda' or not torch.isfinite(x).all():
        raise ValueError('Invalid inference input')
    with torch.inference_mode():
        batch=model(x)
    if batch.pred_score.shape!=(1,1) or batch.anomaly_map.shape!=(1,1,size,size):
        raise ValueError('Invalid prediction shape')
    if not torch.isfinite(batch.pred_score).all() or not torch.isfinite(batch.anomaly_map).all():
        raise ValueError('Nonfinite prediction')
    return batch


def memory():
    return {'allocated_bytes':torch.cuda.memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved(),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}


def fit(store,c):
    out=store/'run';out.mkdir(parents=True,exist_ok=True)
    if (out/'frozen.json').exists():raise RuntimeError('Fit attempt already frozen; use a new explicit output directory for refit')
    available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
    import shutil
    resources={'ram_available_bytes':available,'cuda_free_total_bytes':list(torch.cuda.mem_get_info()),'disk_free_bytes':shutil.disk_usage(store).free}
    check_resources(available,resources['cuda_free_total_bytes'][0],resources['disk_free_bytes'])
    validation=json.loads((SOURCE/'dataset-validation.json').read_text())
    if validation['status']!='passed':raise RuntimeError('Dataset not validated')
    prior=json.loads((SOURCE/'run/frozen.json').read_text())
    if sha256_file(SOURCE/'dataset-validation.json')!=prior['dataset_validation_sha256']:
        raise ValueError('Task 005 validated dataset identity changed')
    train,calibration,test=[prior[k] for k in ['train','calibration','test']]
    validate_splits(train,calibration,test)
    expected=split_normals([r['path'] for r in validation['files'] if r['path'].startswith('bottle/train/good/')],42,.2)
    if expected!=(train,calibration):raise ValueError('Task 005 split identity mismatch')
    assert_no_content_leakage(validation['decoded_duplicate_groups'],train,calibration)
    assert_no_content_leakage(validation['decoded_duplicate_groups'],train+calibration,test)
    verify_inputs(SOURCE/'dataset',validation['files'],train+calibration)
    frozen={'config':c,'config_sha256':hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest(),'source_sha256':source_hashes(),'dataset_revision':REVISION,'dataset_validation_sha256':sha256_file(SOURCE/'dataset-validation.json'),'patchcore_frozen_sha256':sha256_file(SOURCE/'run/frozen.json'),'train':train,'calibration':calibration,'test':test,'thresholds_selected_from_test':False,'frozen_at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'dependencies':{d:importlib.metadata.version(d) for d in ['anomalib','torch','torchvision','timm','numpy','scikit-learn','pillow']},'resources':resources,'git_head':__import__('subprocess').run(['git','rev-parse','--verify','HEAD'],text=True,capture_output=True,check=False).stdout.strip() or None,'git_status':__import__('subprocess').check_output(['git','status','--short'],text=True)}
    write_json(out/'frozen.json',frozen)
    model=build_model(store,c)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    with torch.no_grad():
        model.train();model.feature_extractor.eval()
        for i,name in enumerate(train):
            embedding=model(tensor(SOURCE/'dataset',name,c))
            if embedding.shape!=(1,100,64,64) or not torch.isfinite(embedding).all():raise ValueError('Invalid fit embedding')
            if i%25==0:print('fit image',i+1,'/',len(train),flush=True)
        torch.cuda.synchronize();feature_seconds=time.perf_counter()-start
        stats_start=time.perf_counter()
        embeddings=torch.vstack(model.memory_bank);model.memory_bank=[]
        estimate=checked_gaussian_fit(model.gaussian,embeddings,c['max_fit_bytes'])
        del embeddings,embedding
        torch.cuda.synchronize();statistics_seconds=time.perf_counter()-stats_start
    model.eval();fit_memory=memory()
    state={'idx':model.idx.detach().cpu(),'mean':model.gaussian.mean.detach().cpu(),'inv_covariance':model.gaussian.inv_covariance.detach().cpu()}
    digest=save_statistics(out/'statistics.pt',state)
    start=time.perf_counter();image_scores=[];pixel_max=[]
    for name in calibration:
        batch=prediction(model,tensor(SOURCE/'dataset',name,c),c['image_size'])
        image_scores.append(float(batch.pred_score.item()));pixel_max.append(float(batch.anomaly_map.max().item()))
    thresholds={'image':normal_threshold(image_scores,.95),'pixel':normal_threshold(pixel_max,.95),'selection':'normal calibration only; higher quantile; pixel threshold on per-image map maxima','image_scores':image_scores,'pixel_maxima':pixel_max}
    result={'counts':{'fit':168,'calibration':41,'test':83},'statistics_shapes':{k:list(v.shape) for k,v in state.items()},'statistics_bytes':sum(v.numel()*v.element_size() for v in state.values()),'statistics_file_bytes':(out/'statistics.pt').stat().st_size,'statistics_sha256':digest,'fit_working_tensor_estimate_bytes':estimate,'feature_seconds':feature_seconds,'statistics_seconds':statistics_seconds,'calibration_seconds':time.perf_counter()-start,'fit_memory':fit_memory,'thresholds':thresholds,'hardware':{'gpu':torch.cuda.get_device_name(),'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'capability':list(torch.cuda.get_device_capability()),'cpu_threads':torch.get_num_threads()},'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'matmul_precision':torch.backends.cuda.matmul.fp32_precision,'cudnn_conv_precision':torch.backends.cudnn.conv.fp32_precision,'seed':42}
    write_json(out/'fit.json',result);print(json.dumps(result,indent=2),flush=True)


def load_fit(store,c):
    out=store/'run';frozen=json.loads((out/'frozen.json').read_text());fitted=json.loads((out/'fit.json').read_text())
    if c!=frozen['config'] or frozen['source_sha256']!=source_hashes():raise ValueError('Configuration/source changed after freeze')
    if sha256_file(SOURCE/'dataset-validation.json')!=frozen['dataset_validation_sha256'] or sha256_file(SOURCE/'run/frozen.json')!=frozen['patchcore_frozen_sha256']:raise ValueError('Data/split manifest changed')
    state=load_statistics(out/'statistics.pt',fitted['statistics_sha256'])
    verify_inputs(SOURCE/'dataset',json.loads((SOURCE/'dataset-validation.json').read_text())['files'],frozen['test'],with_masks=True)
    model=build_model(store,c)
    model.idx=state['idx'].to(c['device']);model.gaussian.mean=state['mean'].to(c['device']);model.gaussian.inv_covariance=state['inv_covariance'].to(c['device'])
    return model.eval(),frozen,fitted


def evaluate(store,c):
    model,frozen,fitted=load_fit(store,c);out=store/'run'
    if (out/'evaluation.json').exists():
        raise RuntimeError('Final test already evaluated; refusing silent repeated test access')
    records=[];maps=[];masks=[];scores=[];labels=[]
    start=time.perf_counter()
    for name in frozen['test']:
        batch=prediction(model,tensor(SOURCE/'dataset',name,c),c['image_size'])
        score=float(batch.pred_score.item());anomaly_map=batch.anomaly_map[0,0].cpu().numpy()
        label=int('/good/' not in name);mask=load_mask(SOURCE/'dataset',name,c['image_size'])
        records.append({'path':name,'label':label,'defect':name.split('/')[2],'score':score,'predicted_anomaly':score>fitted['thresholds']['image']})
        maps.append(anomaly_map);masks.append(mask);scores.append(score);labels.append(label)
    maps=np.stack(maps);masks=np.stack(masks);scores=np.asarray(scores);labels=np.asarray(labels)
    # Retain raw predictions/labels BEFORE deriving any test metric.
    np.savez_compressed(out/'raw-predictions.npz',maps=maps,masks=masks,scores=scores,labels=labels,paths=np.array(frozen['test']))
    write_json(out/'predictions.json',records)
    image=binary_metrics(labels,scores);pixel=binary_metrics(masks,maps)
    breakdown={}
    for defect in sorted({r['defect'] for r in records}-{'good'}):
        indices=[i for i,r in enumerate(records) if r['defect'] in {'good',defect}]
        breakdown[defect]={'image':binary_metrics(labels[indices],scores[indices]),'pixel':binary_metrics(masks[indices],maps[indices]),'threshold':threshold_metrics(labels[indices],scores[indices],fitted['thresholds']['image'])}
    result={'image':image,'pixel':pixel,'pixel_scope':'all pixels pooled at 256x256; masks nearest resized, maps at model input resolution','threshold':threshold_metrics(labels,scores,fitted['thresholds']['image']),'per_defect_vs_normal':breakdown,'evaluation_seconds':time.perf_counter()-start,'raw_sha256':sha256_file(out/'raw-predictions.npz'),'config_sha256':frozen['config_sha256'],'test_class_counts':{'normal':int((labels==0).sum()),'anomaly':int(labels.sum())},'test_used_for_selection':False}
    write_json(out/'evaluation.json',result);print(json.dumps(result,indent=2),flush=True)


def benchmark(store,c):
    model,frozen,fitted=load_fit(store,c);names=frozen['test']
    x=tensor(SOURCE/'dataset',names[0],c)
    for _ in range(c['benchmark_warmup']):prediction(model,x,c['image_size'])
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    samples=[]
    for i in range(c['benchmark_repetitions']):
        torch.cuda.synchronize();start=time.perf_counter()
        a=load_image(SOURCE/'dataset',names[i%len(names)],c['image_size']);pre=time.perf_counter()
        x=torch.from_numpy(a).unsqueeze(0).to(c['device']);torch.cuda.synchronize();transfer=time.perf_counter()
        # Synchronous timing encloses the actual forward, without validation .all()
        # checks adding their own GPU synchronizations to the model interval.
        with torch.inference_mode():batch=model(x)
        torch.cuda.synchronize();inference=time.perf_counter()
        score=float(batch.pred_score.cpu().item());anomaly_map=batch.anomaly_map[0,0].cpu().numpy()
        if not np.isfinite(score) or not np.isfinite(anomaly_map).all():raise ValueError('Nonfinite benchmark output')
        mask=anomaly_map>fitted['thresholds']['pixel'];predicted=score>fitted['thresholds']['image']
        torch.cuda.synchronize();end=time.perf_counter()
        samples.append({'preprocessing_ms':(pre-start)*1000,'h2d_ms':(transfer-pre)*1000,'model_ms':(inference-transfer)*1000,'postprocessing_ms':(end-inference)*1000,'end_to_end_ms':(end-start)*1000})
    summary={}
    for key in samples[0]:
        a=np.array([s[key] for s in samples]);summary[key]={'median':float(np.median(a)),'p95':float(np.percentile(a,95)),'mean':float(a.mean())}
    result={'summary':summary,'throughput_images_per_second':1000/summary['end_to_end_ms']['mean'],'model_only_images_per_second':1000/summary['model_ms']['mean'],'throughput_definition':'serial batch1 images / summed timed duration; no pipelining','samples':samples,'warmup':c['benchmark_warmup'],'repetitions':len(samples),'batch_size':1,'input_shape':[1,3,c['image_size'],c['image_size']],'precision':'FP32 IEEE, autocast disabled','synchronization':'torch.cuda.synchronize before timed iteration and at stage boundaries','memory':memory(),'statistics_shapes':fitted['statistics_shapes'],'hardware':fitted['hardware'],'limitations':'Warm OS file cache; file decoding included in preprocessing, result serialization/visualization excluded. Single laptop GPU snapshot; no production readiness claim.'}
    write_json(store/'run/benchmark.json',result);print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2),flush=True)


def visualize(store,c):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=store/'run';raw=np.load(out/'raw-predictions.npz',allow_pickle=False)
    fitted=json.loads((out/'fit.json').read_text());records=json.loads((out/'predictions.json').read_text())
    directory=out/'examples';directory.mkdir(exist_ok=True)
    indices=[next(i for i,r in enumerate(records) if r['defect']==d) for d in sorted({r['defect'] for r in records})]
    for i in indices:
        r=records[i]
        with Image.open(SOURCE/'dataset'/r['path']) as image:rgb=np.array(image.convert('RGB').resize((c['image_size'],)*2,Image.Resampling.BILINEAR))
        anomaly_map=raw['maps'][i];mask=anomaly_map>fitted['thresholds']['pixel']
        fig,axes=plt.subplots(1,4,figsize=(12,3))
        axes[0].imshow(rgb);axes[0].set_title('Original (resized)')
        axes[1].imshow(raw['masks'][i],vmin=0,vmax=1,cmap='gray');axes[1].set_title('Ground truth mask')
        im=axes[2].imshow(anomaly_map,cmap='inferno',vmin=0,vmax=max(fitted['thresholds']['pixel'],float(anomaly_map.max())));axes[2].set_title('Predicted raw heatmap');fig.colorbar(im,ax=axes[2],fraction=.046)
        axes[3].imshow(rgb);axes[3].imshow(np.ma.masked_where(~mask,mask),cmap='autumn',alpha=.5,vmin=0,vmax=1);axes[3].set_title('Predicted region overlay')
        for ax in axes:ax.axis('off')
        fig.suptitle(f'{r["path"]} | score {r["score"]:.3f} | predicted anomaly {r["predicted_anomaly"]}; first filename per type')
        fig.tight_layout();fig.savefig(directory/f'{r["defect"]}.png',dpi=120);plt.close(fig)
    (directory/'ATTRIBUTION.txt').write_text('Original images/masks: Copyright 2019 MVTec Software GmbH, Bergmann et al., CVPR 2019 / IJCV 2021. Source: foersben/mvtec-ad at '+REVISION+'. Visualizations resize originals and add model predictions. CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/\n')
    print('Saved',len(indices),'real example panels',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['fit','evaluate','benchmark','visualize'],required=True);parser.add_argument('--store',required=True);parser.add_argument('--config',default='padim_baseline/config.json');args=parser.parse_args()
    store=Path(args.store);c=read_config(args.config)
    try:
        network=initialize(c)
        write_json(store/f'{args.stage}-network.json',network)
        globals()[args.stage](store,c)
    except BaseException as error:
        write_json(store/f'{args.stage}-failure.json',{'error_type':type(error).__name__,'error':str(error),'at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'cuda_memory':memory() if torch.cuda.is_available() else None,'policy':'stop; preserve artifacts; no CPU/random-weight fallback'})
        raise
