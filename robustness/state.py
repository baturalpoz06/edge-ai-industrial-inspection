"""Manifest ownership, conservative headroom and task-local durable checkpoints."""
import datetime
import importlib.metadata
import json
import os
import sys
import hashlib
from pathlib import Path
import shutil
from multicategory.state import atomic_json,atomic_file,digest,seal,inspect_stage,publish,sync_dir,tree_bytes,Inconsistent
from inspection.registry import REPO

FILES=['robustness/protocol.json','robustness/transforms.py','robustness/metrics.py','robustness/reference.py','robustness/state.py','robustness/study.py','robustness/run.py','inspection/service.py','inspection/registry.py','baseline/data.py','baseline/run.py','baseline/metrics.py']
LIMIT=8*1024**3


def read(path):return json.loads(Path(path).read_text())


def software_identity():
    import cv2,torch
    from PIL import features
    return {'packages':{n:importlib.metadata.version(n) for n in ['torch','torchvision','anomalib','numpy','pillow','scikit-learn','opencv-python-headless']},
            'python':sys.version,'torch_build':torch.__version__,'cuda_build':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),
            'opencv_build_sha256':hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest(),'jpeg_library':features.version('jpg')}


def sources():return {p:digest(REPO/p) for p in FILES}


def resources(root,additional=0,need_gpu=False,metric_pixels=0):
    root=Path(root);disk=shutil.disk_usage(root)
    ram=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    used=tree_bytes(root)
    if used+additional>LIMIT or disk.free<additional+1024**3 or ram<1024**3+metric_pixels*80:
        raise MemoryError('Task012 disk ceiling or RAM/disk headroom would be exceeded')
    vram=None
    if need_gpu:
        import torch
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU fallback')
        vram=list(torch.cuda.mem_get_info())
        if vram[0]<1024**3:raise MemoryError('Insufficient free VRAM headroom')
    return {'at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'task_bytes':used,'disk_free_bytes':disk.free,'ram_available_bytes':ram,'vram_free_total_bytes':vram,
            'process_peak_rss_kib':int(next(x.split()[1] for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmHWM:')))}


def initialize(root):
    from robustness.reference import build_inputs
    root=Path(root);root.mkdir(parents=True,exist_ok=True);frozen=root/'frozen';staging=root/'frozen.staging'
    if frozen.exists():
        if inspect_stage(frozen) is None:raise Inconsistent('Unsealed frozen protocol')
        m=read(frozen/'manifest.json')
        if not (root/'manifest.json').exists():atomic_json(root/'manifest.json',m)
        if digest(root/'manifest.json')!=digest(frozen/'manifest.json'):raise Inconsistent('Frozen/materialized manifest mismatch')
        check_sources(m);return m
    if inspect_stage(staging) is not None:
        publish(staging,frozen);return initialize(root)
    if staging.exists():raise Inconsistent('Unsealed protocol initialization exists; inspect before retry')
    categories,inputs=build_inputs()
    prior=read(root/'preservation.json')['sha256']
    for name,h in prior.items():
        if digest(name)!=h:raise Inconsistent('Prior artifact changed: '+name)
    m={'schema':1,'created_at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'protocol':read(REPO/'robustness/protocol.json'),
       'source_sha256':sources(),'input_sha256':inputs,'preservation_sha256':prior,'categories':categories,
       'resource_preflight':resources(root,additional=512*1024**2),
       'dependencies':software_identity()}
    staging.mkdir();atomic_json(staging/'manifest.json',m)
    for name in m['source_sha256']:
        target=staging/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(REPO/name,target)
    seal(staging,{'kind':'Task012 frozen prespecified protocol and input identities'});publish(staging,frozen);atomic_json(root/'manifest.json',m)
    return m


def check_sources(m):
    if m['source_sha256']!=sources():raise Inconsistent('Numerical source/protocol changed after freeze')
    if m.get('dependencies')!=software_identity():raise Inconsistent('Frozen Python/dependency/build identity changed')


def check_all_inputs(m):
    check_sources(m)
    for name,h in {**m['input_sha256'],**m['preservation_sha256']}.items():
        if digest(name)!=h:raise Inconsistent('Frozen input/preserved artifact changed: '+name)


def owner(root,category,condition):return {'manifest_sha256':digest(Path(root)/'manifest.json'),'category':category,'condition':condition}


def completed(root,category,condition):
    p=Path(root)/'conditions'/category/condition;r=inspect_stage(p)
    if p.exists() and r is None:raise Inconsistent('Published condition lacks receipt')
    if r is not None and any(r.get(k)!=v for k,v in owner(root,category,condition).items()):raise Inconsistent('Wrong condition/category/manifest receipt')
    return r


def cleanup_work(root,category,condition):
    p=Path(root)/'work'/category/condition
    if p.exists():
        if read(p/'owner.json')!=owner(root,category,condition):raise Inconsistent('Refuse cleanup of unowned scratch')
        shutil.rmtree(p);sync_dir(p.parent)


def write_progress(root,m):
    statuses={};complete=0
    for c in m['categories']:
        for condition in ['clean']+[x['id'] for x in m['protocol']['conditions']]:
            p=Path(root)/'conditions'/c/condition
            status_file=Path(root)/'status'/c/(condition+'.json')
            declared=read(status_file)['status'] if status_file.exists() else 'NOT_STARTED'
            if declared in ['FAILED','BLOCKED']:status=declared
            elif (p/'receipt.json').exists():
                r=read(p/'receipt.json')
                if any(r.get(k)!=v for k,v in owner(root,c,condition).items()):raise Inconsistent('Progress receipt owner mismatch')
                status='COMPLETED';complete+=1
            else:status=declared
            statuses[c+'/'+condition]=status
    atomic_json(Path(root)/'progress.json',{'task':'TASK_012_ROBUSTNESS_STRESS_TEST','at_utc':datetime.datetime.now(datetime.UTC).isoformat(),
        'completed_category_conditions':complete,'target':165,'states':statuses,'resume_command':'.venv/bin/python -B -m robustness.run --root outputs/task012'})
