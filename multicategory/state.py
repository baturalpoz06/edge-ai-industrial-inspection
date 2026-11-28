"""Fsync-backed immutable stage publication and conservative recovery primitives."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

LIMIT=12*1024**3


class Inconsistent(RuntimeError):
    """An immutable identity or completion receipt no longer agrees with disk."""


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def sync_dir(path):
    fd=os.open(path,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def atomic_file(path,writer):
    path=Path(path);durable_mkdir(path.parent)
    tmp=path.parent/f'.{path.name}.{uuid.uuid4().hex}.tmp'
    with tmp.open('wb') as f:
        writer(f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path);sync_dir(path.parent)


def atomic_json(path,value):
    data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
    atomic_file(path,lambda f:f.write(data))


def inventory(directory):
    return {str(p.relative_to(directory)):{'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(Path(directory).rglob('*')) if p.is_file() and p.name!='receipt.json'}


def seal(directory,metadata):
    directory=Path(directory)
    for p in directory.rglob('*'):
        if p.is_file():
            with p.open('rb') as f:os.fsync(f.fileno())
    atomic_json(directory/'receipt.json',{**metadata,'artifacts':inventory(directory)})
    sync_dir(directory)


def inspect_stage(directory):
    directory=Path(directory);receipt=directory/'receipt.json'
    if not receipt.exists():return None
    record=json.loads(receipt.read_text())
    if record['artifacts']!=inventory(directory):raise Inconsistent(f'Artifact mismatch: {directory}')
    return record


def publish(staging,destination):
    if Path(destination).exists():raise FileExistsError(destination)
    if inspect_stage(staging) is None:raise Inconsistent('Unsealed stage')
    durable_mkdir(Path(destination).parent)
    os.rename(staging,destination);sync_dir(Path(destination).parent)


def capacity(used,free_disk,free_vram,additional=512*1024**2):
    if used+additional>LIMIT or free_disk<additional+1024**3 or free_vram<1024**3:
        raise MemoryError('Task disk ceiling/headroom or GPU admission failed; no fallback')


def tree_bytes(path):return sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())


def classify_failure(error):
    return 'SYSTEMIC' if isinstance(error,(Inconsistent,MemoryError,PermissionError)) else 'ISOLATED'


def bound_stage(directory,manifest_hash,category,model,stage):
    record=inspect_stage(directory)
    if record is not None and any(record.get(k)!=v for k,v in {'manifest_sha256':manifest_hash,'category':category,'model':model,'stage':stage}.items()):
        raise Inconsistent(f'Stage belongs to another frozen experiment: {directory}')
    return record


def durable_mkdir(path):
    path=Path(path);missing=[];current=path
    while not current.exists():missing.append(current);current=current.parent
    for p in reversed(missing):
        p.mkdir(exist_ok=True);sync_dir(p.parent);sync_dir(p)


def worker_failure_class(error_type,message):
    text=message.lower()
    if error_type in ['Inconsistent','MemoryError','OutOfMemoryError','PermissionError','UnclassifiedWorkerFailure'] or any(token in text for token in ['cuda error','device-side assert','illegal memory access','cudnn error','cublas error','cuda driver','device is lost']):return 'SYSTEMIC'
    return 'ISOLATED'
