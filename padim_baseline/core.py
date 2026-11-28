"""Bounded fitting and artifact contracts around installed Anomalib statistics."""
from pathlib import Path
import torch
from baseline.configuration import sha256_file


def validate_splits(train, calibration, test):
    if (len(train),len(calibration),len(test))!=(168,41,83):
        raise ValueError('Unexpected frozen split counts')
    groups=[set(s) for s in (train,calibration,test)]
    if any(len(g)!=len(s) for g,s in zip(groups,(train,calibration,test))) or any(groups[i]&groups[j] for i,j in [(0,1),(0,2),(1,2)]):
        raise ValueError('Duplicate or overlapping splits')
    if any('/train/good/' not in p for p in train+calibration) or any('/test/' not in p for p in test):
        raise ValueError('Wrong split roles')


def check_resources(ram_available, vram_free, disk_free):
    if ram_available<1024**3 or vram_free<2*1024**3 or disk_free<1024**3:
        raise MemoryError('Need at least 1 GiB available RAM/disk and 2 GiB free VRAM; stop without fallback')


def checked_gaussian_fit(gaussian, embeddings, max_bytes):
    if embeddings.ndim!=4 or embeddings.shape[0]<2 or embeddings.dtype!=torch.float32 or not torch.isfinite(embeddings).all():
        raise ValueError('Expected finite float32 NCHW fitting embeddings, N>=2')
    n,c,h,w=embeddings.shape
    # Conservative tensor working-set estimate, excluding backbone/allocator overhead.
    estimate=3*embeddings.numel()*4+4*h*w*c*c*4
    if estimate>max_bytes:raise MemoryError(f'Gaussian fit estimate {estimate} exceeds {max_bytes}')
    gaussian.fit(embeddings)
    if not torch.isfinite(gaussian.mean).all() or not torch.isfinite(gaussian.inv_covariance).all():
        raise ValueError('Nonfinite Gaussian statistics')
    if not torch.allclose(gaussian.inv_covariance,gaussian.inv_covariance.transpose(1,2),rtol=1e-4,atol=1e-4):
        raise ValueError('Asymmetric inverse covariance')
    return estimate


def save_statistics(path, state):
    if Path(path).exists():raise FileExistsError('Statistics already exist; preserve checkpoint')
    torch.save(state,path)
    return sha256_file(path)


def load_statistics(path, expected):
    if sha256_file(path)!=expected:raise ValueError('Statistics artifact hash mismatch')
    state=torch.load(path,map_location='cpu',weights_only=True)
    if set(state)!={'idx','mean','inv_covariance'} or not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Malformed statistics artifact')
    idx,mean,inv=state['idx'],state['mean'],state['inv_covariance']
    if idx.ndim!=1 or idx.dtype!=torch.int64 or len(idx.unique())!=len(idx) or (idx<0).any() or mean.ndim!=2 or inv.shape!=(mean.shape[1],mean.shape[0],mean.shape[0]) or len(idx)!=mean.shape[0] or mean.dtype!=torch.float32 or inv.dtype!=torch.float32:
        raise ValueError('Invalid statistics dimensions, dtype or feature indices')
    return state
