"""Memory-bounded CUDA use of Anomalib's projection and k-center sampler."""

import hashlib
import time

import numpy as np
import torch
from anomalib.models.components.dimensionality_reduction import SparseRandomProjection
from anomalib.models.components.sampling import KCenterGreedy

from high_resolution_patchcore.protocol import CHANNELS, SEED, ratio_for_cardinality


def sampler(projected, k):
    # A singleton third axis selects the installed preprojected path.
    candidate = KCenterGreedy(projected.unsqueeze(-1), ratio_for_cardinality(len(projected),k))
    return candidate.select_coreset_idxs()


def seeded():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)


def pilot():
    """Check installed full projection against bounded projection on frozen-size rows."""
    x = torch.randn((1024, CHANNELS),device='cuda',generator=torch.Generator(device='cuda').manual_seed(SEED))
    ratio = ratio_for_cardinality(len(x),31)
    seeded()
    expected = KCenterGreedy(x,ratio)
    expected_ids = expected.select_coreset_idxs()
    expected_features = expected.features
    seeded()
    projector = SparseRandomProjection(eps=.9).fit(x[:1].expand_as(x))
    observed = torch.cat([projector.transform(part) for part in x.split(256)])
    ids = sampler(observed,31)
    max_diff = float((expected_features-observed).abs().max())
    if max_diff>1e-5 or expected_ids!=ids:
        raise RuntimeError(f'Installed coreset parity failed: projection error {max_diff}')
    return {'projection_max_abs_error':max_diff,'all_31_indices_equal':True,
            'rows':len(x),'embedding_channels':CHANNELS,'synthetic_only':True}


def embedding(model, x, size):
    features = model.feature_extractor(x)
    shapes = {name:list(value.shape) for name,value in features.items()}
    expected = {'layer2':[1,512,size//8,size//8],'layer3':[1,1024,size//16,size//16]}
    if shapes!=expected:
        raise ValueError(f'Actual feature geometry differs from frozen plan: {shapes}')
    pooled = {name:model.feature_pooler(value) for name,value in features.items()}
    result = model.reshape_embedding(model.generate_embedding(pooled))
    if result.shape!=((size//8)**2,CHANNELS) or result.dtype!=torch.float32 or not torch.isfinite(result).all():
        raise ValueError('Malformed fitting embedding')
    return result,shapes


def build_bank(model, paths, size, count, load):
    seeded()
    patches = (size//8)**2
    rows = len(paths)*patches
    ncomponents = int(SparseRandomProjection._johnson_lindenstrauss_min_dim(rows,.9))
    # Retain projected candidates and account for one dense subtraction and
    # conservative CUDA allocator/workspace headroom. Raw rows are streamed.
    estimated = rows*ncomponents*4*2 + 768*1024**2
    if torch.cuda.mem_get_info()[0]<estimated+1024**3:
        raise MemoryError(f'Projected coreset requires {estimated} bytes plus 1 GiB CUDA headroom')
    start = time.perf_counter()
    with torch.inference_mode():
        projector = SparseRandomProjection(eps=.9).fit(torch.empty((1,CHANNELS),device='cuda').expand(rows,-1))
        projected = torch.empty((rows,ncomponents),device='cuda')
        for i,path in enumerate(paths):
            row, shapes = embedding(model,load(path,size),size)
            projected[i*patches:(i+1)*patches] = projector.transform(row)
        torch.cuda.synchronize()
        feature_seconds = time.perf_counter()-start
        projection_sha = hashlib.sha256(projector.sparse_random_matrix.cpu().numpy().tobytes()).hexdigest()
        del projector,row
        start_greedy = time.perf_counter()
        selected = sampler(projected,count)
        if len(selected)!=count or len(set(selected))!=count or min(selected)<0 or max(selected)>=rows:
            raise ValueError('Installed selector returned invalid or duplicate indices')
        torch.cuda.synchronize()
        sampler_seconds = time.perf_counter()-start_greedy
        del projected
        torch.cuda.empty_cache()
        selected_by_image = {}
        for i,index in enumerate(selected):
            image,patch = divmod(index,patches)
            selected_by_image.setdefault(image,[]).append((i,patch))
        bank = torch.empty((count,CHANNELS),dtype=torch.float32)
        start_gather = time.perf_counter()
        for image,items in sorted(selected_by_image.items()):
            row,_ = embedding(model,load(paths[image],size),size)
            dest,source = zip(*items,strict=True)
            bank[list(dest)] = row[list(source)].cpu()
        if not torch.isfinite(bank).all():
            raise ValueError('Nonfinite coreset vectors')
        torch.cuda.synchronize()
        return bank, {
            'embedding_rows':rows,'projected_dimensions':ncomponents,'projection_sha256':projection_sha,
            'selected_indices':selected,'normal_source_images_reextracted':len(selected_by_image),
            'measured_feature_and_projection_seconds':feature_seconds,'measured_coreset_seconds':sampler_seconds,
            'measured_vector_extraction_seconds':time.perf_counter()-start_gather,
            'feature_shapes':shapes,'bank_rows':count,'sampling_ratio':ratio_for_cardinality(rows,count),
            'admission_estimate_bytes':estimated,
        }
