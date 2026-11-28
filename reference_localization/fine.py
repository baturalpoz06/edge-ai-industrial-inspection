"""Full-field local contrast and bounded normal-reference cosine matching."""
import numpy as np
import torch
import torch.nn.functional as F

OFFSETS = tuple((y,x) for y in range(-2,3) for x in range(-2,3))
RING = tuple((y,x) for y,x in OFFSETS if max(abs(y),abs(x))==2)


def unit(values, dim=-1):
    # Zero vectors retain zero direction and contribute cosine 0.
    norms = torch.linalg.vector_norm(values,dim=dim,keepdim=True)
    return values / torch.where(norms == 0, 1, norms)


def layer_vectors(raw):
    if raw.shape!=(1,256,128,128) or raw.dtype!=torch.float32 or not torch.isfinite(raw).all():
        raise ValueError('Unexpected or non-finite layer1')
    return unit(raw[0].permute(1,2,0).contiguous())


def descriptor(vectors):
    h,w,c = vectors.shape
    if h%4 or w%4:
        raise ValueError('Descriptor cells must evenly tile the feature field')
    pieces = vectors.reshape(4,h//4,4,w//4,c).mean((1,3)).reshape(-1)
    return unit(pieces)


def retrieve(query, descriptions, eligible):
    if len(eligible)<4:
        raise ValueError('Fewer than four eligible normal references')
    cos = (descriptions @ query).detach().cpu().numpy()
    if not np.isfinite(cos).all():
        raise ValueError('Non-finite retrieval score')
    # eligible is supplied in lexicographic source-path order.
    ids = np.asarray(eligible,np.int64)
    best = ids[np.argsort(-cos[ids],kind='stable')[:4]]
    return best.tolist(),cos[best].tolist()


def contrast(vectors):
    h,w,_ = vectors.shape
    # Zero padding is exactly exclusion from the ring sum.
    pad = F.pad(vectors,(0,0,2,2,2,2))
    neighbors = torch.zeros_like(vectors)
    for dy,dx in RING:
        neighbors.add_(pad[2+dy:2+dy+h,2+dx:2+dx+w])
    return 1-(vectors*unit(neighbors)).sum(-1).clamp(-1,1)


def coordinates(height,width,device):
    y,x = torch.meshgrid(torch.arange(height,device=device),torch.arange(width,device=device),indexing='ij')
    dy,dx = torch.tensor(OFFSETS,device=device).T
    rr,cc = y.reshape(-1,1)+dy, x.reshape(-1,1)+dx
    valid = (rr>=0)&(rr<height)&(cc>=0)&(cc<width)
    return (rr.clamp(0,height-1)*width+cc.clamp(0,width-1)), valid


def local_match(query, references, index, valid, rows=2048, trace=False):
    """Match row chunks and groups of five offsets, taking a running maximum."""
    height,width,channels = query.shape
    k = len(references)
    if references.shape[1:]!=query.shape or k!=4:
        raise ValueError('Local matching expects four aligned-size feature fields')
    refs = unit(references.to(torch.float32)).reshape(k,-1,channels)
    x = query.reshape(-1,channels)
    output = torch.empty(len(x),device=x.device)
    winners = torch.empty(len(x),dtype=torch.uint8,device=x.device) if trace else None
    for i in range(0,len(x),rows):
        stop = min(i+rows,len(x))
        size = stop-i
        v = x[i:stop].unsqueeze(2).contiguous()
        maximum = torch.full((size,),-torch.inf,device=x.device)
        if trace:
            best_code = torch.zeros(size,device=x.device,dtype=torch.uint8)
        for j in range(0,len(OFFSETS),5):
            ids = index[i:stop,j:j+5]
            matches = refs[:,ids,:].permute(1,0,2,3).reshape(size,k*5,channels)
            dots = torch.bmm(matches,v).reshape(size,k,5)
            dots.masked_fill_(~valid[i:stop,None,j:j+5],-torch.inf)
            best,best_idx = dots.reshape(size,k*5).max(dim=1)
            if trace:
                code = ((best_idx//5)*len(OFFSETS)+best_idx%5+j).to(torch.uint8)
                best_code = torch.where(best>maximum,code,best_code)
            maximum = torch.maximum(maximum,best)
        output[i:stop] = 1-maximum.clamp(-1,1)
        if trace:
            winners[i:stop] = best_code
    return output.view(height,width),winners.view(height,width) if trace else None


def sparse_reference(query, references, positions):
    """Direct float32 position/reference/offset loops for the preflight fixture."""
    h,w,_ = query.shape
    values = []
    for y,x in positions:
        dots = [torch.dot(query[y,x], references[j,y+dy,x+dx])
                for j in range(len(references)) for dy,dx in OFFSETS
                if 0<=y+dy<h and 0<=x+dx<w]
        values.append(1-torch.stack(dots).max().clamp(-1,1))
    return torch.stack(values)


def nearest_256(values):
    return values.repeat_interleave(2,-2).repeat_interleave(2,-1)


def parameters(arrays):
    result = {}
    for k,arr in arrays.items():
        q50,q95 = np.quantile(arr,[.50,.95],method='linear')
        scale = float(q95-q50)
        if not np.isfinite([q50,q95]).all() or scale<=0:
            raise ValueError(f'Degenerate normal normalizer: {k}')
        result[k] = {'median':float(q50),'scale':scale}
    return result


def fuse(p,l,d,params):
    punit = (p-params['P']['median'])/params['P']['scale']
    lunit = (nearest_256(l)-params['L']['median'])/params['L']['scale']
    b = .5*(punit+lunit)
    if d is None:
        return b,None
    dunit = (nearest_256(d)-params['D']['median'])/params['D']['scale']
    return b,b+.5*dunit
