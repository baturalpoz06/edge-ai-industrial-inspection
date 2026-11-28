"""TASK 012-derived 512 input perturbations and canonical 256 mask transport."""
import hashlib
import io

import cv2
import numpy as np
from PIL import Image

from robustness import transforms as task12


def prepare512(rgb):
    return np.asarray(Image.fromarray(rgb).resize((512,512),Image.Resampling.BILINEAR)).copy()


def frame_hash(rgb):
    return hashlib.sha256(rgb.tobytes()).hexdigest()


def affine(spec,side):
    k,v=spec['kind'],float(spec['value'])
    if k=='rotation':
        return cv2.getRotationMatrix2D(((side-1)*.5,)*2,v,1.)
    if k=='translation':
        return np.array([[1,0,v*side/512],[0,1,0]],np.float64)
    return None


def expanded(array,matrix,side,interpolation,border):
    margin=side//8
    m=matrix.copy()
    m[:,2]+=margin
    canvas=cv2.warpAffine(array,m,(side+2*margin,)*2,flags=interpolation,borderMode=border,borderValue=0)
    return canvas,canvas[margin:margin+side,margin:margin+side].copy()


def apply(rgb,spec,category,path):
    if rgb.shape!=(512,512,3) or rgb.dtype!=np.uint8:
        raise ValueError('Expected prepared uint8 RGB 512')
    if spec is None:
        return rgb,{'rgb_sha256':frame_hash(rgb),'clipped_low_channels':0,'clipped_high_channels':0}
    k,v=spec['kind'],spec['value']
    m=affine(spec,512)
    low=high=None
    if k in ('brightness','noise','contrast'):
        x=rgb.astype(np.float32)/np.float32(255)
        if k=='brightness':
            changed=x*v
        elif k=='contrast':
            mean=x.mean(axis=(0,1),keepdims=True)
            changed=(x-mean)*v+mean
        else:
            seed=task12.seed_for(category,spec['seed_id'],path)
            changed=x+np.random.Generator(np.random.PCG64(seed)).normal(0,v,rgb.shape).astype(np.float32)
        low,high=(int(np.count_nonzero(changed<0)),int(np.count_nonzero(changed>1)))
        out=np.rint(np.clip(changed,0,1)*255).astype(np.uint8)
    elif m is not None:
        _,out=expanded(rgb,m,512,cv2.INTER_LINEAR,cv2.BORDER_REFLECT_101)
    elif k=='blur':
        out=cv2.GaussianBlur(rgb,(0,0),sigmaX=v,sigmaY=v,borderType=cv2.BORDER_REFLECT_101)
    elif k=='jpeg':
        stream=io.BytesIO()
        Image.fromarray(rgb).save(stream,format='JPEG',quality=v,subsampling=2,optimize=False,progressive=False)
        stream.seek(0)
        with Image.open(stream) as im:
            out=np.asarray(im.convert('RGB')).copy()
    else:
        raise ValueError(f'Unknown input corruption {k}')
    return out,{'rgb_sha256':frame_hash(out),'clipped_low_channels':low,'clipped_high_channels':high,
                'new_saturated_pixels':None if m is not None else int(np.any(((out==0)&(rgb>0))|((out==255)&(rgb<255)),axis=2).sum()),
                'collapsed':bool(np.all(out==out[0,0]))}


def validity(spec):
    m=affine(spec,256) if spec is not None else None
    if m is None:
        return np.ones((256,256),bool)
    _,a=expanded(np.ones((256,256),np.float32),m,256,cv2.INTER_LINEAR,cv2.BORDER_CONSTANT)
    _,b=expanded(np.ones((512,512),np.float32),affine(spec,512),512,cv2.INTER_LINEAR,cv2.BORDER_CONSTANT)
    return (a==1)&(b.reshape(256,2,256,2)==1).all(axis=(1,3))


def geometry(gt,spec,valid,positive):
    if gt.shape!=(256,256) or gt.dtype!=np.bool_ or valid.shape!=gt.shape:
        raise ValueError('Expected canonical binary 256 annotation and ROI')
    n=int(gt.sum())
    m=affine(spec,256) if spec is not None else None
    if m is None:
        return gt,{'source_gt':n,'expanded_gt':n,'visible_gt':n,'lost_gt':0,'outside_valid_gt':0,
                   'eligible':not positive or n>0}
    extra,crop=expanded(gt.astype(np.uint8),m,256,cv2.INTER_NEAREST,cv2.BORDER_CONSTANT)
    crop=crop.astype(bool)
    e,p=int(extra.sum()),int(crop.sum())
    outside=int(crop[~valid].sum())
    return crop,{'source_gt':n,'expanded_gt':e,'visible_gt':p,'lost_gt':e-p,'outside_valid_gt':outside,
                 'eligible':not positive or (n>0 and p>0 and e==p and outside==0)}


def clean_map(score,spec):
    m=affine(spec,256) if spec is not None else None
    if m is None:
        return score
    return expanded(score,m,256,cv2.INTER_LINEAR,cv2.BORDER_CONSTANT)[1]
