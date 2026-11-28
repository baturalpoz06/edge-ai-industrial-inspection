"""Deterministic image-only perturbations and separately transported annotations."""
import hashlib
import io
import cv2
import numpy as np
from PIL import Image


def checked_rgb(a):
    if not isinstance(a,np.ndarray) or a.shape!=(256,256,3) or a.dtype!=np.uint8:raise ValueError('Expected RGB uint8 256x256')


def matrix(condition):
    if condition['kind']=='rotation':return cv2.getRotationMatrix2D((127.5,127.5),float(condition['value']),1.)
    if condition['kind']=='translation':return np.array([[1,0,float(condition['value'])],[0,1,0]],np.float64)
    return None


def warp(a,m,interpolation,border):
    wide=m.copy();wide[:,2]+=32
    expanded=cv2.warpAffine(a,wide,(320,320),flags=interpolation,borderMode=border,borderValue=0)
    return expanded[32:288,32:288].copy()


def seed_for(category,condition,path):
    return int(hashlib.sha256(f'42:{category}:{condition}:{path}'.encode()).hexdigest()[:16],16)


def apply_rgb(rgb,condition,seed):
    checked_rgb(rgb);kind=condition['kind'];value=condition['value'];m=matrix(condition)
    extra={'clipped_low_channels':None,'clipped_high_channels':None,'new_clipped_pixels':None}
    saturation=np.zeros((256,256),bool)
    if kind in ['brightness','noise']:
        original=rgb.astype(np.float32)/np.float32(255)
        changed=original*value if kind=='brightness' else original+np.random.Generator(np.random.PCG64(seed)).normal(0,value,rgb.shape).astype(np.float32)
        low=changed<0;high=changed>1
        saturation=np.any((low&(original>0))|(high&(original<1)),axis=2)
        extra.update(clipped_low_channels=int(low.sum()),clipped_high_channels=int(high.sum()),new_clipped_pixels=int(saturation.sum()))
        out=np.rint(np.clip(changed,0,1)*255).astype(np.uint8)
    elif kind=='blur':out=cv2.GaussianBlur(rgb,(0,0),sigmaX=value,sigmaY=value,borderType=cv2.BORDER_REFLECT_101)
    elif m is not None:out=warp(rgb,m,cv2.INTER_LINEAR,cv2.BORDER_REFLECT_101)
    elif kind=='jpeg':
        stream=io.BytesIO();Image.fromarray(rgb).save(stream,format='JPEG',quality=int(value),subsampling=2,optimize=False,progressive=False)
        extra['jpeg_bytes']=stream.tell();stream.seek(0)
        with Image.open(stream) as image:out=np.array(image.convert('RGB'))
    else:raise ValueError('Unknown frozen condition')
    checked_rgb(out)
    saturation=np.any(((out==0)&(rgb>0))|((out==255)&(rgb<255)),axis=2)
    if m is not None:saturation[:]=False
    extra['new_saturated_pixels']=None if m is not None else int(saturation.sum())
    extra['output_saturated_channels']=int(((out==0)|(out==255)).sum())
    extra.update(output_rgb_sha256=hashlib.sha256(out.tobytes()).hexdigest(),whole_image_uniform=bool(np.all(out==out[0,0])))
    return out,extra,saturation


def annotation(mask,condition,label=None):
    if mask.shape!=(256,256) or mask.dtype!=np.uint8 or not np.isin(mask,[0,1]).all():raise ValueError('Expected binary uint8 GT mask')
    m=matrix(condition);initial=int(mask.sum());anomalous=bool(initial) if label is None else bool(label)
    if label is not None and label not in [0,1]:raise ValueError('Invalid source annotation label')
    if m is None:
        return mask.copy(),np.ones((256,256),bool),{'original_gt_pixels':initial,'expanded_gt_pixels':initial,'cropped_gt_pixels':initial,'lost_gt_pixels':0,'gt_pixels_outside_valid_roi':0,'eligible':not anomalous or initial>0}
    wide=m.copy();wide[:,2]+=32
    expanded=cv2.warpAffine(mask,wide,(320,320),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    cropped=expanded[32:288,32:288].copy()
    coverage=warp(np.ones((256,256),np.float32),m,cv2.INTER_LINEAR,cv2.BORDER_CONSTANT)
    valid=coverage==1
    lost=int(expanded.sum())-int(cropped.sum());outside=int(cropped[~valid].sum())
    if lost<0:raise ValueError('Invalid geometric clipping accounting')
    eligible=not anomalous or (initial>0 and lost==0 and int(cropped.sum())>0 and outside==0)
    return cropped,valid,{'original_gt_pixels':initial,'expanded_gt_pixels':int(expanded.sum()),'cropped_gt_pixels':int(cropped.sum()),'lost_gt_pixels':lost,'gt_pixels_outside_valid_roi':outside,'eligible':bool(eligible)}


def transport_clean_map(amap,condition):
    if amap.shape!=(256,256) or amap.dtype!=np.float32 or not np.isfinite(amap).all():raise ValueError('Invalid clean map')
    m=matrix(condition)
    return amap if m is None else warp(amap,m,cv2.INTER_LINEAR,cv2.BORDER_CONSTANT)
