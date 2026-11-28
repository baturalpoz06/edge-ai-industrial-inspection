"""Exact pixel-mask presentation; no score, threshold or decision-support changes."""
import cv2
import numpy as np
from PIL import Image


def inside_boundary(mask):
    """One-pixel 4-neighbor boundary strictly inside support, including hole edges."""
    if mask.shape!=(256,256) or mask.dtype!=np.bool_:
        raise ValueError('Expected a 256x256 boolean mask')
    p=np.pad(mask,1,constant_values=False)
    interior=p[:-2,1:-1]&p[2:,1:-1]&p[1:-1,:-2]&p[1:-1,2:]
    return mask&~interior


def views(rgb, anomaly_map, threshold, supplied_mask):
    a=np.asarray(anomaly_map);m=np.asarray(supplied_mask)
    if (not isinstance(rgb,np.ndarray) or rgb.ndim!=3 or rgb.shape[2]!=3
            or rgb.dtype!=np.uint8 or min(rgb.shape[:2])<1):
        raise ValueError('Expected nonempty RGB uint8 image')
    if a.shape!=(256,256) or not np.isfinite(a).all() or not np.isfinite(threshold) or threshold<=0:
        raise ValueError('Invalid localization map or frozen threshold')
    mask=a>threshold
    if m.dtype!=np.bool_ or m.shape!=mask.shape or not np.array_equal(m,mask):
        raise ValueError('Supplied mask must exactly equal raw map > frozen pixel threshold')
    original=cv2.cvtColor(np.asarray(Image.fromarray(rgb).resize((256,256),Image.Resampling.BILINEAR)),cv2.COLOR_RGB2BGR)
    heat=cv2.applyColorMap(np.clip(a/(2*threshold)*255,0,255).astype(np.uint8),cv2.COLORMAP_INFERNO)
    boundary=inside_boundary(mask)
    overlay=original.copy()
    overlay[mask]=(original[mask]*.75+np.array([0,0,255])*.25).astype(np.uint8)
    overlay[boundary]=[0,0,255]
    binary=np.repeat((mask.astype(np.uint8)*255)[...,None],3,axis=2)
    return {'original':original,'heatmap':heat,'overlay':overlay,'binary':binary,
            'mask':mask,'boundary':boundary}
