"""Source-disjoint, deterministic synthetic defect proxy."""
import hashlib

import cv2
import numpy as np


def defect(rgb, name, replica):
    seed = int.from_bytes(hashlib.sha256(f'{name}:{replica}:16'.encode()).digest()[:8],'little')
    rng = np.random.default_rng(seed)
    h,w = rgb.shape[:2]
    # Central positions reduce background-only surrogates but can still lie outside the object.
    x,y = int(rng.uniform(.28,.72)*w),int(rng.uniform(.28,.72)*h)
    size = (.012,.026,.06,.105)[seed%4]
    radius = max(2,int(min(h,w)*size))
    family = ('tint','scratch','texture_blur','copy_move')[(seed//4)%4]
    mask = np.zeros((h,w),np.uint8)
    changed = rgb.copy()
    if family=='scratch':
        cv2.line(mask,(x-radius,y-radius//2),(x+radius,y+radius//2),1,max(2,radius//4),cv2.LINE_8)
    else:
        cv2.ellipse(mask,(x,y),(radius,max(2,int(radius*rng.uniform(.45,1)))),int(rng.integers(180)),0,360,1,-1)
    region = mask.astype(bool)
    if family in ('tint','scratch'):
        strength = (.16,.33,.52)[(seed//16)%3]
        shade = np.asarray(rng.integers(0,256,size=3),dtype=np.float32)
        changed[region] = np.rint((1-strength)*rgb[region]+strength*shade).astype(np.uint8)
    elif family=='texture_blur':
        roi=(slice(y-radius,y+radius+1),slice(x-radius,x+radius+1))
        local = cv2.GaussianBlur(rgb[roi],(0,0),max(1,radius/4))
        changed[roi][region[roi]] = local[region[roi]]
    else:
        shifted = np.roll(rgb,(h//8,w//9),axis=(0,1))
        changed[region] = shifted[region]
    return changed,mask,{'family':family,'relative_radius':size,'seed':seed}
