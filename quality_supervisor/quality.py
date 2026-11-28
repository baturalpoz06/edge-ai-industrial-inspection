"""Deterministic no-reference luminance and acquisition-quality measurements."""
from functools import cached_property

import cv2
import numpy as np

from quality_supervisor.corruption import prepare512

MECHANISMS={
    'sharpness':('LOW_SHARPNESS', (('laplace_log',-1),('gradient_log',-1),('high_frequency_log',-1))),
    'noise':('EXCESSIVE_NOISE', (('noise_log',1),('high_frequency_log',1))),
    'underexposure':('UNDEREXPOSURE', (('luma_mean',-1),('dark_fraction',1))),
    'overexposure':('OVEREXPOSURE', (('luma_mean',1),('bright_fraction',1))),
    'contrast':('LOW_CONTRAST', (('luma_span',-1),('luma_std',-1))),
    'blocking':('COMPRESSION_ARTIFACTS', (('block_excess_log',1),)),
}
FLOORS={'laplace_log':.08,'gradient_log':.08,'high_frequency_log':.08,'noise_log':.08,
        'luma_mean':.012,'dark_fraction':.004,'bright_fraction':.004,'luma_span':.015,'luma_std':.008,
        'block_excess_log':.04}
TARGETS={
    'sharpness':('blur_px1','blur_px2','blur_fov2'),
    'noise':('develop_noise_001','noise_002','develop_noise_004'),
    'underexposure':('brightness_080','develop_dark_65'),
    'overexposure':('brightness_120','develop_bright_135'),
    'contrast':('develop_contrast_75','develop_contrast_50'),
    'blocking':('develop_jpeg_45','jpeg_70','develop_jpeg_90'),
}


def validate(rgb):
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3:
        raise ValueError('Expected HWC RGB uint8 image')
    if min(rgb.shape[:2])<1 or rgb.shape[0]*rgb.shape[1]>16_000_000:
        raise ValueError('Empty or oversized image')


class Measures:
    def __init__(self,frame):
        if frame.shape!=(512,512,3) or frame.dtype!=np.uint8:
            raise ValueError('Quality feature geometry is RGB uint8 512')
        self.gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY).astype(np.float32)/255.

    @cached_property
    def laplace_log(self):
        v=cv2.Laplacian(self.gray,cv2.CV_32F,ksize=1,borderType=cv2.BORDER_REFLECT_101)
        return float(np.log(np.mean(v*v,dtype=np.float64)+1e-8))

    @cached_property
    def gradient_log(self):
        x=cv2.Sobel(self.gray,cv2.CV_32F,1,0,ksize=3,borderType=cv2.BORDER_REFLECT_101)
        y=cv2.Sobel(self.gray,cv2.CV_32F,0,1,ksize=3,borderType=cv2.BORDER_REFLECT_101)
        return float(np.log(np.mean(x*x+y*y,dtype=np.float64)+1e-8))

    @cached_property
    def high_frequency_log(self):
        smooth=cv2.GaussianBlur(self.gray,(5,5),1.,borderType=cv2.BORDER_REFLECT_101)
        return float(np.log(np.mean((self.gray-smooth)**2,dtype=np.float64)+1e-8))

    @cached_property
    def noise_log(self):
        a,b,c,d=(self.gray[y::2,x::2] for y,x in ((0,0),(0,1),(1,0),(1,1)))
        coarse=.25*(a+b+c+d)
        rough=cv2.Sobel(coarse,cv2.CV_32F,1,0)**2+cv2.Sobel(coarse,cv2.CV_32F,0,1)**2
        # The lower half of coarse-texture energies limits genuine edge contamination.
        hh=.5*(a-b-c+d)
        vals=hh[rough<=np.median(rough)]
        sigma=np.median(np.abs(vals-np.median(vals)))/.67448975
        return float(np.log(sigma+.0005))

    @cached_property
    def luma_mean(self):
        return float(self.gray.mean(dtype=np.float64))

    @cached_property
    def dark_fraction(self):
        return float((self.gray<=.12).mean())

    @cached_property
    def bright_fraction(self):
        return float((self.gray>=.95).mean())

    @cached_property
    def luma_span(self):
        a,b=np.quantile(self.gray,[.05,.95])
        return float(b-a)

    @cached_property
    def luma_std(self):
        return float(self.gray.std(dtype=np.float64))

    @cached_property
    def block_excess_log(self):
        # Artificial encodes start at the image origin. Source resizing or
        # natural texture can change this indicator; it is not a JPEG detector.
        sides=[]
        edge=np.arange(1,512)%8==0
        for a in (self.gray,self.gray.T):
            step=np.abs(np.diff(a,axis=1))
            sides.append((step[:,edge].mean(dtype=np.float64)+.002)/(step[:,~edge].mean(dtype=np.float64)+.002))
        return float(np.log(np.mean(sides)))


def measurements(rgb,names=None,prepared=False):
    validate(rgb)
    frame=rgb if prepared else prepare512(rgb)
    raw=Measures(frame)
    values={k:float(getattr(raw,k)) for k in (names if names is not None else FLOORS)}
    if not np.isfinite(list(values.values())).all():
        raise ValueError('Nonfinite quality measurements')
    return values


def normal_scales(rows):
    profiles={}
    for k,floor in FLOORS.items():
        lo,med,hi=np.quantile([r[k] for r in rows],[.1,.5,.9])
        profiles[k]={'center':float(med),'lower_scale':max(float(med-lo),floor),
                     'upper_scale':max(float(hi-med),floor)}
    return profiles


def directional(value,scale,direction):
    spread=scale['upper_scale' if direction==1 else 'lower_scale']
    return float(max(0., direction*(value-scale['center'])/spread))


def measure_selected(rgb,profile,prepared=False):
    names=sorted({s['feature'] for s in profile['indicators']})
    return measurements(rgb,names,prepared=prepared)


def risks(values,profile):
    detail={f['reason']:directional(values[f['feature']],profile['scales'][f['feature']],f['direction'])
            for f in profile['indicators']}
    if not detail or not np.isfinite(list(detail.values())).all():
        raise ValueError('No usable finite quality score')
    return max(detail.values()),detail
