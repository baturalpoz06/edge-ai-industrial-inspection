"""Score maps, normal calibration, and bounded spatial refinements."""
import cv2
import numpy as np
from scipy import ndimage

from baseline.metrics import normal_threshold
from spatial_diagnosis.metrics import mask_metrics


def raster(grid, side, sigma):
    if grid.ndim!=2 or grid.shape[0]!=grid.shape[1]:
        raise ValueError('Expected square patch lattice')
    indices=np.arange(side)*len(grid)//side
    result=grid[indices[:,None],indices]
    return ndimage.gaussian_filter(result,sigma,mode='mirror',truncate=4) if sigma else result


def gray_frame(rgb,side):
    return cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(side,side),interpolation=cv2.INTER_AREA).astype(np.float32)/255


def edge_blend(score, guide):
    side=score.shape[0]
    sr=np.pad(score,1,mode='reflect')
    gd=np.pad(guide,1,mode='reflect')
    output=np.zeros_like(score)
    mass=np.zeros_like(score)
    for y in range(3):
        for x in range(3):
            weights=np.exp(-.5*((gd[y:y+side,x:x+side]-guide)/.10)**2-(abs(y-1)+abs(x-1))*.65)
            mass+=weights
            output+=weights*sr[y:y+side,x:x+side]
    return output/mass


def normal_scale(maps):
    p50,p95=np.quantile(maps,[.50,.95])
    if not (np.isfinite(p50) and p95>p50):
        raise ValueError('Degenerate development normal scale')
    return [float(p50),float(p95-p50)]


def score_map(grids,weights,scales,side,rule,guide=None):
    if len(grids)==1:
        score=raster(grids[0],side,rule['sigma'])
    else:
        score=np.zeros((side,side),np.float32)
        for grid,weight,(shift,scale) in zip(grids,weights,scales,strict=True):
            score+=weight*(raster(grid,side,rule['sigma'])-shift)/scale
    return edge_blend(score,guide) if rule.get('edge') else score


def calibrate(scores,rule):
    return normal_threshold([float(m.max()) for m in scores],rule['quantile'])


def mask(score,cut,rule):
    above=score>cut
    if rule['mask']=='hysteresis':
        lower=cut-abs(cut)*(1-rule['low_ratio'])
        return ndimage.binary_propagation(above,mask=score>lower)
    if rule['mask']=='closing':
        # Preserve all high-score seeds, including small or border components.
        return above|ndimage.binary_closing(above)
    return above


def proxy_summary(gt,predicted):
    output=mask_metrics(gt,predicted)
    areas=gt.sum(axis=(1,2))
    small=(areas>0)&(areas<=256)
    normal=areas==0
    output['small']=mask_metrics(gt[small],predicted[small])
    output['normal']=mask_metrics(gt[normal],predicted[normal])
    return output
