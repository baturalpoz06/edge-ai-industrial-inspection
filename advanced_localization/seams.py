"""Quantify seam corridors and multiple predicted components on aligned proxies."""
import numpy as np
from scipy.ndimage import label

from advanced_localization.development import avail,load
from advanced_localization.maps import calibrate,raster
from advanced_localization.protocol import CATEGORIES,ROOT,RULES
from multicategory.state import atomic_json


def main():
    if set(avail(('tile','r768')))!={'tile','r768'}:
        atomic_json(ROOT/'seams.json',{'status':'BLOCKED','reason':'Missing tiled or full-image development grid'})
        return
    coords=np.arange(256)
    band=np.min(np.abs(coords[None]-np.array([64,128,192])[:,None]),axis=0)<=4
    corridor=band[:,None]|band
    result={}
    rule=RULES['base']
    for c in CATEGORIES:
        result[c]={}
        for name in ('tile','r768'):
            meta,maps,gt=load(c,name)
            scores=np.stack([raster(g,256,4) for g in maps])
            normalcal=np.array([r['role']=='calibration' for r in meta])
            validated=np.array([r['role']=='validation' for r in meta])
            synthetic=np.array([r['role']=='synthetic' for r in meta])
            pred=scores>calibrate(scores[normalcal],rule)
            components=[]
            for m,g in zip(pred[synthetic],gt[synthetic],strict=True):
                cc,_=label(m,structure=np.ones((3,3),np.uint8))
                components.append(int(len(set(cc[g])-{0})))
            result[c][name]={'normal_fpr_seam_corridor':float(pred[validated][:,corridor].mean()),
                              'normal_fpr_elsewhere':float(pred[validated][:,~corridor].mean()),
                              'multiple_components_touching_same_synthetic_gt':sum(i>1 for i in components),
                              'synthetic_count':len(components)}
    atomic_json(ROOT/'seams.json',{'status':'COMPLETE','categories':result,
                 'scope':'Common-grid corridors within four pixels of tile starts/ends (64,128,192); full 768 uses the same corridors. Fragmented components are a proxy, not an instance-label duplicate rate.'})


if __name__=='__main__':
    main()
