"""Pre-evaluation transform-only visual/geometry checks; no model predictions."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from inspection.registry import SOURCE,TASK
from baseline.data import load_mask
from robustness.transforms import apply_rgb,annotation,seed_for
from multicategory.state import atomic_json,atomic_file,digest,seal


def main():
    root=Path('outputs/task012/feasibility');root.mkdir(parents=True,exist_ok=False)
    protocol=json.loads(Path('robustness/protocol.json').read_text());task=json.loads((TASK/'manifest.json').read_text());rows=[];geometry_checks=0
    for category in protocol['diagnostics']['categories']:
        names=task['experiments'][category+'/patchcore']['test']
        chosen=[next(p for p in names if ('/good/' in p)==normal) for normal in [True,False]]
        canvas=np.zeros((340,1408,3),np.uint8)
        for row,name in enumerate(chosen):
            with Image.open(SOURCE/'dataset'/name) as image:rgb=np.array(image.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
            tiles=[rgb]
            for j,spec in enumerate(protocol['conditions']):
                out,meta,_=apply_rgb(rgb,spec,seed_for(category,spec['id'],name));tiles.append(out)
                rows.append({'path':name,'input_sha256':digest(SOURCE/'dataset'/name),'condition':spec['id'],'output_rgb_sha256':meta['output_rgb_sha256'],'clipped_low_channels':meta['clipped_low_channels'],'clipped_high_channels':meta['clipped_high_channels']})
            for j,(tile,label) in enumerate(zip(tiles,['original']+[x['id'] for x in protocol['conditions']])):
                small=cv2.resize(cv2.cvtColor(tile,cv2.COLOR_RGB2BGR),(128,128),interpolation=cv2.INTER_AREA)
                y=25+row*155;canvas[y:y+128,j*128:(j+1)*128]=small
                cv2.putText(canvas,label,(j*128+3,y-7),cv2.FONT_HERSHEY_SIMPLEX,.28,(230,230,230),1,cv2.LINE_AA)
        cv2.putText(canvas,category+' first normal/anomaly; transform-only preview, no inference',(4,333),cv2.FONT_HERSHEY_SIMPLEX,.4,(230,230,230),1,cv2.LINE_AA)
        ok,png=cv2.imencode('.png',canvas)
        if not ok:raise ValueError('Preview encoding failed')
        atomic_file(root/(category+'.png'),lambda f:f.write(png.tobytes()))
    for category in task['categories']:
        for name in task['experiments'][category+'/patchcore']['test']:
            mask=load_mask(SOURCE/'dataset',name,256)
            for spec in protocol['conditions']:
                if spec['kind'] in ['rotation','translation']:
                    annotation(mask,spec);geometry_checks+=1
    atomic_json(root/'result.json',{'kind':'Pre-evaluation transform-only feasibility; no model predictions or performance-driven parameter changes','visual_inputs':rows,'all_input_geometric_annotation_checks':geometry_checks,'protocol_sha256':digest('robustness/protocol.json')})
    seal(root,{'kind':'Task012 pre-evaluation transform-only feasibility'})
    print('Transform-only feasibility passed',geometry_checks,'all-image geometric annotation checks',flush=True)


if __name__=='__main__':main()
