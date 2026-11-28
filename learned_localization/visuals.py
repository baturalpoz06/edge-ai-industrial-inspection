"""Fixed small/weak examples and explicitly labeled retrospective failures."""
from PIL import Image,ImageDraw
import numpy as np
from advanced_localization.visuals import bounds
from spatial_diagnosis.visuals import error_image,heatmap,mask_image


def selected(c,names,baseline,paired,rows):
    good=[i for i,r in enumerate(baseline) if not r['ground_truth_pixels']]
    defect=[i for i,r in enumerate(baseline) if r['ground_truth_pixels']]
    fixed={'bottle':'contamination','carpet':'color','leather':'color','screw':'scratch_head'}[c]
    examples={
        'fixed normal':min(good,key=lambda i:names[i]),
        'fixed smallest GT':min(defect,key=lambda i:(baseline[i]['ground_truth_pixels'],names[i])),
        'diagnostic weak reference recall':min(defect,key=lambda i:(baseline[i]['recall'],names[i])),
        'diagnostic maximum baseline FP':min(defect,key=lambda i:(-baseline[i]['fp'],names[i])),
        'diagnostic most finalist normal FP':min(good,key=lambda i:(-rows[i]['fp'],names[i])),
        'diagnostic largest recall gain':min(defect,key=lambda i:(-paired[i]['recall'],names[i])),
        'diagnostic largest recall regression':min(defect,key=lambda i:(paired[i]['recall'],names[i])),
        'diagnostic worst finalist IoU':min(defect,key=lambda i:(rows[i]['iou'],-rows[i]['fp'],names[i])),
    }
    typed=[i for i in defect if names[i].split('/')[2]==fixed]
    if typed:
        examples[f'fixed first {fixed}']=min(typed,key=lambda i:names[i])
    return examples


def render(root,c,names,gt,arrays,baseline,transfer,rgb_for):
    dest=root/c
    dest.mkdir(parents=True)
    groups={}
    roles=selected(c,names,baseline,transfer['paired'],transfer['rows'])
    for role,i in roles.items():
        groups.setdefault(i,[]).append(role)
    records=[]
    for i,role in groups.items():
        rgb=np.asarray(Image.fromarray(rgb_for(names[i])).resize((256,256),Image.Resampling.BILINEAR))
        truth=gt[i]
        canvas=Image.new('RGB',(256*(len(arrays)+2),1150),(27,29,34))
        draw=ImageDraw.Draw(canvas)
        draw.text((8,7),names[i]+' | '+', '.join(role),fill='white')
        crop=bounds(truth)
        original_gt=mask_image(truth)
        def zoom(a):
            return np.asarray(Image.fromarray(a).crop(crop).resize((256,256),Image.Resampling.NEAREST))
        tiles=[(0,0,'Input RGB',rgb),(0,1,'GT on common grid',original_gt),
               (3,0,'Magnified RGB',zoom(rgb)),(3,1,'Magnified GT',zoom(original_gt))]
        for col,(label,(scores,cut)) in enumerate(arrays.items(),2):
            pred=scores[i]>cut
            diagnostic=error_image(rgb,truth,pred)
            tiles.extend(((0,col,f'{label} score / cutoff',heatmap(scores[i]/max(abs(cut),1e-8),2)),
                          (1,col,f'{label} thresholded mask',mask_image(pred)),
                          (2,col,f'{label} errors',diagnostic),(3,col,f'{label} magnified errors',zoom(diagnostic))))
        for y,x,title,array in tiles:
            top,left=33+277*y,256*x
            draw.text((left+4,top),title,fill='white')
            canvas.paste(Image.fromarray(array),(left,top+17))
        draw.text((7,340),'Score scale 0 to 2, cutoff at 1.',fill='white')
        draw.text((7,365),'TP green / FP red / FN blue.',fill='white')
        draw.text((7,390),'Retrospective. Error examples are labeled.',fill='white')
        path=dest/f'{i:04d}.png'
        canvas.save(path)
        records.append({'path':names[i],'roles':role,'file':str(path.relative_to(root)),'zoom_xyxy':crop})
    return records
