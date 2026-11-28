"""Publication of fixed examples and explicitly labeled outcome diagnostics."""
import numpy as np
from PIL import Image,ImageDraw
from spatial_diagnosis.visuals import error_image,heatmap,mask_image


def choose(names,baseline,details):
    truth=[i for i,r in enumerate(baseline['256']) if r['ground_truth_pixels']]
    normal=[i for i,r in enumerate(baseline['256']) if not r['ground_truth_pixels']]
    quality=details['quality']
    paired=quality['paired_vs_512']
    a=quality['rows']
    return {
        'fixed first normal':min(normal,key=lambda i:names[i]),
        'fixed smallest GT':min(truth,key=lambda i:(a[i]['ground_truth_pixels'],names[i])),
        'fixed largest GT':min(truth,key=lambda i:(-a[i]['ground_truth_pixels'],names[i])),
        'diagnostic largest IoU gain vs 512':min(truth,key=lambda i:(-paired[i]['iou'],names[i])),
        'diagnostic largest recall loss vs 512':min(truth,key=lambda i:(paired[i]['recall'],names[i])),
        'diagnostic most normal FP':min(normal,key=lambda i:(-a[i]['fp'],names[i])),
        'diagnostic lowest quality IoU':min(truth,key=lambda i:(a[i]['iou'],-a[i]['fp'],names[i])),
    }


def bounds(gt):
    if not gt.any():
        return (96,96,160,160)
    y,x=np.nonzero(gt)
    size=max(32,int(max(y.max()-y.min(),x.max()-x.min())+16))
    size=min(256,size)
    cx,cy=int((x.min()+x.max())//2),int((y.min()+y.max())//2)
    left=max(0,min(256-size,cx-size//2))
    top=max(0,min(256-size,cy-size//2))
    return (left,top,left+size,top+size)


def render(root,c,names,gt,arrays,detailed,baseline,rgb_for):
    dest=root/c
    dest.mkdir(parents=True)
    selected={}
    for role,i in choose(names,baseline,detailed).items():
        selected.setdefault(i,[]).append(role)
    record=[]
    for i,roles in selected.items():
        rgb=np.asarray(Image.fromarray(rgb_for(names[i])).resize((256,256),Image.Resampling.BILINEAR))
        mask=gt[i]
        canvas=Image.new('RGB',(256*(len(arrays)+2),1150),(26,28,31))
        draw=ImageDraw.Draw(canvas)
        draw.text((8,8),names[i]+' | '+', '.join(roles),fill='white')
        crop=bounds(mask)
        tiles=[(0,0,'Original RGB',rgb),(0,1,'Ground truth',mask_image(mask)),
               (3,0,'Magnified original',np.asarray(Image.fromarray(rgb).crop(crop).resize((256,256),Image.Resampling.NEAREST))),
               (3,1,'Magnified GT',np.asarray(Image.fromarray(mask_image(mask)).crop(crop).resize((256,256),Image.Resampling.NEAREST)))]
        for col,(n,(scores,preds,cut)) in enumerate(arrays.items(),2):
            signed=scores[i]/max(abs(cut),1e-12)
            error=error_image(rgb,mask,preds[i])
            zoom=np.asarray(Image.fromarray(error).crop(crop).resize((256,256),Image.Resampling.NEAREST))
            tiles.extend([(0,col,f'{n} score / absolute cutoff',heatmap(signed,2)),
                          (1,col,f'{n} mask',mask_image(preds[i])),
                          (2,col,f'{n} TP / FP / FN',error),(3,col,f'{n} magnified errors',zoom)])
        for r,col,title,a in tiles:
            x,y=256*col,33+277*r
            draw.text((x+4,y),title,fill='white')
            canvas.paste(Image.fromarray(a),(x,y+17))
        draw.text((8,350),'Scores clipped to 0–2 display units.',fill='white')
        draw.text((8,375),'TP green / FP red / FN blue.',fill='white')
        draw.text((8,400),'All tiles share 256-square evaluation geometry.',fill='white')
        file=dest/f'{i:04d}.png'
        canvas.save(file)
        record.append({'path':names[i],'roles':roles,'png':str(file.relative_to(root)),'zoom_xyxy':crop})
    return record
