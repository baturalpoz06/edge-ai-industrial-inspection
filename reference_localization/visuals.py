"""Deterministic common-grid panels with a traceable local match."""
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from inspection.service import decode
from spatial_diagnosis.visuals import error_image,heatmap,mask_image
from reference_localization.fine import OFFSETS
from reference_localization.protocol import source


def selections(c, rows, data):
    normals = [i for i,r in enumerate(rows['A']) if not r['ground_truth_pixels']]
    defects = [i for i,r in enumerate(rows['A']) if r['ground_truth_pixels']]
    names = [r['path'] for r in rows['A']]
    output = {'fixed normal':min(normals,key=names.__getitem__),
              'fixed smallest defect':min(defects,key=lambda i:(rows['A'][i]['ground_truth_pixels'],names[i])),
              'diagnostic most A normal FP':min(normals,key=lambda i:(-rows['A'][i]['fp'],names[i])),
              'diagnostic least A recall':min(defects,key=lambda i:(rows['A'][i]['recall'],names[i]))}
    deltas = {i:rows['C'][i]['iou']-rows['B'][i]['iou'] for i in defects}
    output['diagnostic best C minus B IoU'] = min(defects,key=lambda i:(-deltas[i],names[i]))
    output['diagnostic worst C minus B IoU'] = min(defects,key=lambda i:(deltas[i],names[i]))
    output['diagnostic lowest best reference cosine'] = min(range(len(names)),key=lambda i:(data[i]['global_cosine'][0],names[i]))
    missed = [i for i in defects if rows['A'][i]['tp']==0]
    if missed:
        output['diagnostic completely missed by A'] = min(missed,key=names.__getitem__)
    for label in {'bottle':('contamination',),'leather':('color','fold'),'carpet':('color','thread'),'screw':('thread_side','scratch_head')}[c]:
        matches = [i for i in defects if names[i].split('/')[2]==label]
        if matches:
            output[f'fixed first {label}'] = min(matches,key=names.__getitem__)
    result = {}
    for name,i in output.items():
        result.setdefault(i,[]).append(name)
    return result


def tile_rgb(path,plan):
    return np.asarray(Image.fromarray(decode(source(path,plan))).resize((256,256),Image.Resampling.BILINEAR))


def annotated(rgb,y,x):
    a = Image.fromarray(rgb.copy())
    dr = ImageDraw.Draw(a)
    dr.rectangle((max(0,x-7),max(0,y-7),min(255,x+7),min(255,y+7)),outline=(0,255,255),width=2)
    return np.asarray(a)


def render(dest,c,plan,gt,maps,cuts,rows,data,params):
    directory = dest/c
    directory.mkdir(parents=True)
    records = []
    for i,roles in selections(c,rows,data).items():
        name = rows['A'][i]['path']
        rgb = tile_rgb(name,plan)
        y,x = np.unravel_index(int(np.argmax(maps['D'][i])),(128,128))
        code = int(maps['winner'][i,y,x])
        j,offset = divmod(code,len(OFFSETS))
        dy,dx = OFFSETS[offset]
        qy,qx = int(y)*2,int(x)*2
        ry,rx = int(y+dy)*2,int(x+dx)*2
        images = [tile_rgb(p,plan) for p in data[i]['references']]
        center = [(f'Reference {k+1} | {p.split("/")[-1]}',
                   annotated(a,ry,rx) if k==j else a) for k,(p,a) in enumerate(zip(data[i]['references'],images,strict=True))]
        group = [('Query RGB | marked at max D',annotated(rgb,qy,qx)),('Ground truth',mask_image(gt[i]))]
        for a in 'ABC':
            m = maps[a][i]
            p = m>cuts[a]
            width = params['diagnostic_deltas'][a]
            s = (m-cuts[a])/width
            group.extend([(f'{a} score | cutoff at center',heatmap(np.clip(s+2,0,4),4)),
                          (f'{a} binary mask',mask_image(p)),(f'{a} errors | TP / FP / FN',error_image(rgb,gt[i],p))])
        for a in 'LD':
            s = (maps[a][i]-params['scaling'][a]['median'])/params['scaling'][a]['scale']
            s = s.repeat(2,0).repeat(2,1)
            group.append((f'{a} standardized signal',heatmap(np.clip(s+2,0,4),4)))
        group.extend(center)
        canvas = Image.new('RGB',(5*256,4*280+43),(24,27,32))
        draw = ImageDraw.Draw(canvas)
        draw.text((6,5),name+' | '+', '.join(roles),fill='white')
        draw.text((6,20),f'Max-D query ({int(y)},{int(x)}) selected reference {j+1}, offset ({dy},{dx}). '
                  'Score visual scale -2 to +2. TP green FP red FN blue.',fill='white')
        for k,(tag,a) in enumerate(group):
            x0,y0=(k%5)*256,43+(k//5)*280
            draw.text((x0+4,y0+2),tag,fill='white')
            canvas.paste(Image.fromarray(a),(x0,y0+20))
        out = directory/f'{i:04d}.png'
        canvas.save(out)
        records.append({'image':name,'roles':roles,'file':str(out.relative_to(dest)),'refs':data[i]['references'],
                        'global_cosines':data[i]['global_cosine'],'local_trace':{'query':[int(y),int(x)],
                            'reference_index':j,'offset':[dy,dx]},'score_limits_z':[-2,2]})
    return records
