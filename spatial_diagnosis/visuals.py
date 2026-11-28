"""Deterministic, native-coordinate comparative views of sealed captures."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from inspection.registry import SOURCE


def choose(rows):
    defects = [r for r in rows if r['ground_truth_pixels']]
    return {
        'normal':min(r['path'] for r in rows if not r['ground_truth_pixels']),
        'smallest GT':min(defects,key=lambda r:(r['ground_truth_pixels'],r['path']))['path'],
        'largest GT':min(defects,key=lambda r:(-r['ground_truth_pixels'],r['path']))['path'],
        'highest baseline FP':min(defects,key=lambda r:(-r['fp'],r['path']))['path'],
    }


def heatmap(scores, upper):
    values = np.rint(np.clip(scores/upper,0,1)*255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(values, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def mask_image(mask):
    return np.repeat((mask.astype(np.uint8)*255)[...,None],3,axis=2)


def error_image(rgb, gt, prediction):
    base = np.rint(rgb*.4).astype(np.uint8)
    base[gt&prediction] = (40,220,75)
    base[~gt&prediction] = (255,65,60)
    base[gt&~prediction] = (55,130,255)
    return base


def panels(directory, category, arrays, baseline_rows, capture):
    destination = Path(directory)/category
    destination.mkdir(parents=True,exist_ok=True)
    names = capture['paths']
    record = {}
    for role,name in choose(baseline_rows).items():
        record.setdefault(name,[]).append(role)
    cut = capture['frozen_thresholds']['pixel']
    calibrated = capture['calibrated_thresholds']
    indices = [names.index(name) for name in record]
    sample = {key:arrays[key][indices] for key in ('gt','native','baseline','bilinear','sigma0','sigma1','sigma2')}
    receipts = []
    for j,(name,roles) in enumerate(record.items()):
        with Image.open(SOURCE/'dataset'/name) as original:
            image = np.array(original.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
        gt = sample['gt'][j].astype(bool)
        pred = sample['baseline'][j]>cut
        native = np.repeat(np.repeat(sample['native'][j],8,axis=0),8,axis=1)
        tiles = [
            ('Image 256 x 256',image), ('GT',mask_image(gt)), ('Native scores, 32 x 32',heatmap(native,2*cut)),
            ('Nearest before smoothing',heatmap(sample['sigma0'][j],2*cut)),
            ('Final baseline scores',heatmap(sample['baseline'][j],2*cut)),
            ('Baseline errors: TP green, FP red, FN blue',error_image(image,gt,pred)),
            ('Baseline nearest, sigma 4',mask_image(pred)),
            ('Bilinear, sigma 4, recalibrated',mask_image(sample['bilinear'][j]>calibrated['bilinear'])),
            ('Nearest, sigma 0, recalibrated',mask_image(sample['sigma0'][j]>calibrated['sigma0'])),
            ('Nearest, sigma 1, recalibrated',mask_image(sample['sigma1'][j]>calibrated['sigma1'])),
            ('Nearest, sigma 2, recalibrated',mask_image(sample['sigma2'][j]>calibrated['sigma2'])),
            ('Nearest, sigma 0, frozen cutoff',mask_image(sample['sigma0'][j]>cut)),
        ]
        canvas = Image.new('RGB',(1536,630),(26,28,33))
        draw = ImageDraw.Draw(canvas)
        draw.text((8,8),name+' | '+', '.join(roles),fill='white')
        for i,(label,data) in enumerate(tiles):
            x,y=(i%6)*256,34+(i//6)*278
            draw.text((x+4,y),label,fill='white')
            canvas.paste(Image.fromarray(data),(x,y+18))
        draw.text((8,600),f'Score scale shared within this panel: 0 to {2*cut:.7g}. Binary masks use strict >. '
                  'MVTec AD, Copyright 2019 MVTec Software GmbH, CC BY-NC-SA 4.0.',fill='white')
        path = destination/f'{indices[j]:04d}.png'
        canvas.save(path)
        receipts.append({'path':name,'roles':roles,'file':str(path.relative_to(directory)),
                         'score_scale':[0,2*cut],'baseline_threshold':cut,'variant_thresholds':calibrated})
    return receipts


def plot_curves(path, category, variants, frozen):
    import matplotlib

    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    figure, (pr, iou) = plt.subplots(1,2,figsize=(10,4))
    for name,result in variants.items():
        if name == 'nearest':
            continue
        curve = result['curve']
        points = [p for p in curve['pr'] if p['precision'] is not None]
        if not points:
            raise ValueError('PR curve has no defined points')
        line, = pr.plot([p['recall'] for p in points],[p['precision'] for p in points],label=name)
        color = line.get_color()
        sweep = curve['iou_sweep']
        iou.plot([p['threshold']/frozen for p in sweep],[p['iou'] for p in sweep],color=color)
        for key, marker in (('frozen','x'),('calibrated','o')):
            point = curve['operating_points'][key]
            if point['precision'] is not None:
                pr.scatter(point['recall'],point['precision'],color=color,marker=marker,s=15)
            iou.scatter(point['threshold']/frozen,point['iou'],color=color,marker=marker,s=15)
    pr.set(xlabel='Pixel recall',ylabel='Pixel precision',xlim=(0,1.02),ylim=(0,1.02))
    iou.set(xlabel='Threshold / frozen baseline cutoff',ylabel='Pooled pixel IoU')
    pr.legend(fontsize=8)
    figure.suptitle(f'{category.title()} | Retrospective test-label curves | × frozen, ○ normal-calibrated')
    figure.tight_layout()
    figure.savefig(path,dpi=120)
    plt.close(figure)
