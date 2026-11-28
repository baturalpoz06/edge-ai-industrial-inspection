"""Fixed common-coordinate PatchCore resolution comparison panels."""

import numpy as np
from PIL import Image, ImageDraw

from inspection.registry import SOURCE
from spatial_diagnosis.visuals import error_image, heatmap, mask_image


def render(root, category, selected, selection, gt, samples):
    directory = root/category
    directory.mkdir(parents=True)
    records = []
    for index,(name, mask) in enumerate(zip(selected,gt,strict=True)):
        with Image.open(SOURCE/'dataset'/name) as image:
            rgb = np.asarray(image.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
        roles = [role for role,path in selection.items() if path==name]
        canvas = Image.new('RGB',(1280,936),(27,30,36))
        draw = ImageDraw.Draw(canvas)
        draw.text((8,8),f'{name} | '+', '.join(roles),fill='white')
        tiles = [(0,0,'Original, common frame',rgb),(0,1,'GT nearest, 256 x 256',mask_image(mask))]
        for col,(size,(array,cut)) in enumerate(samples.items(),start=2):
            prediction = array[index]>cut
            tiles.extend((
                (0,col,f'{size} scores / own common cutoff',heatmap(array[index]/cut,2)),
                (1,col,f'{size} strict threshold mask',mask_image(prediction)),
                (2,col,f'{size} pixel errors',error_image(rgb,mask,prediction)),
            ))
        for row,col,label,pixels in tiles:
            x,y=col*256,34+row*281
            draw.text((x+5,y),label,fill='white')
            canvas.paste(Image.fromarray(pixels),(x,y+19))
        draw.text((8,340),'Common coordinates: 256 x 256',fill='white')
        draw.text((8,363),'Distances are divided by each model cutoff.',fill='white')
        draw.text((8,386),'Heatmap scale: 0 to 2. Cutoff: 1.',fill='white')
        draw.text((8,417),'TP green / FP red / FN blue',fill='white')
        draw.text((8,902),'MVTec AD, Copyright 2019 MVTec Software GmbH. CC BY-NC-SA 4.0.',fill='white')
        file = directory/f'{index:02d}.png'
        canvas.save(file)
        records.append({'path':name,'roles':roles,'file':str(file.relative_to(root)),
                        'thresholds':{str(size):cut for size,(_,cut) in samples.items()}})
    return records
