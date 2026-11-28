"""Deterministic comparative panels and locked risk-coverage diagnostics."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw

from quality_supervisor.corruption import apply,geometry,prepare512,validity
from quality_supervisor.develop import load
from quality_supervisor.evaluate import frozen_baseline
from quality_supervisor.protocol import CATEGORIES,ROOT,check,finish,freeze,lock,owner,read,source,stage
from spatial_diagnosis.visuals import heatmap,mask_image


def select_examples(c,plan):
    names=plan['categories'][c]['test']
    rows={k:read(ROOT/f'captures/{c}/{k}/result.json')['records'] for k in ('clean',*plan['conditions'])}
    healthy=[i for i,p in enumerate(names) if '/good/' in p]
    defective=[i for i,p in enumerate(names) if '/good/' not in p]
    out={}
    def add(k,i,label):
        out.setdefault((k,i),[]).append(label)
    add('clean',min(healthy,key=names.__getitem__),'fixed clean normal')
    add('clean',min(defective,key=names.__getitem__),'fixed clean defect')
    for pool,title in ((healthy,'normal'),(defective,'defect')):
        false=[i for i in pool if rows['clean'][i]['policy']['quality_status']=='REJECTED']
        if false:
            add('clean',min(false,key=lambda i:(-rows['clean'][i]['policy']['quality_score'],names[i])),
                f'diagnostic clean {title} rejected')
    for k in ('blur_fov2','noise_002','jpeg_70','rotate_p5'):
        add(k,min(defective,key=names.__getitem__),f'fixed first defect with {k}')
    candidates=[(k,i) for k in plan['conditions'] for i,r in enumerate(rows[k]) if r['policy']['quality_status']=='ACCEPTED']
    rejected=[(k,i) for k in plan['conditions'] for i,r in enumerate(rows[k]) if r['policy']['quality_status']=='REJECTED']
    if candidates:
        k,i=min(candidates,key=lambda ki:(rows[ki[0]][ki[1]]['policy']['quality_score'],ki[0],names[ki[1]]))
        add(k,i,'diagnostic lowest risk accepted corruption')
    if rejected:
        k,i=min(rejected,key=lambda ki:(-rows[ki[0]][ki[1]]['policy']['quality_score'],ki[0],names[ki[1]]))
        add(k,i,'diagnostic highest risk rejected corruption')
    return out,rows


def rgb256(u):
    return np.asarray(Image.fromarray(u).resize((256,256),Image.Resampling.BILINEAR))


def panel(path,c,key,i,roles,plan,base,rows):
    truth,maps,raw,cut,_=base
    r=rows[key][i]
    h=rows['clean'][i]
    name=r['path']
    case=plan['conditions'].get(key)
    rgb=prepare512(load(source(name,plan)))
    changed,notes=apply(rgb,case,c,name)
    assert notes['rgb_sha256']==r['acquisition']['rgb_sha256']
    valid=validity(case)
    gt,geo=geometry(truth[i],case,valid,'/good/' not in name)
    common=maps[i] if key=='clean' else np.load(ROOT/f'captures/{c}/{key}/maps.npy',mmap_mode='r')[i]
    upper=2*cut['common']
    tiles=[('Clean RGB',rgb256(rgb)),('Clean frozen map',heatmap(maps[i],upper)),('Clean annotation',mask_image(truth[i])),
           ('Evaluated RGB',rgb256(changed)),('Evaluated frozen map',heatmap(common,upper)),
           ('Evaluated annotation',mask_image(gt))]
    canvas=Image.new('RGB',(3*256,2*279+206),(24,27,32))
    d=ImageDraw.Draw(canvas)
    d.text((5,4),name+' | '+key,fill='white')
    d.text((5,19),', '.join(roles),fill='white')
    for j,(text,im) in enumerate(tiles):
        x,y=(j%3)*256,37+(j//3)*279
        d.text((x+4,y),text,fill='white')
        canvas.paste(Image.fromarray(im),(x,y+16))
    w=r['policy']
    clean=h['policy']
    layout=[
       f"Clean raw / policy = {h['diagnostic_image_decision']} / {clean['operational_decision']} "
       f" | clean quality risk {clean['quality_score']:.3f}",
       f"Evaluated raw diagnostic = {r['diagnostic_image_decision']} ({r['diagnostic_score']:.4f})"
       f" | policy = {w['operational_decision']}",
       f"Quality risk = {w['quality_score']:.3f}, cutoff = {w['quality_threshold']:.3f}"
       f" | reasons = {', '.join(w['reason_codes']) or 'none'}",
       f"Map scale [0, {upper:.3f}] | retained valid pixels = {int(valid.sum())} | cropped GT loss = {geo['lost_gt']}",
    ]
    vals=list(w['quality_measurements'].items())
    for j in range(0,len(vals),3):
        layout.append(' | '.join(f'{k}={v:.4g}' for k,v in vals[j:j+3]))
    if w['operational_decision']=='UNRELIABLE':
        layout.append('Raw prediction shown for offline comparison. No operational segmentation was returned.')
    for j,line in enumerate(layout):
        d.text((8,600+18*j),line,fill='white')
    canvas.save(path)
    return {'source':name,'condition':key,'roles':roles,'rgb_sha256':notes['rgb_sha256'],
            'operational_decision':w['operational_decision'],'map_scale':[0,upper]}


def curves_plot(path,data):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    panels=('clean','blur_px1','blur_px2','blur_fov2','noise_002','jpeg_70','rotate_p5')
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    for k in panels:
        trace=data[k]['risk_coverage']
        p=[x for x in trace['points'] if x['accepted_risk'] is not None]
        locked=trace['locked']
        for ax,key in zip(axes,('accepted_risk','full_defect_detection'),strict=True):
            line,=ax.plot([x['coverage'] for x in p],[x[key] for x in p],label=k,linewidth=1.3)
            if locked[key] is not None:
                ax.scatter([locked['coverage']],[locked[key]],color=line.get_color(),s=22,zorder=4)
    for ax,label in zip(axes,('Error on accepted images','Detected defects / all source defects'),strict=True):
        ax.set(xlabel='Coverage',ylabel=label,xlim=(0,1.01),ylim=(0,1.01))
        ax.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    fig.suptitle('Retrospective risk and coverage | dots show frozen operating points')
    fig.savefig(path,dpi=145)
    plt.close(fig)


def main():
    cv2.setNumThreads(1)
    with lock():
        plan=freeze()
        check(ROOT/'analysis/summary',owner('aggregate-reliability'))
        ident=owner('deterministic-visual-evidence')
        final,temp=stage('visualizations',ident)
        if temp is None:
            return
        panels={}
        for c in CATEGORIES:
            base=frozen_baseline(c,plan['categories'][c]['test'])
            picks,rows=select_examples(c,plan)
            location=temp/c
            location.mkdir()
            panels[c]=[]
            for k,i in picks:
                p=location/f'{k}-{i:04d}.png'
                s=panel(p,c,k,i,picks[k,i],plan,base,rows)
                panels[c].append({**s,'file':str(p.relative_to(temp))})
        curves_plot(temp/'risk-coverage.png',read(ROOT/'analysis/summary/result.json')['conditions'])
        finish(final,temp,ident,{'panels':panels,'number_of_panels':sum(map(len,panels.values())),
           'selection':'First lexical normal and defect, first defect per fixed corruption; labeled highest-risk clean normal and defect rejections, highest-risk rejected and lowest-risk accepted corruptions. Qualifying absent roles omitted.',
           'risk_plot':'risk-coverage.png'})
        print('VISUAL EVIDENCE SEALED',flush=True)


if __name__=='__main__':
    main()
