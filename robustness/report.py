"""Accurate partial/final descriptive report; never selects protocol or runs inference."""
import argparse
import datetime
import json
from pathlib import Path
import numpy as np
from robustness.metrics import macro
from multicategory.state import atomic_json,atomic_file,tree_bytes,digest,Inconsistent


def read(path):return json.loads(Path(path).read_text())


def generate(root):
    generated=datetime.datetime.now(datetime.UTC).isoformat()
    root=Path(root);manifest=read(root/'manifest.json') if (root/'manifest.json').exists() else None
    protocol=manifest['protocol'] if manifest else read('robustness/protocol.json')
    manifest_hash=digest(root/'manifest.json') if manifest else None
    if manifest and digest(root/'frozen/manifest.json')!=manifest_hash:raise Inconsistent('Report frozen manifest mismatch')
    categories=list(manifest['categories']) if manifest else 'bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper'.split()
    ids=['clean']+[x['id'] for x in protocol['conditions']];matrix={};results={};completed=0
    for c in categories:
        matrix[c]={}
        for k in ids:
            p=root/'conditions'/c/k
            if (p/'receipt.json').exists():
                receipt=read(p/'receipt.json')
                if any(receipt.get(key)!=value for key,value in {'manifest_sha256':manifest_hash,'category':c,'condition':k}.items()):raise Inconsistent('Report receipt owner mismatch')
                for name in ['result.json','rows.json']:
                    a=receipt['artifacts'].get(name)
                    if a is None or (p/name).stat().st_size!=a['bytes'] or digest(p/name)!=a['sha256']:raise Inconsistent('Report compact artifact mismatch: '+str(p/name))
                matrix[c][k]='COMPLETED';completed+=1;results[c+'/'+k]=read(p/'result.json')
            else:
                status=root/'status'/c/(k+'.json');matrix[c][k]=read(status)['status'] if status.exists() else 'NOT_STARTED'
    summaries={};targeted=[]
    for k in ids[1:]:
        rows=[]
        for c in categories:
            if c+'/'+k not in results:continue
            q=results[c+'/'+k];i=q['source_annotation_image'];t=i['threshold'];eligible=q['eligible_image'];matched=q['matched_clean_image']
            raw=read(root/'conditions'/c/k/'rows.json')
            rows.append({'category':c,'fpr':t['fpr'],'recall':t['recall'],'image_auroc':i['ranking']['auroc'],'image_ap':i['ranking']['average_precision'],
                'flip_rate':i['decision_flip_rate'],'score_delta':i['score_delta']['mean'],'area_delta':q['full_frame_positive_area_delta']['mean'],
                'pixel_auroc':q['pixel_perturbed']['auroc'],'pixel_ap':q['pixel_perturbed']['average_precision'],
                'matched_clean_pixel_auroc':q['pixel_matched_clean']['auroc'],'matched_clean_pixel_ap':q['pixel_matched_clean']['average_precision'],
                'micro_iou':q['pixel_perturbed_confusion']['iou'],'matched_clean_micro_iou':q['pixel_matched_clean_confusion']['iou'],
                'micro_dice':q['pixel_perturbed_confusion']['dice'],'matched_clean_micro_dice':q['pixel_matched_clean_confusion']['dice'],
                'anomalous_macro_iou':q['anomalous_image_iou']['mean'] if q['anomalous_image_iou'] else None,
                'matched_clean_anomalous_macro_iou':q['matched_clean_anomalous_image_iou']['mean'] if q['matched_clean_anomalous_image_iou'] else None,
                'new_normal_false_alarms':i['new_normal_false_alarms'],'persistent_normal_false_alarms':i['persistent_normal_false_alarms'],
                'new_anomalous_misses':i['new_anomalous_misses'],'predicted_normal_to_anomaly':i['predicted_normal_to_anomaly'],'predicted_anomaly_to_normal':i['predicted_anomaly_to_normal'],
                'eligible_images':q['eligible_images'],'excluded_anomalous_images':q['excluded_anomalous_images'],'known_crop_loss_images':q['known_crop_loss_images'],
                'mean_stress_frame_ms':q['timings']['stress_frame_ms']['mean'],'mean_model_ms':q['timings']['model_ms']['mean'],
                'eligible_recall':eligible['threshold']['recall'],'matched_clean_eligible_recall':matched['threshold']['recall'],
                'images_with_new_saturation':sum((r['transform']['new_saturated_pixels'] or 0)>0 for r in raw) if raw[0]['transform']['new_saturated_pixels'] is not None else None,
                'images_with_new_clipping':sum((r['transform']['new_clipped_pixels'] or 0)>0 for r in raw) if raw[0]['transform']['new_clipped_pixels'] is not None else None})
            if c in protocol['diagnostics']['categories']:
                groups={}
                for name,label,pred in [('source_normal_clean_negative',0,False),('source_normal_clean_positive',0,True),('source_anomaly_clean_positive',1,True),('source_anomaly_clean_negative',1,False)]:
                    subset=[r for r in raw if r['label']==label and r['clean_decision']==pred]
                    groups[name]={'count':len(subset),'mean_score_delta':float(np.mean([r['score']-r['clean_score'] for r in subset])) if subset else None,'flips':sum(r['decision']!=r['clean_decision'] for r in subset),'mean_area_delta':float(np.mean([r['area']-r['clean_area'] for r in subset])) if subset else None}
                targeted.append({'category':c,'condition':k,'groups':groups,'mean_score_delta_source_normal':float(np.mean([r['score']-r['clean_score'] for r in raw if r['label']==0])),'mean_score_delta_source_anomaly':float(np.mean([r['score']-r['clean_score'] for r in raw if r['label']==1])),'mean_excluded_roi_fraction':float(np.mean([1-r['valid_pixels']/65536 for r in raw]))})
        keys=['fpr','recall','image_auroc','image_ap','flip_rate','score_delta','area_delta','pixel_auroc','pixel_ap','matched_clean_pixel_auroc','matched_clean_pixel_ap','micro_iou','matched_clean_micro_iou','micro_dice','matched_clean_micro_dice','anomalous_macro_iou','matched_clean_anomalous_macro_iou']
        summaries[k]={'categories':rows,'macro':macro(rows,keys)}
    atomic_json(root/'summary.json',{'generated_at_utc':generated,'completed':completed,'target':165,'matrix':matrix,'conditions':summaries,
        'targeted_diagnostics':targeted,'scope':'Retrospective source-annotation-conditioned stress analysis; equal category weighting; transformed copies are not independent new samples'})
    state='MATRIX COMPLETE; final audit/review pending' if completed==165 else 'PARTIAL'
    finalization=root/'finalization.json'
    if completed==165 and finalization.exists() and read(finalization).get('verified_complete') is True:state='COMPLETED'
    text=f'''# Task 012 — PatchCore robustness stress test

Status: **{state}**, {completed}/165 category-condition records. Snapshot UTC: {generated}. This is a retrospective,
exploratory synthetic stress test on already-observed MVTec images. It is not
independent prospective validation, measured industrial domain shift or certification.
No resulting model, cutoff, preprocessing or severity selection is authorized.

{(root/'executive-summary.md').read_text() if (root/'executive-summary.md').exists() else ''}

## Frozen design and provenance

Fifteen frozen Task 007 PatchCore category models; 1,725 original test images
(467 source normals,1,258 source anomalies). Ten fixed perturbations: brightness
0.80/1.20; Gaussian blur sigma1/2pixels; rotations+5/-5degrees; horizontal translations
+4/-4pixels; pre-clipping Gaussian noise std0.02 in[0,1] RGB code-value units; JPEG quality70. Fifteen clean references
reuse retained predictions;150stress conditions require17,250new predictions.
No all-clean reevaluation is planned. Small deterministic parity uses one original
normal and one anomaly per category at prespecified absolute1e-5 score/map tolerance.
All15parity gates precede any perturbed inference. Ten warmup calls per category
use the first frozen fitting normal, separate from quality metrics.

Order: original RGB decode→PIL bilinear256resize/no crop→one perturbation→unchanged
float32/ImageNet service normalization. Frozen image/pixel thresholds use strict`>`.
The protocol, input/model/software/source identities are frozen before outcomes.
Brightness multiplies stored RGB code values, not calibrated physical illuminance; clipped/rounded noise is no longer unbounded Gaussian. Current manifest: {'outputs/task012/frozen/manifest.json' if manifest else 'not frozen yet'}.

Geometric RGB uses LINEAR/REFLECT101, masks NEAREST/CONSTANT0. All geometric
rasters use one320canvas(offset32), cropped32:288, avoiding an observed pre-evaluation
OpenCV direct256-vs-expanded NN one-pixel rounding discrepancy. Requested parameters
were unchanged. Failed initial feasibility output remains archived. ValidROI comes
from warped LINEAR ones exactly1; reflected/partial padding is excluded from pixel
metrics, but can still affect CNN receptive fields and image scores.

All-image image metrics are source-annotation-conditioned descriptive bookkeeping.
A separate annotation-supported/geometry-eligible subset excludes source anomalies
with empty original256NN GT or any lost/empty/outside-valid transformed support.
Photometric masks remain geometrically fixed; semantic visibility is unverified.
New post-uint8 saturation and separate brightness/noise pre-clipping excursions are
recorded; geometric new-saturation fields are not applicable. No clipping-based
photometric cohort selection is used.

Pixel AUROC/AP use exact tied float32 sufficient-statistic histograms on eligible
images/validROI. Matched comparator is a LINEAR-transported saved-clean map on the
identical GT/ROI/subset, not native Task007 metrics or fresh clean inference. Clean
image scalar scores always remain their original saved values. Full native clean
metrics stay separately retained. IoU/Dice use frozen thresholds, with empty unions
null; pooled category counts and anomalous-image means are distinct. Full-frame
mask area, matched valid-area, mask agreement and centroid shifts describe geometry;
a smaller mask does not establish better segmentation. Macro results weight each
category equally and report defined-category counts. No significance tests treat
transformed copies as independent samples.

## Completion matrix

| Category | Clean reused | Stress conditions complete /10 |
| --- | --- | ---: |
'''
    for c in categories:text+=f"| {c} | {matrix[c]['clean']} | {sum(matrix[c][k]=='COMPLETED' for k in ids[1:])} |\n"
    text+='''
## Descriptive outcomes

No perturbed results are asserted for unfinished conditions. Partial macros can use different completed category cohorts, so they cannot be compared with the full15-category clean macro or with each other until all15categories are present. Per-metric defined-category counts, distinct from completed counts, are retained in summary.json. Historical Leather/
Carpet false alarms are not new perturbation-induced errors. Reported new false
alarms require source-normal, clean-predicted-normal→perturbed-predicted-anomaly.
Predicted normal→anomaly and anomaly→normal flips are also reported across all
source labels. Known-clipped anomalies remain visible in source-label bookkeeping
and are excluded from label-supported metrics; neither is verified semantic truth.

| Condition | Defined categories | Macro FPR | Macro recall | Image AUROC | Image AP | Flip rate | Mean score delta | Mean mask-area delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''
    for k,s in summaries.items():
        a=s['macro']
        def value(key):
            v=a[key]['macro_mean'];return f'{v:.6f}' if v is not None else 'not available'
        text+=f"| {k} | {len(s['categories'])} | "+' | '.join(value(x) for x in ['fpr','recall','image_auroc','image_ap','flip_rate','score_delta','area_delta'])+' |\n'
    text+='\nMean score deltas are in category-specific raw anomaly-score units, not calibrated probabilities; equal-category averaging does not make scales comparable. Mask-area deltas count pixels out of 65,536.\n'
    text+='''
## Photometric clipping metadata

Counts below are image occurrences within each condition, not independent new
images. New saturation means a newly 0/255 output pixel after quantization; new
clipping means a pre-clip brightness/noise channel excursion newly crossing that
channel's boundary, then counted by pixel. Saturation likewise uses per-channel
provenance before reduction to pixels; another channel may already be saturated.
Blur/JPEG do not expose that pre-clip operation. Geometry is not applicable.
These measurements do not verify whether a labeled defect remains visible.

| Condition | Processed images | Images with new saturation | Images with new clipping |
| --- | ---: | ---: | ---: |
'''
    for k,s in summaries.items():
        rows=s['categories']
        def total(key):
            v=[r[key] for r in rows if r[key] is not None];return str(sum(v)) if v else 'not applicable / unobserved'
        text+=f"| {k} | {sum(results[r['category']+'/'+k]['source_annotation_image']['count'] for r in rows)} | {total('images_with_new_saturation')} | {total('images_with_new_clipping')} |\n"
    text+='''
## Coordinate-matched localization summaries

All values below use the same eligible images/validROI for perturbed and spatially
transported saved-clean maps. They do not replace native Task007 pixel metrics.

| Condition | Completed / AUROC-defined / AP-defined categories | Pixel AUROC / matched clean | Pixel AP / matched clean | Category micro IoU / matched clean | Category micro Dice / matched clean |
| --- | ---: | --- | --- | --- | --- |
'''
    for k,s in summaries.items():
        a=s['macro']
        def pair(x,y):
            def f(key):return f"{a[key]['macro_mean']:.6f}" if a[key]['macro_mean'] is not None else 'undefined'
            return f(x)+' / '+f(y)
        text+=f"| {k} | {len(s['categories'])} / {a['pixel_auroc']['defined_categories']} / {a['pixel_ap']['defined_categories']} | "+' | '.join(pair(x,y) for x,y in [('pixel_auroc','matched_clean_pixel_auroc'),('pixel_ap','matched_clean_pixel_ap'),('micro_iou','matched_clean_micro_iou'),('micro_dice','matched_clean_micro_dice')])+' |\n'
    if manifest:
        native=[]
        text+='''
## Native clean reference and category-specific outcomes

These are original retained clean operating points, not a fresh clean reevaluation.

| Category | Clean FPR | Clean source recall | Clean image AUROC | Clean pixel AP | Stress records complete |
| --- | ---: | ---: | ---: | ---: | ---: |
'''
        for c,info in manifest['categories'].items():
            q=info['historical_quality'];native.append({'fpr':q['threshold']['fpr'],'recall':q['threshold']['recall'],'image_auroc':q['image']['auroc']})
            text+=f"| {c} | {q['threshold']['fpr']:.6f} | {q['threshold']['recall']:.6f} | {q['image']['auroc']:.6f} | {q['pixel']['average_precision']:.6f} | {sum(matrix[c][k]=='COMPLETED' for k in ids[1:])}/10 |\n"
        clean_macro=macro(native,['fpr','recall','image_auroc'])
        text+=f"\nEqual-category native clean macro FPR {clean_macro['fpr']['macro_mean']:.6f}, recall {clean_macro['recall']['macro_mean']:.6f}, image AUROC {clean_macro['image_auroc']['macro_mean']:.6f}.\n"
        text+='''
| Category / condition | FPR | Source recall | New / persistent / resolved normal false alarms | New source-anomaly negative flips | Known crop-loss / excluded anomalies |
| --- | ---: | ---: | --- | ---: | --- |
'''
        for k,summary in summaries.items():
            for row in summary['categories']:
                q=results[row['category']+'/'+k]['source_annotation_image']
                text+=f"| {row['category']} / {k} | {row['fpr']:.6f} | {row['recall']:.6f} | {q['new_normal_false_alarms']} / {q['persistent_normal_false_alarms']} / {q['resolved_normal_false_alarms']} | {q['new_anomalous_misses']} | {row['known_crop_loss_images']} / {row['excluded_anomalous_images']} |\n"
    text+='''
## Fixed diagnostic visual set

Every one of the frozen eight images is retained under all ten conditions; the
80-view complete set prevents outcome-based example selection. Once rendered,
`outputs/task012/visualizations/index.json` links all six-panel comparisons.
Original/perturbed scores, frozen thresholds, decisions and severity are printed
on each. Full raw masks remain visible even outside localization metric ROI.
The embedded examples, when available, always follow the first prespecified
condition (brightness0.80) and fixed normal/anomaly input order, not outcome rank.
'''
    for c in protocol['diagnostics']['categories']:
        if not manifest:continue
        info=manifest['categories'][c]
        for label in [0,1]:
            i=next(i for i,r in enumerate(info['rows']) if r['label']==label)
            picture=root/'visualizations'/c/ids[1]/f'{i:05d}.png'
            if picture.exists():text+=f'\n![{c} fixed source '+('normal' if label==0 else 'anomaly')+f'](../{picture})\n'
    text+='''
Full per-category metrics, denominators, flip accounting, clipping/eligibility,
localization and stage timings are in `outputs/task012/summary.json` and each
`conditions/<category>/<condition>/result.json` plus `rows.json`. Histograms retain
exact score ties/positive/negative counts for independent AUROC/AP reconstruction.
Only the frozen8-image diagnostic subset retains full maps; transient per-condition
map scratch is removed after validated publication. No redundant transformed dataset
is materialized. The added disk ceiling is8GiB with RAM/VRAM/disk headroom checks.

## Visual evidence and limitations

Pre-evaluation transform-only previews are in `outputs/task012/feasibility/`; they
are not model outcomes. The fixed diagnostic subset is the first source normal
and anomaly from Bottle,Leather,Carpet,Cable; no outcome-based selection is allowed.
Final score/heatmap/mask comparisons are produced only from completed diagnostics.
MVTec AD Copyright2019 MVTec Software GmbH; Bergmann et al.,CVPR2019/IJCV2021;
CC BY-NC-SA4.0, local noncommercial research. No weight redistribution clearance
or production guarantee is asserted. Possible historical population shift,
finite calibration and coarse pixel-localization limitations remain unresolved.

## Commands, durability and initial resource admission

Run from repository root using the existing environment:

```sh
.venv/bin/python -B -m robustness.run --root outputs/task012 --prepare
.venv/bin/python -B -m robustness.run --root outputs/task012
.venv/bin/python -B -m robustness.run --root outputs/task012 --verify-only
.venv/bin/python -B -m robustness.report --root outputs/task012
```

Resume verifies frozen sources/software/input identities and completed condition
owner/hash/numerical contracts. Successful conditions and committed partial samples
are not reinferred. Sealed staging promotes without computation; corrupted outputs
stop safely. Failure records persist outside scratch. A failed condition requires
explicit diagnosed`--retry-failed`; no automatic protocol change or CPU/random
fallback exists. One serial worker holds both study and backend locks. The existing
user-managed dashboard held the backend lease at initial preflight; this task did
not start or signal it. Its later absence and lease availability were verified before GPU admission. No server process was signaled by this task. The later resource snapshot at12:40:03UTC found no dashboard process and an available lease; all30clean parity calls then passed with exact score/map agreement. Genuine stress execution proceeds under the normal exclusive lease.

Frozen Tasks005–011 and local development-environment and ignore configurations are preserved.
No Git staging/commit/push/reset/history/ignore operation, retraining, threshold
tuning, dependency download/install, system change, dashboard edit or Task013 occurs.

## Tests, reviews, resources and timing

The current candidate suite covers deterministic transforms, clipping/quantization,
geometry/NN support loss and matched coordinates, exact tied metrics, flip direction,
undefined values, aggregation, model parity, metadata/map commit integrity,
source/software/input identity, resource admission and atomic resume/recovery.
Pre-evaluation method/correctness findings are addressed before freeze. Original full regression passed204tests (175.323s unittest execution,224.995s including imports/startup), exit0/reaped. All30clean parity calls passed with maximum score/map absolute differences0.0. Final audit, recovery regression, independent review and bookkeeping status are recorded in the final evidence section when available; the top status controls the completion claim.

Original estimates: active preflight/design15–25min, implementation/tests25–40min,
review/report15–25min; GPU service-stage5–15min, worker wall20–45min, possible
approval0–10min, contingency20–40min. These are sparse estimates based on previous
recorded tasks; no artificial task-duration limit applies. Timing subsets overlap;
no active-time measurement or aggregate compute total is fabricated.
'''
    if manifest:
        receipts=[read(p) for p in (root/'conditions').glob('*/*/receipt.json') if read(p).get('committed_predictions') is not None]
        runtime=[read(p) for p in (root/'logs').glob('*runtime-*.json')]
        text+='\n## Current measured resource/execution evidence\n\n'
        text+=f"Sealed stress-condition worker time sums {sum(x['worker_seconds'] for x in receipts):.3f}s (includes inference, transforms, input checks, rank statistics, durability and validation). Current task output bytes {tree_bytes(root):,} of8GiB ceiling. Maximum recorded process VmHWM {max([x['resource_after']['process_peak_rss_kib'] for x in receipts] or [0]):,}KiB. Completed category-runtime records {len(runtime)}; all recorded cleanup outcomes: {all(x['cleanup']['ok'] for x in runtime)}. These durations overlap the work window and are not pure GPU kernel time.\n"
        text+='''
## Exact protocol and model identity ledger

The frozen manifest binds every original image/mask, retained clean prediction,
checkpoint, calibration receipt, warmup input, numerical source and software build.
The manifest SHA256 is `'''+__import__('hashlib').sha256((root/'manifest.json').read_bytes()).hexdigest()+'''`.
Original inputs remain under the configured research source root (`INSPECTION_RESEARCH_SOURCE_ROOT`).
Bottle retained predictions come from Task 005's verified raw-predictions archive;
the other fourteen categories use verified Task 007 per-image saved predictions.
Every original path and hash is listed in the manifest rather than duplicated here.

| Category | Checkpoint SHA256 | Image cutoff | Pixel cutoff |
| --- | --- | ---: | ---: |
'''
        for c,info in manifest['categories'].items():
            i=info['identity'];text+=f"| {c} | `{i['checkpoint_sha256']}` | {i['thresholds']['image']:.17g} | {i['thresholds']['pixel']:.17g} |\n"
        text+='\nExact protocol, including RNG, interpolation, JPEG encoding and eligibility:\n\n```json\n'+json.dumps(manifest['protocol'],indent=2)+'\n```\n'
        text+='''
## Geometry-eligible image comparison

The following recall comparison uses identical eligible inputs in both columns.
This does not assert verified semantic visibility. All source normals remain in
the denominator; anomalous inputs with known annotation-support loss are excluded.
Photometric visibility remains unverified and their fixed annotations are retained.

| Condition | Eligible images / 1725 target | Known crop-loss / excluded anomalies | Equal-category eligible recall / saved-clean matched recall |
| --- | ---: | --- | --- |
'''
        for k,s in summaries.items():
            qs=[results[r['category']+'/'+k] for r in s['categories']]
            eligible=[q['eligible_image']['threshold']['recall'] for q in qs];baseline=[q['matched_clean_image']['threshold']['recall'] for q in qs]
            def mean(v):
                v=[x for x in v if x is not None];return f'{np.mean(v):.6f} ({len(v)} categories)' if v else 'undefined (0 categories)'
            text+=f"| {k} | {sum(q['eligible_images'] for q in qs)} | {sum(q['known_crop_loss_images'] for q in qs)} / {sum(q['excluded_anomalous_images'] for q in qs)} | {mean(eligible)} / {mean(baseline)} |\n"
        text+='''
## Fixed targeted diagnostics

Groups use the saved clean decision and the original annotation, never the
perturbed outcome. Score deltas average all images in that category/condition.
Area deltas count full-frame positive pixels out of 65,536. A flip on a source
anomaly may have ambiguous semantics when geometric annotation support is lost.

| Category / condition | Clean-negative normals / newly positive | Clean-positive normals / resolved | Normal / anomaly mean score delta | Mean full mask-area delta | Mean valid-ROI prediction-mask IoU / centroid shift (px) |
| --- | --- | --- | --- | ---: | --- |
'''
        for d in targeted:
            c=d['category'];k=d['condition'];g=d['groups'];q=results[c+'/'+k];raw=read(root/'conditions'/c/k/'rows.json')
            masks=[r['motion']['prediction_mask_iou'] for r in raw if r['motion']['prediction_mask_iou'] is not None]
            shifts=[r['motion']['centroid_shift_pixels'] for r in raw if r['motion']['centroid_shift_pixels'] is not None]
            a=g['source_normal_clean_negative'];b=g['source_normal_clean_positive']
            text+=f"| {c} / {k} | {a['count']} / {a['flips']} | {b['count']} / {b['flips']} | {d['mean_score_delta_source_normal']:.6f} / {d['mean_score_delta_source_anomaly']:.6f} | {q['full_frame_positive_area_delta']['mean']:.1f} | "+(f'{np.mean(masks):.4f} (n={len(masks)})' if masks else 'undefined')+' / '+(f'{np.mean(shifts):.2f} (n={len(shifts)})' if shifts else 'undefined')+' |\n'
        text+='''
## Per-condition processing measurements

Latency averages below use equal category weighting and retain per-category
distributions in result.json. Batch size is 1, input 256×256, float32 CUDA, ten
fitting-image warmups per category. Model timing uses host synchronization and
includes forward-result validation; it is not an isolated CUDA kernel duration.
Stress-frame timing includes decode/resize, the perturbation and service call;
it excludes annotation metrics, source hashes, durable writes and aggregate ranks.
Worker-condition time includes those additional operations, apart from initial
admission/scratch opening and final sealing/publication/cleanup. These scopes overlap.

| Condition | Completed categories | Mean model ms | Mean decode/transform/service frame ms |
| --- | ---: | ---: | ---: |
'''
        for k,s in summaries.items():
            rows=s['categories'];text+=f"| {k} | {len(rows)} | "+(f"{np.mean([r['mean_model_ms'] for r in rows]):.3f} | {np.mean([r['mean_stress_frame_ms'] for r in rows]):.3f}" if rows else 'undefined | undefined')+' |\n'
    appendix=root/'final-report-appendix.md'
    if appendix.exists():text+='\n'+appendix.read_text()
    data=text.encode();atomic_file(Path('docs/TASK_012_ROBUSTNESS_STRESS_TEST.md'),lambda f:f.write(data))
    print(state,completed,'/165',tree_bytes(root),'task bytes',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('outputs/task012'));generate(p.parse_args().root)
