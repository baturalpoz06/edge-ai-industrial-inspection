"""Accurate partial/final report, never selecting model parameters or running inference."""
import datetime
from pathlib import Path
import numpy as np
from inspection.registry import verified_category
from multicategory.state import atomic_json,atomic_file,digest,Inconsistent,inspect_stage,tree_bytes
from robustness.metrics import decision_summary
from supersimple.state import ROOT,read


COMPARISON_METRICS = ('iou', 'pixel_ap', 'fpr', 'recall')


def format_metric(value, signed=False):
    if value is None:
        return 'undefined'
    return f'{value:+.6f}' if signed else f'{value:.6f}'


def difference(after, before):
    return None if after is None or before is None else after - before


def matched_differences(aggregates, categories):
    new = {row['category']: row for row in aggregates.get('supersimplenet', [])}
    reference = {row['category']: row for row in aggregates.get('patchcore', [])}
    rows = {
        category: {key: difference(new[category][key], reference[category][key]) for key in COMPARISON_METRICS}
        for category in categories if category in new and category in reference
    }
    if len(rows) == len(categories) and categories:
        macro = {}
        for key in COMPARISON_METRICS:
            values = [row[key] for row in rows.values()]
            macro[key] = float(np.mean(values)) if None not in values else None
        rows['Equal-category mean'] = macro
    return rows


def optional_diagnostics(clean, perturbed, reference):
    clean_rows = clean['rows']
    perturbed_rows = perturbed['rows']
    reference_rows = reference['rows']
    identity = [(row['path'], row['label']) for row in clean_rows]
    if (clean['thresholds'] != perturbed['thresholds'] or
            any([(row['path'], row['label']) for row in rows] != identity for rows in (perturbed_rows, reference_rows)) or
            not all(row['eligible'] and row['valid_pixels'] == 256**2 for row in reference_rows)):
        raise Inconsistent('Optional comparison cohort, thresholds or pixel coordinates differ')

    labels = [row['label'] for row in clean_rows]
    image_threshold = clean['thresholds']['image']
    new_image = decision_summary(labels, [row['score'] for row in clean_rows],
                                 [row['score'] for row in perturbed_rows], image_threshold)
    new_area_delta = float(np.mean([after['positive_pixels'] - before['positive_pixels']
                                  for before, after in zip(clean_rows, perturbed_rows)]))
    new_metrics = perturbed['metrics']
    old_metrics = reference['metrics']
    return {
        'supersimplenet': robustness_row(new_image, clean['metrics']['threshold'], new_metrics['pixel'],
                                         new_metrics['pixel_micro'], new_area_delta),
        'patchcore': robustness_row(old_metrics['source_annotation_image'], old_metrics['matched_clean_image']['threshold'],
                                    old_metrics['pixel_perturbed'], old_metrics['pixel_perturbed_confusion'],
                                    old_metrics['full_frame_positive_area_delta']['mean']),
    }


def robustness_row(image, clean_threshold, pixel, confusion, area_delta):
    return {
        'fpr_change': difference(image['threshold']['fpr'], clean_threshold['fpr']),
        'recall_change': difference(image['threshold']['recall'], clean_threshold['recall']),
        'image_auroc': image['ranking']['auroc'],
        'pixel_ap': pixel['average_precision'],
        'iou': confusion['iou'],
        'dice': confusion['dice'],
        'mean_area_change_pixels': area_delta,
        'decision_flip_rate': image['decision_flip_rate'],
        'normal_to_anomaly': image['predicted_normal_to_anomaly'],
        'anomaly_to_normal': image['predicted_anomaly_to_normal'],
    }


def optional_reference(category, condition):
    old_root = ROOT.parent/'task012'
    path = old_root/'conditions'/category/condition
    receipt = inspect_stage(path)
    if receipt is None or (receipt['category'], receipt['condition'], receipt['manifest_sha256']) != (
            category, condition, digest(old_root/'frozen/manifest.json')):
        raise Inconsistent('Optional PatchCore reference receipt mismatch')
    return {'rows': read(path/'rows.json'), 'metrics': read(path/'result.json')}


def throughput(timings):
    mean_ms = timings['end_to_end_ms']['mean']
    return 1000 / mean_ms if mean_ms > 0 else None


def generate():
    at=datetime.datetime.now(datetime.UTC).isoformat();manifest=read(ROOT/'manifest.json') if (ROOT/'manifest.json').exists() else None;protocol=manifest['protocol'] if manifest else read('supersimple/protocol.json');results={};states={};count=0
    for c in protocol['categories']:
        for s in ['train','calibration','evaluation','benchmark']+protocol['optional_robustness']['conditions']:
            p=ROOT/'categories'/c/s;receipt=p/'receipt.json';key=c+'/'+s
            if receipt.exists():
                r=read(receipt)
                if r['manifest_sha256']!=digest(ROOT/'manifest.json') or r['category']!=c or r['stage']!=s or digest(p/'result.json')!=r['artifacts']['result.json']['sha256']:raise Inconsistent('Report compact receipt/result mismatch')
                results[key]=read(p/'result.json');states[key]='COMPLETED';count+=int(s in ['train','calibration','evaluation','benchmark'])
            else:
                status=ROOT/'status'/c/(s+'.json');states[key]=read(status)['status'] if status.exists() else 'NOT_STARTED'
    title='CORE MATRIX COMPLETE; final verification/reviews pending' if count==16 else 'PARTIAL'
    if (ROOT/'finalization.json').exists() and read(ROOT/'finalization.json').get('verified_complete'):title='COMPLETED'
    text=f'''# Task 013 — SuperSimpleNet training and localization comparison

Status: **{title}**; {count}/16 core category-stages complete. Snapshot UTC: {at}.
This is retrospective exploratory model-development evidence on already-observed
MVTec AD test images, not independent confirmation, production certification or
proof of model superiority. No Task 014 or dashboard integration is executed.

## Architecture, pretrained identity and provenance

The actual installed Anomalib 2.7.0 `Supersimplenet` is used, with its JIMS default
`adapt_cls_features=False`, unsupervised `stop_grad=True`, layers 2/3, a frozen
Wide ResNet50-2 extractor, 2× feature upscaling and 3×3 average pooling. Its learned
adaptor, segmentation and classification components have 8,856,835 trainable
parameters; the full module has 77,740,075 parameters. Segmentation logits are
bilinearly upscaled and Gaussian-smoothed at sigma 4, then sigmoid-transformed.
The learned classification-head sigmoid is the separate image score; it is not
the maximum map value. No extra sigmoid or Anomalib threshold postprocessor is used.

Installed timm `wide_resnet50_2.tv_in1k` metadata points to the same official
torchvision V1 URL as the retained 138,223,492-byte artifact, SHA256
`95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8`.
The complete timm state is strictly loaded locally (`pretrained=False`) before
passing the module to the installed extractor. All logits and layer2/layer3
features matched torchvision exactly (maximum absolute difference 0.0) on the
first fitting Bottle normal under CUDA. The installed constructor's synthetic
CPU dimension probes are not CPU research predictions; all real pilot/training,
calibration, evaluation and timed model calls use CUDA. No random backbone,
alternate pretrained artifact, external download or installed-package change occurs.

Anomalib modifications use Apache-2.0 and retain the original MIT SuperSimpleNet
notice. The timm model card labels this torchvision-derived model BSD-3-Clause;
the existing ImageNet-derived weight provenance/research-use limitations remain.
No blanket commercial or redistribution clearance is claimed. Sources:
[installed-method reference](https://github.com/open-edge-platform/anomalib/blob/main/src/anomalib/models/image/supersimplenet/README.md),
[original license](https://github.com/blaz-r/SuperSimpleNet/blob/main/LICENSE),
[timm model provenance](https://huggingface.co/timm/wide_resnet50_2.tv_in1k).
No EfficientAD teacher artifact or unresolved teacher-weight assumption is reused.

## Prespecified design and separation

Bottle retains its exact original Task 005 split; the other categories retain
Task 007 identities. There are 844 fitting normals, 210 calibration normals and
484 historical test images (121 normal / 363 anomalous). Lot/camera/time grouping
is unavailable; prior exact-duplicate audits do not prove broader independence.

| Category | Fitting normals | Calibration normals | Test normals / anomalies |
| --- | ---: | ---: | --- |
| bottle | 168 | 41 | 20 / 63 |
| leather | 196 | 49 | 32 / 92 |
| carpet | 224 | 56 | 28 / 89 |
| screw | 256 | 64 | 41 / 119 |

RGB decoding, PIL bilinear 256×256 resize without crop, float32 /255 and ImageNet
normalization are identical across fitting/calibration/test and baseline coordinates.
All four models finish fitting before calibration; all four calibrations freeze
before the first held-out prediction. Only fitting normals enter real training.
Labels are explicitly zero and masks absent; the installed generator creates
feature-space synthetic supervision, not real test defect supervision.

The installed reference recommends 300 epochs at batch 32. This study retains
300 epochs and final-epoch-only checkpoint selection. The bounded fitting-only
VRAM pilot selected batch 2, retaining the final small batch and using the full
fitting set once per epoch. This changes batch/BatchNorm/optimizer dynamics versus
the reference and is disclosed as a resource-constrained variant. Every batch is
duplicated internally (B→2B), Perlin threshold is 0.2, feature Gaussian std is 0.015
and per-item suppression probability is 50%. Real fitting inputs may be cached
one category at a time in bounded CPU RAM; no transformed dataset is materialized.

AdamW uses adaptor LR 1e-4 / weight decay 0.01 and segmentation/detection LR 2e-4 /
weight decay 1e-5, default betas 0.9/0.999 and epsilon 1e-8. MultiStepLR steps once
per completed epoch, milestones 240/270 and gamma 0.4. Gradient clipping is disabled.
Loss is installed map focal (alpha=-1, gamma=4), truncated L1 (margin 0.5) and
classification focal, using training logits. Loss curves are diagnostic, never a
calibration/test checkpoint selector. Seed 42 initializes Python/NumPy/Torch CPU/CUDA;
epoch permutations use PCG64(42+zero-based epoch).

The first discarded pilot failed before its first optimizer update because strict
CUDA adaptive-max-pool backward has no deterministic implementation. The documented
pre-evaluation adjustment keeps the installed architecture and deterministic
alternatives where available, with `warn_only=True` during training. Inference is
strict deterministic. Seeds and complete RNG restoration do not establish bitwise
GPU training reproducibility across runs; this limitation is explicit.

## Training and stage completion

No unfinished model is called trained. Published stages require immutable inventories,
model/split/configuration/software bindings and actual update proofs. The complete
target is 126,600 optimizer updates / 253,200 real fitting-image presentations.
Synthetic duplication is not additional independent data.

| Category | Train | Epochs committed /300 | Calibration | Clean evaluation | Paired timing |
| --- | --- | ---: | --- | --- | --- |
'''
    for c in protocol['categories']:
        p=ROOT/'work'/c/'checkpoint.json';epoch=results[c+'/train']['epochs'] if c+'/train' in results else read(p)['epoch'] if p.exists() else 0
        text+=f"| {c} | {states[c+'/train']} | {epoch} | {states[c+'/calibration']} | {states[c+'/evaluation']} | {states[c+'/benchmark']} |\n"
    text+='''
Epoch progress is the current committed pointer, not a completed-model claim.
Two rolling full generations and compact epoch receipts are retained. Atomic epoch
publication saves all weights, AdamW moments/counters, scheduler, CPU/CUDA/Python/
NumPy RNG, epoch cursor and history. A fully sealed orphan next epoch can be adopted;
an uncommitted partial epoch can be replayed. Completed training/evaluation stages
are hash/owner/numerically verified and skipped, never restarted for lost context.
Strict weights-only reload checks the pinned state layout, actual frozen-backbone
tensor hash, component updates, optimizer coverage/steps and scheduler position.

## Calibration and metric definitions

Separate image-score and per-image pixel-maximum thresholds use existing normal
calibration sets only, NumPy higher empirical 95th quantile, strict `>`. Model score
scales differ; PatchCore's numerical cutoffs are never applied to SuperSimpleNet.
This image-max pixel policy is a heuristic, not pixel-FPR control or a 5% population
false-alarm guarantee. Default test-based validation/postprocessing are disabled.

Native metrics use identical original image lists and 256×256 nearest-neighbor GT
for all three models. Image/pixel AUROC/AP handle ties and undefined one-class cases
explicitly. Category micro IoU=TP/(TP+FP+FN) and Dice=2TP/(2TP+FP+FN) pool all category
pixels; anomalous-image means and all-defined-image means are separate. Empty unions
are null with reasons, not silently zero or perfect. Category macros use equal
weight and defined-category counts. Per-defect results share the same original
normal controls and cannot be summed. Ground truth enters metrics after prediction,
never model inference. Pixel FPR, normal mask area and defect coverage accompany IoU.

Baseline metrics are reconstructed from retained PatchCore/PaDiM raw predictions,
their original cutoffs and exactly the same four categories, without historical
quality inference or changes. Task 012's ≈0.35 was a 15-category matched diagnostic;
it is not this four-category native baseline. PatchCore/PaDiM fit statistics/coresets
once, while SuperSimpleNet trains heads for 300 epochs; this is not equal training
compute or a controlled architecture-only causal comparison.

## Retrospective quality results

| Category / model | Image AUROC / AP | Pixel AUROC / AP | Pooled IoU / Dice | Recall / FPR / precision |
| --- | --- | --- | --- | --- |
'''
    aggregates={}
    quality_details=[]
    for c in protocol['categories']:
        for kind in ['supersimplenet','patchcore','padim']:
            q=results.get(c+'/evaluation') if kind=='supersimplenet' else read(ROOT/'comparisons'/c/kind/'result.json') if (ROOT/'comparisons'/c/kind/'receipt.json').exists() else None
            if not q:continue
            a=q['metrics'];aggregates.setdefault(kind,[]).append({'category':c,'image_auroc':a['image']['auroc'],'image_ap':a['image']['average_precision'],'pixel_auroc':a['pixel']['auroc'],'pixel_ap':a['pixel']['average_precision'],'iou':a['pixel_micro']['iou'],'dice':a['pixel_micro']['dice'],'recall':a['threshold']['recall'],'fpr':a['threshold']['fpr'],'precision':a['threshold']['precision'],'pixel_fpr':a['pixel_fpr'],'pixel_recall':a['pixel_recall'],'normal_mean_positive_pixels':a['normal_mean_positive_area']['mean'] if a['normal_mean_positive_area'] else None,'mean_positive_pixels':a['mean_positive_area']['mean'] if a['mean_positive_area'] else None})
            quality_details.append((c, kind, a))
            f=lambda x:'undefined' if x is None else f'{x:.6f}'
            text+=f"| {c} / {kind} | {f(a['image']['auroc'])} / {f(a['image']['average_precision'])} | {f(a['pixel']['auroc'])} / {f(a['pixel']['average_precision'])} | {f(a['pixel_micro']['iou'])} / {f(a['pixel_micro']['dice'])} | {f(a['threshold']['recall'])} / {f(a['threshold']['fpr'])} / {f(a['threshold']['precision'])} |\n"
    if not aggregates:text+='\nNo new held-out outcomes exist yet.\n'
    macros={kind:{key:{'mean':float(np.mean(v:=[row[key] for row in rows if row[key] is not None])) if any(row[key] is not None for row in rows) else None,'defined_categories':len(v) if any(row[key] is not None for row in rows) else 0,'total_categories':len(rows),'weighting':'equal category'} for key in rows[0] if key!='category'} for kind,rows in aggregates.items()}
    deltas = matched_differences(aggregates, protocol['categories'])
    calibrations = {c: results[c+'/calibration'] for c in protocol['categories'] if c+'/calibration' in results}
    if calibrations:
        text += '\n### Frozen SuperSimpleNet thresholds\n\n| Category | Calibration normals | Image threshold | Pixel threshold |\n| --- | ---: | ---: | ---: |\n'
        for c, q in calibrations.items():
            t = q['thresholds']
            text += f"| {c} | {len(q['paths'])} | {t['image']:.17g} | {t['pixel']:.17g} |\n"
    if aggregates:
        text+='\n### Equal-category summaries\n\nCompare the models using the same four categories. Category-macro pooled IoU gives equal weight to each category’s pooled IoU. Defined counts are retained in summary.json.\n\n| Model | Completed categories | Macro image AUROC | Macro pixel AP | Category-macro pooled IoU | Macro recall | Macro FPR |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n'
        for kind,rows in aggregates.items():text+=f"| {kind} | {len(rows)} | "+' | '.join('undefined' if macros[kind][k]['mean'] is None else f"{macros[kind][k]['mean']:.6f}" for k in ['image_auroc','pixel_ap','iou','recall','fpr'])+' |\n'
        if deltas:
            text += ('\n### Matched differences from PatchCore\n\nDifferences are SuperSimpleNet minus PatchCore. '
                     'The equal-category mean uses the four prespecified categories.\n\n'
                     '| Category | Pooled IoU | Pixel AP | Image FPR | Image recall |\n| --- | ---: | ---: | ---: | ---: |\n')
            for c, values in deltas.items():
                text += f'| {c} | ' + ' | '.join(format_metric(values[key], signed=True) for key in COMPARISON_METRICS) + ' |\n'
        text += ('\n### Image confusion and per-image localization\n\n'
                 'Pooled category IoU appears in the quality table. The per-image columns average individual image IoUs '
                 'over the indicated cohort and show the number of defined values.\n\n'
                 '| Category / model | TN / FP / FN / TP | Anomalous-image mean IoU (n) | All-defined-image mean IoU (n) |\n'
                 '| --- | --- | ---: | ---: |\n')
        for c, kind, metrics in quality_details:
            (tn, fp), (fn, tp) = metrics['threshold']['confusion_matrix']
            per_image = [metrics[key] for key in ('anomaly_mean_iou', 'all_defined_image_mean_iou')]
            values = [f"{item['mean']:.6f} ({item['n']})" if item is not None else 'undefined (0)' for item in per_image]
            text += f'| {c} / {kind} | {tn} / {fp} / {fn} / {tp} | {values[0]} | {values[1]} |\n'
        text+='\n### Pixel false positives, coverage and mask area\n\nPixel FPR pools all negative GT pixels. Normal mask area isolates false-positive support on original normals. Defect-pixel recall measures defect coverage.\n\n| Category / model | Pixel FPR | Defect-pixel recall | Normal mean mask pixels / percent of frame | Mean mask pixels across all images |\n| --- | ---: | ---: | --- | ---: |\n'
        for kind,rows in aggregates.items():
            for row in rows:
                area=row['normal_mean_positive_pixels']
                normal_area='undefined' if area is None else f'{area:.2f} / {100*area/65536:.4f}%'
                text += (f"| {row['category']} / {kind} | {format_metric(row['pixel_fpr'])} | "
                         f"{format_metric(row['pixel_recall'])} | {normal_area} | {format_metric(row['mean_positive_pixels'])} |\n")
        text+='\n### New-model per-defect behavior\n\nEach defect subtype includes the same original category normals; these controls must not be summed. Complete native pixel/IoU/Dice and confusion details are in each result.json.\n\n| Category / defect | Normals / anomalies | Image AUROC / AP | Pixel AP | Recall / FPR / precision |\n| --- | --- | --- | ---: | --- |\n'
        for c in protocol['categories']:
            if c+'/evaluation' not in results:continue
            for defect,a in results[c+'/evaluation']['metrics']['per_defect_vs_shared_normals'].items():
                f=lambda x:'undefined' if x is None else f'{x:.6f}'
                text+=f"| {c} / {defect} | {a['normal']} / {a['anomalous']} | {f(a['image']['auroc'])} / {f(a['image']['average_precision'])} | {f(a['pixel']['average_precision'])} | {f(a['threshold']['recall'])} / {f(a['threshold']['fpr'])} / {f(a['threshold']['precision'])} |\n"
    text+='''
## Paired inference, resources and timing

The paired benchmark runs 100 measured fitting-normal repetitions/model/category,
batch 1, 256×256 float32 IEEE CUDA. Four 50-sample blocks alternate ABBA/BAAB by
category (A=SuperSimpleNet, B=PatchCore), with ten warmups per block and warmed file
cache. One verified model is loaded at a time. A shared native-forward path places
identical finite-output validation and masks in postprocessing, avoiding unequal
service-wrapper timing. Decode, normalization, H2D, synchronized native forward,
CPU postprocessing and end-to-end scopes remain separate; raw samples, mean,
median, p95, allocator peaks and block temperatures are retained. Historical
PaDiM timings remain unpaired. No unrelated-session speed advantage is asserted.

The fitting-only pilot measured 0.185379 s/update over twelve steady updates at
batch 2: approximately 6.519 hours for 126,600 updates, excluding initial decoding,
epoch checkpoint I/O and validation. A working allowance is roughly 8–11 hours
including that overhead, with sparse-pilot/thermal uncertainty. Peak pilot reserved
VRAM was 4,143,972,352 bytes; the pilot enforced at least 1 GiB free VRAM. No artificial
duration limit or reduced-epoch completion shortcut applies.

Initial active-engineering estimates: preflight/pilot 10–20 min, implementation
35–60 min, tests/reviews/report 20–35 min, separate contingency 30–60 min. Active
engineering and approval waiting are not directly instrumented; observed UTC work
windows, worker timings and explicit waiting are reported separately when available.

One leased GPU worker uses the existing backend guard and a task runner lock.
No user-managed dashboard or GPU process is signaled. The added disk ceiling is
8 GiB with RAM/VRAM/filesystem headroom checks. All Tasks 005–012 artifacts, source
contracts and local ignore/instruction configurations remain protected. No Git
staging, commit, push, history change, package install, download or system change
is authorized or performed.

## Fixed visual diagnostics and optional robustness

The fixed set is each category's first lexicographic normal/anomaly, plus Bottle
good/001 and broken_small/000 when distinct. These include prespecified historical
false-alarm/localization examples, never outcome-ranked selections. Panels show
RGB, GT, PatchCore map, SuperSimpleNet map and both complete threshold masks.
Separate labeled scales (PC 0..2×pixel cutoff, SSN 0..1) prevent treating raw scores
as comparable. Smaller masks alone do not demonstrate improved localization;
coverage, pixel AP, false positives, IoU/Dice and retained failures must be read together.
Actual panels are produced only from saved genuine completed predictions.

After all core work verifies and resources permit, the new model alone receives
prespecified blur sigma 2, noise std 0.02 and JPEG quality 70 on the same historical
images, using frozen Task 012 transforms/seeds. This is exploratory and photometric
label visibility is unverified. No training or threshold choice follows those
outcomes. Optional status is separately retained; no incomplete diagnostic is hidden.
MVTec AD Copyright 2019 MVTec Software GmbH, Bergmann et al. CVPR2019/IJCV2021,
CC BY-NC-SA 4.0; local noncommercial research.

## Tests, reviews and reproducibility

Focused contracts cover local strict backbone loading, normal-only splits, actual
CUDA gate evidence, optimizer/scheduler, synthetic installed-model head updates,
safe reload/map parity, component completeness, RNG/optimizer recovery, atomic
failure, sample/row integrity, native metric/false-alarm definitions, semantic
aggregate corruption, resource blocking, timing semantics and prior preservation.
Initial independent reviews identified timing-scope and checkpoint/metric
validation gaps; they are addressed before protocol freeze. Final candidate suite,
independent review and experiment acceptance remain pending until evidenced.

```sh
# First verify/freeze all identities; never auto-download.
.venv/bin/python -B -m supersimple.run --prepare
# Resume only uncompleted stages; completed experiments are verified/reused.
.venv/bin/python -B -m supersimple.run
# Saved-state verification, zero research inference.
.venv/bin/python -B -m supersimple.run --verify-only
# Refresh accurate report without inference or model selection.
.venv/bin/python -B -m supersimple.report
```

Execute GPU work through the approved outer-WSL path with an isolated network
namespace, e.g. `unshare --user --map-root-user --net` preceding the run command.
Before a resume, inspect the process inventory and runner/backend locks; never
start a duplicate worker. A FAILED/BLOCKED stage requires diagnosis before explicit
`--retry-failed`; do not weaken identities or numerical checks. Stop on CUDA,
artifact corruption or systemic numerical failure. No CPU/random-weight fallback.

Extending to 15 categories is not recommended or initiated before the complete
four-category evidence and independent technical review are available. This study
cannot provide independent confirmation from the already-known test partition.
'''
    if any(c+'/train' in results for c in protocol['categories']):
        text+='\n## Actual training and storage measurements\n\nTraining duration includes initialization, fitting input admission/cache, updates and durable epoch writes; it is not pure GPU compute. Resume checkpoints include optimizer/RNG and frozen-backbone tensors, so file sizes are not comparable to baseline bank/statistics-only payloads without their shared backbone.\n\n| Category | Actual updates | Training seconds | Trainable parameters | Peak allocated / reserved bytes | Full resume checkpoint bytes |\n| --- | ---: | ---: | ---: | --- | ---: |\n'
        for c in protocol['categories']:
            if c+'/train' in results:
                q=results[c+'/train'];text+=f"| {c} | {q['updates']} | {q['training_seconds']:.3f} | {q['trainable_parameters']} | {q['peak_allocated_bytes']} / {q['peak_reserved_bytes']} | {(ROOT/'categories'/c/'train/model.pt').stat().st_size} |\n"
    performance = {}
    if any(c+'/benchmark' in results for c in protocol['categories']):
        text+='\n## Actual paired timings\n\nInference allocator peaks include the loaded model, batch1 inputs/workspace after warmup, separate from training. Shared frozen backbone cost belongs to both architectures; these are observed laptop workloads, not deployment guarantees or perfect thermal isolation.\n\n| Category / model | Native model median / p95 ms | End-to-end median / p95 ms | Peak allocated / reserved bytes |\n| --- | --- | --- | --- |\n'
        for c in protocol['categories']:
            if c+'/benchmark' not in results:continue
            q=results[c+'/benchmark']
            for kind,a in q['summary'].items():
                blocks=[b for b in q['blocks'] if b['model']==kind];text+=f"| {c} / {kind} | {a['model_ms']['median']:.3f} / {a['model_ms']['p95']:.3f} | {a['end_to_end_ms']['median']:.3f} / {a['end_to_end_ms']['p95']:.3f} | {max(b['peak_allocated_bytes'] for b in blocks)} / {max(b['peak_reserved_bytes'] for b in blocks)} |\n"
                checkpoint = (ROOT/'categories'/c/'train/model.pt' if kind == 'supersimplenet'
                              else Path(verified_category(c)['checkpoint']))
                performance[c+'/'+kind] = {'timings': a, 'serial_end_to_end_images_per_second': throughput(a),
                                            'checkpoint_bytes': checkpoint.stat().st_size}
        text += ('\nThroughput uses the measured sample count divided by the sum of serial end-to-end times. '
                 'PatchCore storage counts the retained memory-bank checkpoint. SuperSimpleNet storage counts the full '
                 'training checkpoint, including backbone, optimizer and RNG state.\n\n'
                 '| Category / model | Decode median / p95 ms | Preprocessing median / p95 ms | H2D median / p95 ms | '
                 'Postprocessing median / p95 ms | Serial images/s | Checkpoint bytes |\n'
                 '| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n')
        for key, row in performance.items():
            times = row['timings']
            pairs = [f"{times[k]['median']:.3f} / {times[k]['p95']:.3f}"
                     for k in ('decode_ms', 'preprocessing_ms', 'h2d_ms', 'postprocessing_ms')]
            rate = row['serial_end_to_end_images_per_second']
            text += f"| {key} | {' | '.join(pairs)} | {format_metric(rate)} | {row['checkpoint_bytes']} |\n"
    text+='\n## Optional diagnostic completion\n\n| Category | Blur sigma2 | Noise std0.02 | JPEG70 |\n| --- | --- | --- | --- |\n'
    for c in protocol['categories']:text+=f"| {c} | "+' | '.join(states[c+'/'+k] for k in protocol['optional_robustness']['conditions'])+' |\n'
    optional = {}
    for c in protocol['categories']:
        for condition in protocol['optional_robustness']['conditions']:
            key = c+'/'+condition
            if key in results:
                optional[key] = optional_diagnostics(results[c+'/evaluation'], results[key], optional_reference(c, condition))
    if optional:
        text += ('\n### Matched photometric diagnostics\n\n'
                 'Changes use each model’s clean predictions and frozen thresholds. IoU and Dice pool category pixels. '
                 'Area changes count full-frame positive pixels. Flip directions refer to the predicted image decision.\n\n'
                 '| Category / condition / model | FPR change | Recall change | Image AUROC | Pixel AP | Pooled IoU / Dice | '
                 'Mean change in mask pixels | Flip rate | Normal → anomaly / anomaly → normal |\n'
                 '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n')
        for key, models in optional.items():
            for model, row in models.items():
                text += (f"| {key} / {model} | {format_metric(row['fpr_change'], signed=True)} | "
                         f"{format_metric(row['recall_change'], signed=True)} | {format_metric(row['image_auroc'])} | "
                         f"{format_metric(row['pixel_ap'])} | {format_metric(row['iou'])} / {format_metric(row['dice'])} | "
                         f"{row['mean_area_change_pixels']:+.2f} | {format_metric(row['decision_flip_rate'])} | "
                         f"{row['normal_to_anomaly']} / {row['anomaly_to_normal']} |\n")
    visual=ROOT/'visualizations/index.json'
    if visual.exists() and (ROOT/'visualizations/receipt.json').exists():
        text+='\n## Actual fixed visual comparisons\n\nThe complete selection is retained, including failures; no browser screenshots or new inference are represented.\n'
        for row in read(visual)['records']:text+=f"\n![{row['path']}](../outputs/task013/visualizations/{row['file']})\n"
    if (ROOT/'training-plots/receipt.json').exists():text+='\n![Actual training loss components, diagnostic only](../outputs/task013/training-plots/loss-components.png)\n'
    appendix=ROOT/'final-report-appendix.md'
    if appendix.exists():text+='\n'+appendix.read_text()
    atomic_json(ROOT/'summary.json', {'generated_at_utc': at, 'core_completed': count, 'states': states,
                                    'category_metrics': aggregates, 'macros': macros, 'matched_differences': deltas,
                                    'calibration_thresholds': {c: q['thresholds'] for c, q in calibrations.items()},
                                    'performance': performance, 'optional_diagnostics': optional,
                                    'scope': 'Retrospective comparison on the four matched categories'})
    atomic_file('docs/TASK_013_SUPERSIMPLENET.md',lambda f:f.write(text.encode()));print(title,count,'/16',tree_bytes(ROOT),'output bytes',flush=True)


if __name__=='__main__':generate()
