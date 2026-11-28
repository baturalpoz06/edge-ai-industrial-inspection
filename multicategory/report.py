"""Regenerate an honest partial/final technical report from durable experiment records."""
import datetime
import json
from pathlib import Path
from multicategory.protocol import CATEGORIES,MODELS,STAGES
from multicategory.state import atomic_file,tree_bytes


def read(path):return json.loads(Path(path).read_text())


def render(root):
    root=Path(root);manifest=read(root/'manifest.json');summary=read(root/'comparisons/summary.json');rows=summary['individual'];count=len(rows)
    evidence=Path('docs/evidence/TASK_007');reviews=read(evidence/'reviews.json') if (evidence/'reviews.json').exists() else None
    tests=(evidence/'regression-final.txt').read_text() if (evidence/'regression-final.txt').exists() else ''
    review_done=reviews is not None and reviews.get('status')=='completed'
    status='experiment matrix complete; final verification/review in progress' if count==30 else 'PARTIAL — safely resumable'
    if count==30 and review_done and 'OK' in tests:status='implemented, tested and experimentally demonstrated; implementation report'
    processes=[read(p) for p in root.glob('experiments/*/*/process-*.json')]
    interrupted=sum(bool(p.get('interrupted')) for p in processes)
    failure_files=list(root.glob('experiments/*/*/failure-*.json'))
    text=f'''# Task 007 — Full 15-category MVTec AD benchmark

Status: **{status}**. Completed **{count}/30** category-model records.
Updated {datetime.datetime.now(datetime.UTC).isoformat()} (UTC; Europe/Istanbul is UTC+3).
The project owner retains independent acceptance authority. No Task 008 was executed.

## Technical summary and scope

This benchmark reuses Bottle's original fitting/calibration/quality artifacts and
runs new paired timings. It does not represent 30 fresh trainings: the target is
**28 new fixed-protocol fits/evaluations and 2 reused Bottle quality records**.
All original Task 005/006B artifacts and the EfficientAD blocking report are
immutable inputs. EfficientAD remains blocked by its separate teacher-weight
license; this task does not resume it. No data, weights or dependencies are downloaded.

'''
    if summary['aggregate']:
        text+='Unweighted macro results over currently completed, mathematically defined categories:\n\n| Model | Categories | Image AUROC | Image AP | Pixel AUROC | Pixel AP |\n| --- | ---: | ---: | ---: | ---: | ---: |\n'
        for kind in MODELS:
            a=summary['aggregate'][kind]
            text+=f"| {kind} | {sum(k.endswith('/'+kind) for k in rows)} | "+' | '.join(f"{a[k]['macro_mean']:.6f}" if a[k]['macro_mean'] is not None else 'undefined' for k in ['image_auroc','image_ap','pixel_auroc','pixel_ap'])+' |\n'
        text+=('\nThese partial macro averages can cover unequal category sets until all30 finish.\n' if count<30 else '\nBoth models now cover all15 categories. Each metric averages only its defined category values, with counts/medians/ranges retained in the comparison JSON.\n')
    text+='''
## Frozen methods, data and provenance

The authoritative manifest is the fsynced, sealed `outputs/task007/frozen/` bundle;
`manifest.json` and `manifest-identity.json` are validated materializations.
Exact paths/splits/configurations/hashes, dependencies and working-tree state
are in [manifest](../outputs/task007/manifest.json). Seed42, FP32 IEEE, batch1,
256×256 RGB, PIL bilinear resize/no crop/ImageNet mean/std, and original
nearest-resized masks match the prior baselines. Original category test partitions
are kept untouched for fitting/calibration. Each new category reserves
`floor(.2*N)` original training normals for calibration using sorted SHA256
`42:path`; the remainder fit the model. Bottle's exact original168/41/83 split
is preserved. The prior full-dataset validation has3629 training images,1725 test
images (467 normal,1258 anomalous) and1258 masks across15 categories; no decoded duplicates were recorded.
All dataset file SHA256 values are freshly verified at task admission, and all
selected image/mask hashes are reverified at each worker invocation, including
resumption. The previous complete decode audit is reused; a new complete decode
audit is not claimed. Lot/camera/time grouping identities are unavailable.

The existing138,223,492-byte torchvision WRN50-2 ImageNetV1 checkpoint is reused:
SHA256 `95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8`.
Strict loading precedes installed Anomalib2.7.0 module-backed feature extraction;
automatic pretrained downloads are disabled. Task005's reviewed local
noncommercial research-use and ImageNet-derived weight-rights limitations remain;
no new commercial or redistribution clearance is asserted. Images/masks and
panels preserve MVTec attribution and CC BY-NC-SA4.0 notices.

PatchCore retains layers2/3,3×3 local average pooling,1% installed KCenter coreset,
1536-dimensional features and9-neighbor image-score reweighting. Preallocating
one fitting-feature tensor and calling the same installed sampler avoids a second
full feature copy; a synthetic equality test checks it against the original wrapper.
PaDiM retains layers1/2/3,100 seed-selected channels on a64×64 patch grid,
unbiased covariance and installed regularization `(0.01+0.00001)I`.
Per-location Mahalanobis distances are bilinearly resized and sigma4 Gaussian
smoothed; image score is map maximum. All new categories use fixed256-location
chunks through the same installed Gaussian estimator, with CPU-held fitting
features, to bound GPU workspace. This does not reduce the feature dimension.
Tests compare chunked and full statistics on a rank-deficient synthetic example.
At each location the empirical rank is at most `min(Nfit-1,100)`; adding a positive
ridge makes the mathematical covariance SPD even for toothbrush's48 fit normals
(rank at most47). Every newly fitted inverse location passes Cholesky; sampled eigenvalue
condition estimates are recorded in each PaDiM fit result. This is regularized
estimation, not proof that small samples estimate all covariance directions well.

Only fitting normals establish distributions/coresets. Only calibration normals
select image/pixel thresholds: higher95th quantile, strict `>`. Pixel threshold
uses per-image map maxima as in Tasks005/006B. Ranking AUROC/AP use raw continuous
scores, independently of thresholds. No feature/parameter/threshold search uses
test labels or masks. Pixel metrics pool each category's resized pixels; original
full-resolution masks remain retained. Undefined metrics are null, with reason.
Per-defect metrics compare each subtype with the same category normals; repeated
normal counts must not be summed. Precision is TP/(TP+FP), undefined when no
positive prediction; recall and FPR also use explicit valid denominators.

## Experiment matrix and category quality

Groups run in the requested category order: A bottle/cable/capsule/carpet/grid;
B hazelnut/leather/metal_nut/pill/screw; C tile/toothbrush/transistor/wood/zipper.
Within each category the model order alternates by category index (8 PatchCore
first,7 PaDiM first), countering a model always timed second. One GPU worker runs
at a time. All configurations/splits are frozen before new test evaluation.

| Group | Category / model | Status | Fit / cal / test | Image AUROC / AP | Pixel AUROC / AP | Recall / FPR / precision |
| --- | --- | --- | --- | --- | --- | --- |
'''
    for key,e in manifest['experiments'].items():
        exp=root/'experiments'/key;record=read(exp/'record.json') if (exp/'record.json').exists() else {'status':'NOT_STARTED'}
        r=rows.get(key)
        fmt_metric=lambda value:'undefined' if value is None else f'{value:.6f}'
        numbers=['—','—','—'] if r is None else [f"{fmt_metric(r['image_auroc'])} / {fmt_metric(r['image_ap'])}",f"{fmt_metric(r['pixel_auroc'])} / {fmt_metric(r['pixel_ap'])}",' / '.join('undefined' if r[k] is None else f'{r[k]:.6f}' for k in ['recall','fpr','precision'])]
        text+=f"| {e['group']} | {key} | {record['status']} | {len(e['train'])} / {len(e['calibration'])} / {len(e['test'])} | "+' | '.join(numbers)+' |\n'
    text+='''
Exact per-category confusion matrices, thresholds, class/pixel denominators and
per-defect metrics are in `experiments/<category>/<model>/evaluation/result.json`.
Raw maps/masks/scores/ordered paths are saved per image under `evaluation/samples/`.
Bottle references its frozen original NPZ/quality files, with identities bound in
the manifest; it is never inferred again for quality. Each completed record's
validation recomputes all image/pixel/per-defect metrics and verifies masks against
original nearest-resized masks. Macro averages are unweighted across defined
category-level metrics; medians, ranges and valid counts are saved in
[comparison summary](../outputs/task007/comparisons/summary.json). No unrelated
category raw scores are pooled into a global AUROC/AP. The two models evaluate
the same1725 images; they are not3450 independent test examples. Pixel-positive
prevalence varies by category, so AP comparisons across categories also reflect
different class imbalance; exact positives/counts are retained per evaluation. Small calibration/test
normal counts make threshold/FPR estimates uncertain (one FP is1/Nnormal);
no confidence interval or significant-superiority claim is made.

## Paired GPU timing and resources

Each model uses2 CPU threads, eval/inference mode, FP32 IEEE, disabled autocast,
10 warmups and100 measured serial batch1 iterations. Both use the same sorted
category test-image cycle and identical timing boundaries. The full sequence is
decoded before warmup for warm-cache conditions. CUDA synchronization brackets
transfer, model and CPU postprocessing. Decode/resize/normalization, H2D, model
forward, CPU map/score transfer+finite checks+thresholding, and total are recorded
separately with median/p95/mean and raw samples. Serialization/visualizations
are excluded. Throughput is100 divided by summed measured end-to-end seconds.
Model-only and end-to-end timings have distinct meanings.

| Category | Same scheduler session | Model median/p95 ms PC / PaDiM | E2E median/p95 ms PC / PaDiM | E2E images/s PC / PaDiM |
| --- | --- | --- | --- | --- |
'''
    for c,pair in summary.get('paired_timing',{}).items():
        results=[read(root/'experiments'/c/k/'benchmark/result.json') for k in MODELS]
        fmt=lambda key:' / '.join(f"{r['summary'][key]['median']:.3f},{r['summary'][key]['p95']:.3f}" for r in results)
        text+=f"| {c} | {pair['same_session']} | {fmt('model_ms')} | {fmt('end_to_end_ms')} | "+' / '.join(f"{r['throughput_images_per_second']:.3f}" for r in results)+' |\n'
    text+='''
Each benchmark records invocation session, timestamps, GPU temperature/free memory
and available power information. Different-session pairs are explicitly limited;
no same-session claim is inferred merely from file adjacency. Even within a
session, sequential fits/loading and laptop thermal/power/background activity can
confound timing. Alternating order balances order direction across categories,
not every category internally. No privileged power/clock changes are made.
Original Task005/006B timing files remain separate and unchanged; quality/ranking
results are not altered to match timing. Per-stage timing summaries and thermal
snapshots are retained in benchmark result/receipt files.

| Category / model | Checkpoint bytes | Fit peak allocated/reserved bytes | Inference peak allocated/reserved bytes |
| --- | ---: | --- | --- |
'''
    for key in rows:
        exp=root/'experiments'/key;fit=read(exp/'fit/result.json');bench=read(exp/'benchmark/result.json')
        mem=fit.get('memory',fit.get('original_fit',{}).get('fit_memory',{}))
        text+=f"| {key} | {fit['bytes']} | {mem.get('peak_allocated_bytes')} / {mem.get('peak_reserved_bytes')} | {bench['memory']['peak_allocated_bytes']} / {bench['memory']['peak_reserved_bytes']} |\n"
    text+=f'''\nCurrent additional output bytes: **{tree_bytes(root):,}**, below the12GiB ceiling.
All output lives on the C-backed WSL ext4 repository filesystem; no D: storage is
used. Per-stage before/after snapshots and30-second monitor records capture RAM,
VRAM, disk and GPU state. Admission checks require disk reserve and RAM/VRAM
headroom; heuristics do not guarantee every hardware allocation. CUDA failures
stop with memory diagnostics, never silently downgrade to CPU/random weights.
Fitting images are processed singly; PaDiM features are CPU-held, and PatchCore
retains only its required fitting feature tensor on GPU. Dataset images are not
materialized as one GPU image tensor. Workers release tensors/allocator cache
between stages and exit between models. Checkpoint sizes exclude the shared
138MB backbone; reused Bottle fit peaks are historical, while its new inference
peaks are Task007 measurements.

## Crash safety, failures and resumption

Each stage writes into `<stage>.staging`, flushes artifacts, computes SHA256,
seals a receipt and atomically renames the directory. Completion checks receipts,
owner/category/model/config/manifest and artifact bytes, not result-file presence.
Directory creation and promotion fsync parent metadata. The scheduler marks
COMPLETED only after all seven stages and a reaped successful worker. Stage
preflight, fit/reuse, calibration, evaluation, benchmark, validation and finalization
are individually durable. Reopening completed records verifies all stage hashes.
Manifest/sources/input changes are inconsistent and halt, not silently skipped.

Evaluation commits each image's map/mask/score/path/model identity atomically with
an embedded payload hash. Resume validates committed samples and predicts only
missing ones. Incomplete fitting without a committed checkpoint may restart its
unfinished fit; a fully written self-identifying checkpoint is reopened/reused.
Incomplete benchmark/visualization directories are archived intact before retry.
Logs have durable unique attempt reservations and exclusive creation. Scheduler
and GPU file locks prevent overlapping schedulers/workers; an orphan surviving a
scheduler crash retains the GPU lock and must finish before another invocation.
Interruption cleanup reaps workers when the scheduler receives a catchable signal;
SIGKILL/machine failure recovery uses locks and durable filesystem reconciliation.
Filesystem fsync/rename behavior is used, not claimed as protection against all
hardware/filesystem failures or malicious concurrent modifications.

GPU runtimes use isolated network namespaces with only loopback DOWN and failed
direct-IP probes, reusing the existing approved pattern. This is not absolute
denial of host-mediated/Unix-socket channels. No permission control was weakened.
Failure records/process logs preserve exceptions/exits. Systemic identity,
capacity, CUDA OOM, permission or unclassified worker failures halt; isolated diagnosed
category failures remain FAILED and independent categories can proceed. There is
no automatic failed-fit retry; `--retry-failed` is explicit after diagnosis.
An uncatchable signal may leave RUNNING; unlocked workers resume from the earliest
unsealed stage, while live locked workers are awaited. No incomplete evidence is
deleted to make recovery appear clean.

Observed process attempts: **{len(processes)}**; interrupted attempts: **{interrupted}**;
saved worker failure diagnostics: **{len(failure_files)}**. Final per-record statuses
are shown in the matrix. A controlled scheduler restart, if recorded, is explained
in [execution notes](evidence/TASK_007/execution-notes.json) and the evidence directory;
it is not a model-quality retry. Failure/retry details are in `experiments/*/*/process-*.json`, `failure-*.json`,
`attempt-*.json` and `logs/`. [Durable progress](../outputs/task007/PROGRESS.md)
and [machine-readable progress](../outputs/task007/progress.json) show current
counts/group/category/model/stage, failed records, checkpoint and resume command.
Group summaries are updated under `groups/A.json`, `B.json`, `C.json` and the
scheduler proceeds automatically. A full matrix is required for completion.

Exact safe resume command, from the repository root, using normal GPU approval:

```sh
MPLCONFIGDIR=/tmp/task007-mpl .venv/bin/python -B -m multicategory.scheduler --root outputs/task007
```

It skips only hash-validated completed records; do not manually retrain Bottle or
rerun successful quality evaluation. Retained checkpoint path is
`experiments/<category>/<model>/fit/model.pt`; Bottle uses immutable external
references described in its fit result. Numerical source/dependency identities are frozen. Initial and per-stage on-disk
execution-source hashes are retained; those snapshots alone do not prove which
helper version an already-running parent loaded. Bookkeeping/report helpers were
corrected prospectively; no numerical or completed scientific artifact changed.
Final source bytes and [execution notes](evidence/TASK_007/execution-notes.json)
are retained for this distinction. No HEAD commit exists; working-tree
state and content hashes substitute for an unavailable revision identity.

## Visualization, tests and independent review

Every completed record retains `finalization/<defect>.png`, including `good.png`,
showing original/GT/heatmap/thresholded overlay. Selection is the first sorted
filename per available defect subtype, including normals, without cherry-picking.
Panels have per-panel continuous color scales. Attribution is retained in every
finalization directory. The full index is the directory tree under
[experiments](../outputs/task007/experiments/), with each exact panel list in
`finalization/result.json`. Large model/raw/panel outputs remain Git-ignored.

Focused tests cover split generation/Bottle preservation/test exclusion, atomic
stage completion and corrupt/missing/hash-mismatch rejection, actual interrupted
fit and per-image evaluation recovery, manifest publication recovery/identity,
wrong-category unsealed checkpoint rejection, post-preflight input mutation,
regularized rank-deficient Gaussian chunk equivalence, installed coreset-wrapper
equivalence, macro aggregation, alternating timing order and resource/failure rules.
Original baseline tests remain unchanged. Latest test logs are in
[Task007 evidence](evidence/TASK_007/); final results and independent review record
are recorded there when available. Both project-specific review roles confirmed
their actual developer instructions loaded. Pre-run findings on recovery identity,
log retention, fresh input hashes, unfinished checkpoint handling and directory
fsync were corrected before experiments; final artifact/report review remains
separate and must finish before task completion. Reviewers advise and do not edit
results or run experiments. Owner acceptance is a separate authority.

Validation/reproduction commands (no installs/downloads):

```sh
MPLCONFIGDIR=/tmp/task007-mpl .venv/bin/python -B -m unittest discover -s tests -p 'test_*.py'
MPLCONFIGDIR=/tmp/task007-mpl .venv/bin/python -B -m multicategory.scheduler --root outputs/task007
.venv/bin/python -B docs/evidence/TASK_005/RESUME_002/validate_final.py
.venv/bin/python -B docs/evidence/TASK_006/validate.py
MPLCONFIGDIR=/tmp/task007-mpl .venv/bin/python -B -m docs.evidence.TASK_006B.validate
```

The scheduler command is a safe resume/validation command for this matrix, not an
instruction to overwrite completed results. New experiments require a separate
explicit root/config protocol and accounted held-out access.

## Timing and limitations

Original estimates: active engineering45–90min (preflight5–10, scheduler/tests25–50,
analysis/review/report15–30); experiment20–50min provisional; contingency25–60min;
user/approval waiting unknown and separate. Calibration evidence was Task006B's
13.71min recorded work window and119.094s experiment; scaling is uncertain, and
estimates are not execution deadlines. Task007's first recorded clock was
2026-10-29 07:37:22UTC (10:37:22Europe/Istanbul). Per-worker/stage timestamps and
exact commands persist throughout execution; final work-window/experiment totals
will be recorded after finalization. Imports, input verification, metric
recomputation and panels are distinguished from timed forward/end-to-end samples.
Approval/unknown waits are not separately instrumented; overlapping experiment
and engineering time must not be added to the total work window.

Limitations: one seed and fixed hyperparameters, original benchmark train/test
partitions and absent production grouping metadata, small calibration/normal test
counts, resized-mask localization, regularized high-dimensional estimates at lowN,
and laptop thermal/session variability. No repeated-seed uncertainty study,
industrial safety guarantee, deployment/export, universal speedup or significant
algorithm superiority is established. Recommended next step (proposed only) is
owner review and a separately approved robustness/production-shift study with
fresh validation/test evidence. Do not tune on these now-observed held-out tests.
'''
    if (evidence/'timing-final.json').exists():
        text=text.replace('final work-window/experiment totals\nwill be recorded after finalization.', 'final work-window/experiment totals\nare recorded below and in the saved timing record.')
    if review_done:
        text=text.replace('final artifact/report review remains\nseparate and must finish before task completion.', 'final artifact/report review completed with no unresolved actionable findings.')
    if reviews is not None:text+='\nIndependent review record: [reviews.json](evidence/TASK_007/reviews.json).\n'
    if (evidence/'timing-final.json').exists():text+='\nFinal measured timing: `'+json.dumps(read(evidence/'timing-final.json'))+'`.\n'
    atomic_file(Path('docs/TASK_007_MULTICATEGORY_BENCHMARK.md'),lambda f:f.write(text.encode()))


if __name__=='__main__':render(Path('outputs/task007'))
