"""Small scientific plots and report, rendered from sealed Task 008 results."""
import os
os.environ['MPLCONFIGDIR']='/tmp/task008-mpl'
from pathlib import Path
import json
import numpy as np
from calibration_analysis.run import completed_stage,require_normal_complete
from multicategory.state import atomic_file


def read(p):return json.loads(Path(p).read_text())


def render(root=Path('outputs/task008')):
    m=read(root/'manifest.json');require_normal_complete(root,m)
    if completed_stage(root,'descriptive') is None:raise RuntimeError('Descriptive stage not sealed')
    results={c:read(root/'categories'/c/'result.json') for c in m['categories']}
    context=read(root/'descriptive/original-operating-points.json');p=read(root/'descriptive/prospective.json')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=root/'plots';folder.mkdir(exist_ok=True)
    def save(fig,name):
        atomic_file(folder/name,lambda f:fig.savefig(f,format='png',dpi=150));plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for j,c in enumerate(['leather','carpet']):
        a=np.sort(m['normal_inputs'][c]['scores']);r=results[c]
        axes[0,j].step(a,np.arange(1,len(a)+1)/len(a),where='post');axes[0,j].axvline(r['original_threshold'],color='red',label='Original higher95%');axes[0,j].axvline(r['conformal']['threshold'],color='green',linestyle='--',label='Conformal candidate (unused)');axes[0,j].set(title=f'{c}: calibration normals only (n={len(a)})',xlabel='Image anomaly score',ylabel='Empirical CDF');axes[0,j].legend(fontsize=8)
        with np.load(root/'categories'/c/'distributions.npz') as raw:b=raw['bootstrap_thresholds'].copy()
        axes[1,j].hist(b,bins=25,color='steelblue');axes[1,j].axvline(r['original_threshold'],color='red');axes[1,j].set(xlabel='Bootstrap higher95% threshold',ylabel='Replicates (not independent images)')
    fig.suptitle('Conditional calibration sensitivity; no original test scores');fig.tight_layout();save(fig,'calibration-tails-bootstrap.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,c in zip(axes,['leather','carpet']):
        with np.load(root/'categories'/c/'distributions.npz') as raw:rates=raw['nested_false_alarms']/int(raw['nested_assessment_n'])
        ax.boxplot([rates[:,j] for j in range(rates.shape[1])],tick_labels=['50% pool','75% pool','100% pool']);ax.axhline(.05,color='red',linestyle='--');ax.set(title=c,xlabel='Prespecified inner construction fraction',ylabel='Internal assessment false-alarm fraction')
    fig.suptitle('Repeated nested splits of the same normals; descriptive, correlated replicates');fig.tight_layout();save(fig,'nested-normal-assessment.png')
    fig,ax=plt.subplots(figsize=(9,6));names=m['categories']
    for i,c in enumerate(names):
        r=context[c];lo,hi=r['fpr_two_sided_95_clopper_pearson'];value=r['fpr']
        ax.errorbar(value,i,xerr=[[value-lo],[hi-value]],fmt='o',color='crimson' if c in ['leather','carpet'] else 'steelblue')
    ax.axvline(.05,color='black',linestyle='--',label='5% target (not a guarantee)');ax.set_yticks(range(len(names)),names);ax.invert_yaxis();ax.set(xlabel='Original test-normal FPR and two-sided95% CP interval',title='Frozen Task007 summaries only; independent Bernoulli assumption required');ax.legend();fig.tight_layout();save(fig,'original-fpr-intervals.png')
    text='''# Task 008 — PatchCore calibration robustness and false alarm analysis

Status: **implemented and computed; final validation/review pending**.
This is calibration sensitivity and prospective protocol design, not a new
acceptance experiment, threshold deployment or user milestone acceptance.

## Executive technical summary

All15 retained PatchCore normal-calibration arrays were available, with12–78
normals per category. No model inference, retraining, dataset/model acquisition,
dependency changes or original test-score rescoring was needed. The original
higher95th-percentile thresholds and all Task005/006B/007 outputs remain intact.
Leather and Carpet's high false alarms coexist mathematically with good ranking;
they do not establish a causal explanation such as distribution shift.

The frozen operating points do **not** support a5% production-FPR guarantee.
Sampling uncertainty, finite rank granularity and calibration representativeness
are separate issues. Bootstrap/LOO quantify sensitivity within the observed normal
cohort; they cannot invent its missing tail or representative production data.
No alternative method is selected using the original test, and no winning rule
or replacement threshold is declared.

## Evidence identity and input isolation

[Analysis manifest](../outputs/task008/manifest.json) and its sealed `frozen/`
bundle bind the protocol, numerical sources, dependencies, exact normal sample
paths/scores, checkpoint SHA256 identities and prior artifact hashes. Every run
checks all input and preservation identities before skipping completed analyses.
Each category directory has raw threshold distributions, diagnostic partitions,
result JSON and an immutable receipt. Only normal training-calibration images
enter analysis. Fitting images are disjoint from these and source test partitions.
Recorded decoded duplicate groups are empty; lot/camera/sequence identities are
unavailable. Hash integrity reuses Task007's validated source/split/weight records;
it is not a new full image decode or independent provenance authentication.

Every calibration array matches its exact recorded path list and original
threshold. All14 new-category arrays also exactly match per-image `scores.json`;
Bottle reuses the original41-score calibration list. Checkpoint bytes match the
frozen model identity. Higher scores mean more anomalous; strict `score > t`
classifies anomalies. Scores are retained float32 values represented in JSON,
then analyzed as float64 without changing them. No pixel thresholds are analyzed.

Initialization verifies old artifacts by hashes, without interpreting held-out
predictions for selection. A barrier requires all15 normal-only analyses to be
sealed before descriptive code parses existing `evaluation/result.json` summary
counts. It never loads original held-out scores, prediction maps or masks for
this study. Descriptive summaries do not flow back to calibration functions.
The categories/methods/seeds were prescribed in [protocol](../calibration_analysis/protocol.json)
before resampling. Source test outcomes were already known from Task007; this
is transparently retrospective diagnosis, not a new blinded model comparison.

## Leather and Carpet: normal-only findings

| Category | Calibration n | Original threshold | Higher order rank (1-based) | Bootstrap2.5–97.5% | LOO min–max | Changed removals |
| --- | ---: | ---: | ---: | --- | --- | ---: |
'''
    for c in ['leather','carpet']:
        r=results[c];b=r['bootstrap'];l=r['leave_one_out'];text+=f"| {c} | {r['n']} | {r['original_threshold']:.10f} | {r['empirical_rank_1based']} | {b['p025']:.6f}–{b['p975']:.6f} | {l['min']:.6f}–{l['max']:.6f} | {r['leave_one_out_changed_count']} / {r['n']} |\n"
    text+='''
Both original thresholds are the third largest observed calibration score.
The single largest Leather score is separated from the second largest, yet
replacing that maximum by a still larger synthetic value does not change the
original threshold. Removing the top1 or2 scores lowers the threshold. This is
rank behavior, not evidence that an erroneous single image caused the test FPR.
Synthetic perturbations are labelled stress tests, not new observed images.

| Category | Top3 scores descending | Drop top1 threshold | Drop top2 threshold | Unique / n | Float32 values exact |
| --- | --- | ---: | ---: | --- | --- |
'''
    for c in ['leather','carpet']:
        r=results[c];text+=f"| {c} | "+', '.join(f'{x:.6f}' for x in r['top_scores_descending'][:3])+f" | {r['extreme_sensitivity']['drop_top_1']:.6f} | {r['extreme_sensitivity']['drop_top_2']:.6f} | {r['unique_score_count']} / {r['n']} | {r['exact_float32_values']} |\n"
    text+='''
Quantile interpolation variants (lower/linear/higher/nearest/midpoint) and the
complete tail stress results are retained in category JSON. They are comparisons,
not tuned replacements. Filename-order lag correlations are recorded descriptively;
filenames are not acquisition timestamps, so these are not temporal dependence
tests or proof of independence. No exact decoded duplicate was recorded. Related
objects/lots and repeated acquisition conditions remain unobservable from the
available identifiers. Equal stored arrays are the same inference pass recorded
twice, not independent repeatability measurements.

The frozen shared preprocessing is PIL RGB, bilinear256×256 resize/no crop,
float32 /255 and ImageNet normalization. Calibration and test inference used the
same frozen checkpoint-loading and score code. Existing artifacts give no
identified preprocessing/checkpoint identity mismatch. Runtime preprocessing
parity and deterministic settings are evidence from the prior implementation,
not a new repeated-score experiment. Numerical instability, sampling variation,
limited normal coverage and possible shift remain hypotheses with different
evidence needs. No causal contribution of any one mechanism is measured here.

## Prespecified resampling and sensitivity

Each category has its own NumPy PCG64 stream derived from the first16 hex digits
of SHA256(`42:category:component`), making execution order/resumption irrelevant.
Ordinary bootstrap uses10000 size-n draws with replacement and higher95% quantiles.
Its2.5/97.5 percentile interval is an approximate conditional bootstrap summary,
not an exact confidence interval or a population/production guarantee. It is
bounded by observed calibration score support and cannot generate unseen tails.
LOO removes each normal once, recomputing the same higher rule. Subsets use1000
random permutations with construction fractions25/50/75/100%, floor counts and
minimum2 normals. Complements assess only internal normal false alarms; a full
subset has no assessment and its assessment metric is null.

Nested diagnostics use1000 outer permutations, assessment size
`max(2,floor(.2*n))`, and inner50/75/100% prefixes of the remaining construction
pool. Assessment is disjoint from every inner construction set. No variant is
selected. Across repeats, the same physical images are reused and outcomes are
correlated: 1000 repeats are not1000 independent new datasets or trials. Mean
assessment fractions below are internal sensitivity statistics, not binomial
coverage statements, sample-size multipliers or production-FPR estimates.

| Category | Inner pool fraction | Threshold construction n | Assessment n | Mean internal alarm fraction |
| --- | ---: | ---: | ---: | ---: |
'''
    for c in ['leather','carpet']:
        for r in results[c]['nested']:text+=f"| {c} | {r['fraction']:.2f} | {r['construction_n']} | {r['assessment_n']} | {r['mean_internal_fpr']:.6f} |\n"
    text+='''
Changing construction size changes order-rank granularity as well as score
support. A lower internal alarm fraction is not used to choose a method. All
raw bootstrap thresholds, LOO thresholds, permutations, subset/nested thresholds
and false-alarm counts remain in `outputs/task008/categories/<category>/distributions.npz`.
The saved validator reconstructs diagnostic thresholds/counts from recorded
partitions without new random draws. Only two focus-category normal-score plots
and one frozen-summary forest plot are generated:
[calibration tails/bootstrap](../outputs/task008/plots/calibration-tails-bootstrap.png),
[nested diagnostics](../outputs/task008/plots/nested-normal-assessment.png),
[original FPR intervals](../outputs/task008/plots/original-fpr-intervals.png).

## Finite-sample interpretation and candidate rules

The original NumPy higher rule is `X_(ceil(.95*(n-1))+1)` (1-based), with strict
comparison. Under continuous IID calibration/new normal scores and a fixed model,
an observed order rank k has marginal future exceedance probability
`(n+1-k)/(n+1)`. This is an average over new calibration draws, not a guarantee on
the conditional FPR of this realized threshold. Leather's original rank47 gives
6%; Carpet's rank54 gives5.263%, even under ideal same-distribution sampling.
The empirical label95th percentile is not itself a finite-sample5% guarantee.

For IID continuous scores, `1-F(X_(k)) ~ Beta(n+1-k,k)`. The one-sided95% upper
bound for this random threshold's population tail probability is the95% quantile
of that Beta law. Coverage is over calibration sampling. For ties/atoms and
strict `>` exceedance, the bounds are conservative rather than exact equalities.
They do not require a parametric score-density model, but do require the
same-distribution/independence assumptions. No protection under shift follows.

| Category | Original-rank marginal tail | Original-rank95% tail upper | Conformal rank / candidate threshold | Conformal marginal bound | Best max-score95% tail upper |
| --- | ---: | ---: | --- | ---: | ---: |
'''
    for c in ['leather','carpet']:
        r=results[c];cf=r['conformal'];text+=f"| {c} | {r['empirical_order_statistic_tail']['continuous_iid_marginal_exceedance']:.6f} | {r['empirical_order_statistic_tail']['one_sided_tail_upper']:.6f} | {cf['rank_1based']} / {cf['threshold']:.10f} | {cf['marginal_bound']:.6f} | {r['tail_confidence_rule']['maximum_order_statistic_tail_upper']:.6f} |\n"
    text+='''
Split-conformal uses `k=ceil((n+1)*(1-alpha))`, computed with exact decimal-rational
rank arithmetic. For k<=n choose the kth score; for k=n+1 use a positive-infinity
sentinel, stored as null plus an explicit flag. With n12, a5% target requires
k13: no nontrivial finite distribution-free rank threshold can attain it. At least
19 calibration normals are needed for a finite5% marginal conformal threshold.
Strict comparisons handle ties conservatively without random tie-breaking.

A conformal statement is marginal over exchangeable calibration and next scores,
conditional on a fixed independently trained model, within the prespecified
category population. It is neither a fixed-calibration high-confidence tail bound
nor a per-lot/camera conditional or production guarantee. Valid within-category
exchangeability cannot be inferred just because a method is run separately per
category. No guarantee persists automatically when populations shift.

The conservative tail-confidence candidate selects the smallest observed order
rank whose95% Beta tail upper bound is<=5%. Even the calibration maximum needs
at least59 IID normals. Leather49 and Carpet56 are insufficient; the rule is
reported unavailable, not replaced by an arbitrary extrapolated cutoff. An
infinite threshold would be trivially conservative but alarms never and has no
useful anomaly-recall assurance. Only Hazelnut78 and Screw64 have enough retained
normals for this particular finite95%-confidence5%-tail rule. All methods are
reported without test-based selection or replacing historical thresholds.

## Frozen original operating points: descriptive context only

The following are preexisting Task007 summary counts. No new held-out inference,
rescoring at alternative cutoffs, threshold selection or acceptance testing occurs.
Intervals are two-sided95% Clopper–Pearson (`Beta(.025;x,n-x+1)` lower and
`Beta(.975;x+1,n-x)` upper, with0/1 boundary cases). They have at least nominal
coverage under independent identically distributed Bernoulli normal outcomes
with fixed threshold. They do not guarantee coverage for dependent images,
selected cohorts, mixed unequal probabilities or distribution shift. These are
individual category intervals, not simultaneous bounds across15 categories.
Leather/Carpet were highlighted after prior outcomes were observed; these
intervals do not repair post-selection uncertainty or supply a confirmatory
causal test.

| Category | Cal n | Original threshold | FP / test normals | FPR | Two-sided95% CP interval | Recall | Image AUROC |
| --- | ---: | ---: | --- | ---: | --- | ---: | ---: |
'''
    for c,r in context.items():
        lo,hi=r['fpr_two_sided_95_clopper_pearson'];text+=f"| {c} | {r['calibration_n']} | {r['threshold']:.6f} | {r['false_positives']} / {r['test_normal_n']} | {r['fpr']:.6f} | {lo:.6f}–{hi:.6f} | {r['recall']:.6f} | {r['image_auroc']:.6f} |\n"
    text+='''
Leather retains25/32 false positives, all92 anomalies detected and image AUROC1;
Carpet retains10/28 false positives and88/89 anomaly detections. A threshold can
sit below many normal scores while all anomaly scores still rank above all normals;
AUROC1 and high FPR are mathematically consistent. Perfect ranking does not locate
a transferable cutoff. No conclusion is made about how candidate cutoffs would
perform on these already-observed tests. Even a low observed FPR from a small
normal sample is not by itself a5% confidence bound. The anomaly-rich original
test's precision is not a production predictive-value estimate.

## Prospective independent validation: proposed, not executed

No genuinely new production calibration or acceptance cohort exists in this task.
The following engineering requirements and budgets are proposals for user
approval: per-category FPR<=5% and anomaly recall>=95%, with simultaneous95%
confidence across15 categories and two endpoints each. They are not accepted
industrial requirements or a passed deployment/safety milestone.

1.Define the intended deployment population and sampling units before collection:
independent physical objects, with one preregistered score/decision per object.
Repeated frames/patches of the same object do not increase independent n. Collect
new normals across approved lots, cameras, lighting, shifts, equipment states and
time; retain provenance/group IDs and hashes. Include drift and stale/malformed
input conditions in a separately specified engineering failure-handling protocol.
2.Keep models/preprocessing fixed. Allocate200 genuinely new calibration normals
per category, independent of fitting and final acceptance objects/lots. A candidate
for preregistration is the normal-only95%-confidence5%-tail order-statistic rule;
at n200 its mathematical rank is196 (no numeric score threshold is available
until real data arrive). Choosing it for its formal objective is a proposal, not
a winner selected from the old tests. Freeze method and sample budgets before
new collection, then freeze realized numeric thresholds before any acceptance
outcomes. Record dependencies, seed, hardware, source and all new data identities.
3.Collect a separate fixed acceptance set:200 new independent normals and200
independent labelled anomalies per category (6000 acceptance images), plus3000
calibration normals. Anomaly types/severities and representative or worst-case
stratum mixtures must be preregistered. Do not reuse the original MVTec tests.
Random draws from a fixed deployment mixture support a marginal population claim;
fixed heterogeneous strata require their own valid trial model/gates. A mixture
claim is not a conditional claim for every camera/lot. If extra per-stratum claims
are required, increase multiplicity and sample sizes before seeing outcomes.
4.Use one-sided exact CP bounds at error delta=.05/(15*2) per gate. Bonferroni
controls the family error without assuming independent gates; each binomial gate
still requires independent same-population Bernoulli trials at its frozen threshold.
With n200, pass the normal gate only when FP<=1; pass recall only when FN<=1.
All30 gates must pass, so each reported FPR upper is<=.05 and recall lower>=.95.
Any failed gate rejects acceptance. No optional stopping, repeated peeking,
threshold changes or same-set retesting is permitted. If a gate fails, investigate
using new development/calibration data and design a new independent acceptance
study. Repeated independent studies cannot be run until a pass without
preregistered cross-study error allocation (for example, alpha spending) if a
combined confirmatory claim is intended. No guarantee covers arbitrary future
drift or untested conditions.

Transparent zero-FP examples: `U=1-delta^(1/n)` and minimum
`n=ceil(log(delta)/log(1-target))`:

| Target FPR | One-sided confidence | Minimum independent normals if zero FP |
| --- | --- | ---: |
'''
    for e in p['individual_zero_fp_examples']:text+=f"| {e['target_fpr']:.3f} | 95% | {e['zero_fp_minimum_n']} |\n"
    text+='''
For a single5% endpoint the minimum is59 zero-FP normals;58 is insufficient.
For joint95% coverage of normal FPR and95% recall in one category, Bonferroni
97.5% one-sided bounds require72 zero-error units per endpoint. Across30 gates,
delta=.0016667 gives125 zero-error units per endpoint. All-anomaly successes have
recall lower bound `delta^(1/n)`, so the zero-miss sample-size calculation is
symmetric. These are best-case zero-error minima, not a promise the study passes.
The fixed n200 confidence-budget example tolerates one error per endpoint; its confidence statement
comes from the acceptance data, not resampling existing calibration images.

## Implementation, reproducibility and completion evidence

New scoped code: `calibration_analysis/{statistics,run,validation,report}.py` and
`protocol.json`; focused tests: `tests/test_calibration_analysis.py`; outputs under
ignored `outputs/task008/`; this report and `docs/evidence/TASK_008/`.
The analysis runner atomically freezes a manifest bundle, validates identities,
seals each category with owner/manifest/artifact hashes and checkpoints progress.
An interrupted unsealed stage is archived, not deleted. Valid sealed stages skip
computation on resume. Corrupt/missing/wrong-owner artifacts fail instead of
silently rerunning successful analysis. Numerical source/config changes after
freeze halt. Stable local development-environment configuration and ignore protection are
preserved; transient local runtime state is not treated as immutable science.

Exact commands from the repository root (existing .venv only):

```sh
.venv/bin/python -B -m calibration_analysis.run --root outputs/task008
MPLCONFIGDIR=/tmp/task008-mpl .venv/bin/python -B -m calibration_analysis.report
MPLCONFIGDIR=/tmp/task008-mpl .venv/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

The first command is also the exact safe resume command. It verifies frozen
identities and skips successful analyses. No original task scheduler/model runner
is invoked. New analysis roots or changed methods must be explicitly accounted
for; do not alter existing receipts or scientific outputs to obtain better results.
No Git staging/commit/push/history action, ignore-rule edit, internal-ref change,
download, package change, model-code change, threshold deployment or Task009
execution occurred. Completion/review/test/timing evidence is finalized below.

## Assumptions, limitations and next decision

Observed facts: retained score/path/checkpoint consistency; finite n/rank effects;
conditional bootstrap/LOO/subset variation; fixed original false-alarm counts and
assumption-labelled CP intervals. Hypotheses: incomplete normal coverage, normal
population shift, hidden dependence, or runtime score instability. Current data
cannot separate their causal contributions. No image chronology/group metadata
or repeated-score experiment was added. Resampling cannot establish independent
production representativeness. Conformal/CP/tolerance guarantees require their
stated assumptions, do not establish safety, and are not protected against drift.

Recommended next step: user review of these results and proposed operating
requirements, followed only with separate approval by collection of genuinely new
group-labelled normals/anomalies and preregistration of a fixed calibration and
independent acceptance design. No further tuning of the observed Task007 tests.
No production5%-FPR claim or prospective acceptance pass is supportable here.
'''
    power=read(root/'prospective-power/result.json') if (root/'prospective-power/result.json').exists() else None
    if power is not None:
        chosen=power['first_n_meeting_power_example']
        text+='\n## Prospective sample-size power qualification\n\nThe n200 budget above establishes confidence/error rules, not adequate power. The following analytical examples were specified independently of original outcomes; they assume hypothetical true FPR and false-negative rates, not measured production performance. All30 gates use the same rate in these illustrations. No new image data are created.\n\n| Hypothetical per-gate error rate | n | Max errors | Per-gate pass probability | Family pass lower bound (union) | Family pass if independent gates |\n| --- | ---: | ---: | ---: | ---: | ---: |\n'
        for row in power['fixed_n_examples']:
            text+=f"| {row['hypothetical_error_rate']:.3f} | {row['n']} | {row['max_errors']} | {row['individual_gate_pass_probability']:.6f} | {row['family_pass_lower_union_bound']:.6f} | {row['family_pass_if_independent_equal_rate_gates']:.6g} |\n"
        text+=f"\nAt an assumed true1% error rate per endpoint (99% recall for the anomaly endpoint), ascending fixed-specification enumeration finds **n={chosen['n']} per endpoint**, allowing at most **{chosen['max_errors']} errors**, as the first n through5000 to provide a family-pass lower bound of at least90%. Its per-gate pass probability is {chosen['individual_gate_pass_probability']:.6f}; the union-bound family lower bound is {chosen['family_pass_lower_union_bound']:.6f}. This bound needs no cross-gate independence; the product column assumes independent gates and is illustrative only. The candidate acceptance budget would be {chosen['n']*30} independent units, separate from3000 proposed calibration normals. These are hypothetical planning calculations, not a claim current models attain1% error.\n"
        text+='\nBefore collection, user must approve realistic performance margins, desired power, populations and gate multiplicity; then freeze an appropriate fixed N. The n200 example must not be mistaken for a powered recommendation. More strata or different margins require recalculation before outcomes. No acceptance study has run. [Power specification/results](../outputs/task008/prospective-power/result.json).\n'
    for i in range(1,5):text=text.replace(f'\n{i}.',f'\n{i}. ')
    final_file=Path('docs/evidence/TASK_008/finalization.json')
    if final_file.exists():
        final=read(final_file)
        from multicategory.state import digest
        if final['manifest_sha256']==digest(root/'manifest.json'):
            text=text.replace('**implemented and computed; final validation/review pending**','**implemented, computed and verified**')
            text+=final['scientific_footer']
    atomic_file(Path('docs/TASK_008_CALIBRATION_ROBUSTNESS.md'),lambda f:f.write(text.encode()))
    print('Rendered3 scientific plots and Task008 report from sealed results')


if __name__=='__main__':render()
