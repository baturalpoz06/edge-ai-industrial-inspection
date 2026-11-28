# Industrial visual inspection technical report

## Problem and evaluation design

The system detects unusual appearance in industrial imagery with few labeled
defects available during fitting. The engineering goals were to preserve
sensitivity while narrowing pixel-level false positives, measure processing
cost on a local CUDA GPU, and expose observable results through a bounded
dashboard. Detection and localization are separate evaluation problems.
Pixel IoU measures overlap at a fixed cutoff. Pixel average precision measures
ranking across cutoffs. An image can rank strongly while its predicted region
includes a broad halo.

The task series used MVTec AD source images, verified file identities and
explicit splits. Normal-only methods fit representations or banks using
fitting normals and calibrate a higher 95th percentile on reserved normals.
The pixel cutoff uses an upper quantile of per-image maximum pixel scores.
This yields an image-normal score operating rule and does not estimate a
population pixel false-positive rate. Learned comparisons using annotated
source masks are shown separately. The historical evaluations use the same
four selected category cohorts in the later research. Repeated retrospective
inspection and unavailable production lot, camera and object-group identities
limit inferences about independence and external performance.
[Architecture and split flow](ARCHITECTURE.md)

The machine-readable companion records full-precision values and the original
evidence identities. Displays in this report round only at the presentation
boundary. Tracks with different categories, grids, supervision and clocks
have distinct table scopes. [Evidence and exact values](PROJECT_RESULTS.json)

## Baseline selection and calibration

| Stage and evidence | Research question and method | Verified outcome and engineering decision | Remaining limit |
| --- | --- | --- | --- |
| TASK 005 PatchCore baseline | Fit a coreset of normal Bottle features and lock cutoffs from reserved normals. | Image AUROC 1.000000 and pixel AP 0.765878 on 83 Bottle test images. Established the reference and reproducible split. | One category, 256 × 256 input and grid, retrospective data. |
| TASK 006B PaDiM | Compare a 100-feature Gaussian baseline against the same Bottle source identities. | Image AUROC 0.998413 and pixel AP 0.740061. PaDiM was also an informative latency comparison. | The Bottle timing and rankings do not predict the multicategory outcome. |
| TASK 007 multicategory benchmark | Run the two normal-only 256 pipelines with explicit splits over all 15 MVTec AD categories. | PatchCore ranked higher on category-macro image and pixel metrics and remained the research reference. | The 15-category comparison is distinct from the final four-category selection. |
| TASK 008 calibration robustness | Examine normal-score rank granularity, resampling and frozen historical false alarms. | Frozen 256 PatchCore flagged 25/32 Leather and 10/28 Carpet normals. Retained original cutoffs and documented finite-sample uncertainty. | High AUROC can coexist with a poor locked operating point. The study does not establish calibration shift causation or population FPR. |

**TASK 007 category-macro rankings, 15 categories and 1,725 test images.**
Pixel rankings use the legacy 256 × 256 grid.

| Model | Image AUROC | Pixel AUROC | Pixel AP |
| --- | ---: | ---: | ---: |
| PatchCore | 0.979951 | 0.980553 | 0.594880 |
| PaDiM | 0.917344 | 0.961513 | 0.447641 |

## Localization investigations

| Stage and evidence | Research question and method | Verified outcome and engineering decision | Remaining limit |
| --- | --- | --- | --- |
| TASK 013 SuperSimpleNet | Compare a synthetic-anomaly-supervised pipeline, built from original normal source images, with legacy normal-only baselines on the same four categories. | Macro image AUROC 0.872712 and common-grid pixel IoU 0.230032. It gained some IoU over PatchCore 256 while reducing image recall and pixel AP. Retained PatchCore. | Synthetic training supervision, four categories and historical shifts. |
| TASK 014 spatial diagnosis | Separate interpolation and Gaussian changes from fixed 32 × 32 patch scores; inspect spatial FP bands. | Positive support extended well beyond defect boundaries before rendering. Changing Gaussian sigma had different effects at the original cutoff and with normal recalibration. Justified testing input resolution. | Fixed features cannot isolate receptive-field, aggregation or bank effects. |
| TASK 015 high-resolution PatchCore | Compare 256, 384 and 512 inputs with equal bank cardinality per category, recalibration on the same normal sources and a matched output grid. | 512 reached 0.35556658 IoU and 0.90750759 recall and reduced far false positives. Retained the 512 pipeline at its locked operating point. | Input resolution changes both sampling and receptive-field geometry; precision differs considerably by category. |
| TASK 016 controlled multi-branch localization | Develop feature and map combinations under normal-only calibration. | The quality and balanced arms reached 0.3880 and 0.3872 IoU, with recall 0.4872 and 0.5514. Kept the high-recall reference. | Reducing FP by suppressing positives also removed substantial true support. |
| TASK 017 hybrid learned segmentation | Separate track A (target-category normals plus synthetic defects) from track B (auxiliary supervision with annotated masks from other categories). | Track A: the synthetic-supervised residual decoder reached 0.2896 locked IoU at 0.8646 recall; the DINOv2 normal reference bank reached 0.1757 IoU at 0.4662 recall, with its recipe selected on synthetic development evidence. Track B: auxiliary-supervised map-only segmentation reached 0.3283 IoU at 0.8673 recall; the auxiliary-supervised DINO hybrid reached 0.2955 IoU at 0.9634 recall. Kept PatchCore 512. | Supervised transfer has a different information budget. None achieved the joint target or consistently met category recall guards. |
| TASK 018 reference-conditioned localization | Compare A (PatchCore 512), B (A plus local feature contrast) and C (B plus normal-reference-conditioned discrepancy) at locked cutoffs and on guarded retrospective frontiers. | Local feature contrast (B) reached locked IoU 0.39916 at 0.80339 recall. Normal-reference-conditioned localization (C) reached 0.37508 at 0.61222 recall. Neither met the joint objective and category guards. At recall ≥0.90 with guards, shared IoU was 0.36106 / 0.30729 / 0.25796 for reference A / B / C. Closed the design and retained the reference. | Retrospective frontiers diagnose score ordering. Thresholds selected from them cannot be deployed. |

**TASK 015 matched normal-only localization, four categories, common 256 × 256
output grid, locked operating points.** These rows separate input resolution
from the evaluation grid.

| Input side | Pixel IoU | Pixel recall | Pixel AP |
| --- | ---: | ---: | ---: |
| 256 | 0.2001 | 0.9103 | 0.5516 |
| 384 | 0.2850 | 0.9205 | 0.6129 |
| 512 | 0.35556658 | 0.90750759 | 0.63875417 |

At native 512 resolution with its independently calibrated cutoff, pixel IoU
was 0.3958 and pixel recall was 0.8480. This uses differently sampled masks
and a different operating point. The selected 256-grid result retains
0.90750759 pixel recall. The **0.60 IoU and 0.90 recall joint objective
was unmet**. Even the optimistic retrospective category-specific guarded
upper IoU bound for PatchCore 512 in TASK 018 was 0.38765. Measured improvements
in ranking or overlap in one regime did not certify the joint requirement.

## Robustness and acquisition quality

| Stage and evidence | Research question and method | Verified outcome and engineering decision | Remaining limit |
| --- | --- | --- | --- |
| TASK 012 legacy corruption study | Apply paired perturbations to fixed legacy PatchCore 256 predictions on 15 categories. | Legacy macro image false-positive rate reached 1.00 under the stronger tested blur setting. Retained the fixed reference and recorded the vulnerability. | Synthetic changes do not represent plant frequency or independently verified post-transform labels. |
| TASK 019 corruption and advisory quality | Apply paired photometric and geometric changes at the 512 operating point. Compare scoring all frames with a separately calibrated abstention policy. | Raw common-grid IoU fell to 0.0531 at sigma 2 input-pixel blur, 0.0288 in the stronger relative-field-of-view condition, 0.1231 under the specified noise, and 0.1748 at JPEG quality 70. The gate flagged 9/210 calibration normals and 62/121 clean test normals. Clean coverage was 368/484; correctly detected defects fell from 344 to 290 under abstention. Disabled automatic rejection. | Results describe these synthetic severities and retrospective samples. The quality score is advisory and has no field-calibrated failure probability. |

Macro recall weights categories equally. Counts such as 344 detected
defects pool images and use a different denominator. In the operational
dashboard, diagnostic measurements are computed independently and preserve
the PatchCore score, image decision and mask.

## CUDA runtime and dashboard

| Stage and evidence | Research question and method | Verified outcome and engineering decision | Remaining limit |
| --- | --- | --- | --- |
| TASK 020 runtime optimization | Compare eager FP32, direct common-map generation, precomputed bank norms, channels-last and backbone FP16 under matched CUDA conditions. | Cached norms preserved outputs and reduced median 2.85% and p95 9.12% while raising allocator peaks. FP16 changed 806 binary mask pixels. The frozen adoption gate retained `pytorch-cuda-reference`. | Benchmarks describe one RTX 4050 and local inputs. ONNX Runtime and TensorRT were absent. |
| TASK 021 dashboard integration | Integrate the public runtime API with loopback HTTP, replay, annotation display, quality diagnostics and exact mask rendering. | Eight actual normal/defective representatives matched direct scores, maps, masks and decisions exactly. Chrome verified zero painted pixels outside the mask, in-browser opacity and view changes, and upload behavior. | One verified desktop browser/viewport and a representative parity subset. No live industrial camera or physical calibration. |

| Scope | Boundary | Median | p95 |
| --- | --- | ---: | ---: |
| TASK 020 native reference | File decode through the final 256-grid prediction | 67.44 ms | 92.05 ms |
| TASK 021 direct reference | Matched replay source files, direct call | 66.76 ms | 81.77 ms |
| TASK 021 dashboard inspection | Decode, runtime and prediction | 78.66 ms | 97.68 ms |
| TASK 021 dashboard worker | Source verification through rendering and asset hashes | 100.01 ms | 116.76 ms |
| TASK 021 render | Visualization and encoding component | 15.77 ms | 18.52 ms |

TASK 020 peaks were 441 MiB allocated and 486 MiB reserved. These are PyTorch
allocator measures and use the TASK 020 workload. TASK 021 observed median
replay throughput was 5.69 FPS across replay blocks, including pacing and
warmup. Theoretical scoring capacity is the reciprocal of the CUDA scoring
duration. Browser transport and painting are asynchronous measurements.

## Final operating point and limits

PatchCore 512 combines category-specific normal banks, competitive image-level
ranking and the localization recall needed for this research operating point.
The selected result is retrospective, covering a **484**-image test cohort
(**121 normal, 363 anomalous**) after fitting and **210 reserved normal**
calibration images. Macro image AUROC is **0.99287397** and image recall
**0.96008403**. Common-grid pixel IoU is **0.35556658**, pixel recall
**0.90750759** and pixel AP **0.63875417**. High image detection performance
coexists with expanded or fragmented masks. Leather false-positive area
and small or weak defects remain material limitations.

Future evaluation would require an independent lot- and camera-grouped
production cohort, documented acquisition conditions, a risk-specific
operating protocol, and external deployment validation. The runtime now
loads an externally configured, integrity-checked artifact bundle. On the
development workstation, that bundle reproduced all 484 frozen predictions
bit for bit. Installation and verification on another machine and GPU have
not been performed. These items describe unresolved engineering needs.
[Exact evidence summary](PROJECT_RESULTS.json)
