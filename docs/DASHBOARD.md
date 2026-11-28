# Inspection dashboard

The dashboard is a local, single-user research application. It runs the
frozen PatchCore 512 runtime on CUDA and displays the results in a browser.
It replays stored dataset images or inspects a local upload. It does not
acquire images from a camera.

## Start and stop

```bash
export INSPECTION_ARTIFACT_ROOT=/path/to/bundle
export INSPECTION_DATASET_ROOT=/path/to/mvtec_ad
.venv/bin/python -B -m dashboard --port 8765
```

When the terminal prints `Dashboard ready`, open
[http://localhost:8765/](http://localhost:8765/). Under WSL2, the Windows
browser reaches the server through localhost forwarding. The server binds
to 127.0.0.1 only, accepts same-origin controls with a per-process session
token, and serves fixed assets. Missing or invalid artifacts stop startup
with a `DASHBOARD ERROR` message. Press **Ctrl+C** to stop the server. The
server waits for in-flight inference and releases the model and the GPU
lease. Only one inference backend runs per lock path
(`INSPECTION_LOCK_PATH`), even on different ports.

## Interface

*Schematic of the desktop evaluation layout. This is not a screenshot.*

```text
┌───────────────────────────── Inspection workspace ─────────────────────────────┐
│ Category · Source (demo / historical evaluation set / local image) · Sample    │
│ Inspect image │ Start replay │ Pause │ Resume │ Next frame │ Stop │ Rate (FPS) │
├──────────────────────────────── Defect visualization ──────────────────────────┤
│ RGB (aligned or original) │ Heatmap │ Binary mask │ Overlay │ Ground truth     │
├────────────────────────────────────────────────────────────────────────────────┤
│ Per-image evaluation: IoU · precision · recall · Dice · TP / FP / FN / TN      │
│ Inspection result · Optional quality diagnostics (advisory only)               │
│ Runtime performance · Loaded model · Session history · Model evidence          │
└────────────────────────────────────────────────────────────────────────────────┘
```

| Area | Behavior |
| --- | --- |
| Inputs | Choose one of four validated categories. Sources are eight fixed demo samples, the 484-image historical evaluation set, or a local image file. Dataset files are hash-checked against the artifact manifest. |
| Single image and replay | **Inspect image** runs one frame. **Start replay** begins dataset replay with pause, resume, next-frame and stop controls. The requested rate defaults to 5 FPS and accepts 0.1 to 30 FPS. Requested rate, processing rate and observed replay throughput are reported separately. |
| Views | RGB aligned to the 256 × 256 evaluation grid, or the verified source at its original resolution. Also the continuous anomaly heatmap, the binary segmentation mask and an overlay of the exact mask with adjustable opacity (default 40%). View changes reuse the cached result and do not rerun inference. |
| Evaluation mode | With **Evaluation annotations** enabled on a dataset source, the five-panel layout adds the ground-truth mask. It also reports per-image IoU, precision, recall and Dice, TP/FP/FN/TN counts over the 65,536 grid pixels, and a pixel error map (green TP, red FP, blue FN, black TN). A zero denominator displays as N/A. Uploads have no annotation. |
| Telemetry | Stage timings for the current frame, processing and transport times, model initialization time, GPU allocator memory and identities of the loaded model and bank. |
| Session history | A bounded history of the latest 60 scalar records. |
| Quality diagnostics | Optional, disabled by default and advisory only. When enabled, acquisition-quality measurements are reported next to the result. They never change the PatchCore score, decision or mask. |
| Model evidence | The frozen retrospective metrics and the historical runtime benchmark, read from the artifact manifest. |

## Interpretation

Cutoffs are frozen and cannot be adjusted in the interface. `NORMAL` is a
model decision at a retrospective research operating point. It does not
certify a part as defect-free. The heatmap is a feature-distance map, not a
calibrated probability. The dashboard has been verified in one desktop
browser and viewport.

MVTec AD images and any visualizations derived from them are © 2019 MVTec
Software GmbH and subject to CC BY-NC-SA 4.0. They are not distributed
with this repository.
