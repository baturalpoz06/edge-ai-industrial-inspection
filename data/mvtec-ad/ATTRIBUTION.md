# MVTec AD material in this demo

All images, annotations and derived visualizations under `data/mvtec-ad/` are
licensed under the
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/)
(CC BY-NC-SA 4.0). The full license text is in [LICENSE.txt](LICENSE.txt). The
MIT License of the dashboard code does **not** apply to this material.

## Source and attribution

- **Dataset:** MVTec Anomaly Detection Dataset (MVTec AD).
- **Copyright:** Copyright 2019 MVTec Software GmbH.
- **Creators:** Paul Bergmann, Kilian Batzner, Michael Fauser, David Sattlegger and Carsten Steger.
- **Original source:** <https://www.mvtec.com/research-teaching/datasets/mvtec-ad>
- **Citations:**
  - P. Bergmann, M. Fauser, D. Sattlegger and C. Steger, "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019.
  - P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger and C. Steger, "The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", IJCV 129(4), 2021.

The material is provided as-is. The disclaimer of warranties and limitation
of liability in Section 5 of the license apply. The licensor does not endorse
this project or its use of the material. Commercial use requires permission
from MVTec Software GmbH.

## Selection and modifications

The demo uses 32 test images, 8 for each of Bottle, Leather, Carpet and
Screw (2 normal and 6 defective images per category: two images for each of three
defect types, selected by the fixed demo-sample rule of the local dashboard), and the 24 ground-truth masks that belong to the
defective images. The following changes were made:

| File | Content | Modification |
| --- | --- | --- |
| `source-rgb.png` | Original test image | Decoded and re-encoded losslessly as RGB PNG; pixel values unchanged |
| `original.png` | Test image on the evaluation grid | Bilinear resize to 256 × 256 |
| `ground-truth.png` | Defect annotation on the evaluation grid | Nearest-neighbor resize to 256 × 256 |
| `heatmap.png` | Model anomaly map | Derived from the image by the PatchCore 512 model; color-mapped |
| `mask.png` | Predicted defect mask | Model output thresholded at the frozen pixel cutoff |
| `overlay.png` | Predicted mask drawn over the image | Composite of the evaluation-grid image and the predicted mask |
| `error-map.png` | Pixel comparison of the predicted and annotated masks | Green TP, red FP, blue FN, black TN |
| `score-map.npy` | Continuous 256 × 256 float32 anomaly map | Raw model output, lossless |

These adapted files, together with the anomaly scores, decisions and metrics
recorded for them in `data/manifest.json`, are shared under the same
CC BY-NC-SA 4.0 license.
