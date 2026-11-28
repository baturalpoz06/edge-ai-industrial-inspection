# Third-party notices

This repository contains original project source code and documentation.
It vendors no third-party source files and redistributes no dataset,
pretrained weights, fitted memory banks, checkpoints or binary libraries.
Third-party material is used as installed dependencies or obtained
separately by the user under its own terms. Nothing here relicenses
third-party material.

The original source code and documentation of this project are licensed under
the MIT License ([LICENSE](LICENSE)). The MIT License applies only to that
original material. It does not replace or modify the terms of MVTec AD,
third-party dependencies, pretrained weights, fitted memory banks,
dataset-derived material or any other separately licensed content listed
below.

## Datasets and model weights (not distributed)

| Material | Provider and terms | Use in this project |
| --- | --- | --- |
| MVTec AD | © 2019 MVTec Software GmbH. CC BY-NC-SA 4.0. Bergmann et al., CVPR 2019 and IJCV 2021. | Evaluation dataset. Images, masks and derived media are not included. Users obtain the dataset under its terms. [Terms](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [License](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| Wide ResNet50-2 ImageNet V1 weights (`wide_resnet50_2-95faca4d.pth`) | Published by the torchvision project, trained on ImageNet. | Frozen feature extractor. Weights are not included. [Model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html) |
| DINOv2 ViT-S/14 (`facebook/dinov2-small`) | Meta AI. The pinned model card states Apache-2.0. | Historical feature research only (`learned_localization/`). Weights are not included. [Model card](https://huggingface.co/facebook/dinov2-small) |
| Fitted memory banks and trained checkpoints | Derived locally from MVTec AD normal images and the pretrained features above. | Not included. Their redistribution status depends on the dataset and weight terms and requires a separate review. |

## Software dependencies

The project imports these packages. It does not copy their source code.

| Package | Version | License (per package metadata or upstream) | Use |
| --- | --- | --- | --- |
| PyTorch | 2.14.1 | BSD-3-Clause style, with bundled third-party terms | Tensor computation and CUDA execution |
| torchvision | 0.29.1 | BSD-3-Clause | Wide ResNet50-2 architecture |
| Anomalib | 2.7.0 | Apache-2.0 | PatchCore, PaDiM and SuperSimpleNet model implementations, anomaly-map Gaussian and coreset sampling |
| SuperSimpleNet (as packaged in Anomalib) | — | MIT (original implementation by Rolih et al.) | Historical supervised-localization comparison |
| timm | 1.0.30 | Apache-2.0 | Backbone construction for historical experiments |
| FrEIA | 0.2 | MIT | Required Anomalib dependency |
| Lightning, TorchMetrics | 2.6.6, 1.9.0 | Apache-2.0 | Anomalib dependencies |
| NumPy, SciPy, pandas | 2.2.6, 1.18.1, 3.0.6 | BSD-3-Clause | Numerical processing |
| scikit-learn, scikit-image | 1.9.1, 0.26.0 | BSD-3-Clause | Metrics and image utilities |
| OpenCV (headless) | 4.12.0.88 | Apache-2.0, with bundled third-party notices | Image encoding and rendering |
| Pillow | 12.3.0 | MIT-CMU (HPND) | Image decoding and resizing |
| imagecodecs, OmegaConf, jsonargparse, platformdirs | see `requirements/base.in` | BSD-3-Clause / BSD-3-Clause / MIT / MIT | Anomalib dependencies |
| NVIDIA CUDA runtime, cuDNN and related wheels | pulled in by PyTorch | NVIDIA proprietary license terms | GPU execution, installed by pip and not redistributed |

The PyTorch CUDA wheel pulls in further transitive dependencies with their
own terms. `requirements/base-linux-x86_64-py312.replay.lock` lists the
complete installed set. Review each distribution's license before
redistributing binaries or a container image.

## Method references

The anomaly-detection methods are published research. Their papers are cited
in the README.

- Roth et al., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022.
- Defard et al., *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization*, ICPR Workshops 2021.
- Rolih et al., *SuperSimpleNet: Unifying Unsupervised and Supervised Learning for Fast and Reliable Surface Defect Detection*, ICPR 2024.
- Zagoruyko and Komodakis, *Wide Residual Networks*, BMVC 2016.
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024.
- Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.
