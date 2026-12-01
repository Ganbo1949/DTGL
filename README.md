<div align="center">

# Dexterous Tool Grasping Learning through Functional Contact Alignment Guided by Cross-View Knowledge

[![Project Page](https://img.shields.io/badge/Project_Page-Live-0072B2?style=for-the-badge&logo=githubpages&logoColor=white)](https://gbm2025.github.io/Ganbo_DTGL/)
[![Pretrained Model](https://img.shields.io/badge/Checkpoint-Release_v1.0-2E7D32?style=for-the-badge&logo=pytorch&logoColor=white)](https://github.com/gbm2025/Ganbo_DTGL/releases/tag/v1.0)
![Paper](https://img.shields.io/badge/Paper-Coming_Soon-6E6E6E?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-363636?style=for-the-badge)](LICENSE)

</div>

Official code release for **Dexterous Tool Grasping Learning through Functional Contact Alignment Guided by Cross-View Knowledge (DTGL)**.

> **Project Page & Animated Demonstrations:** https://gbm2025.github.io/Ganbo_DTGL/

---

## Overview

<p align="center">
  <img src="framework.png" alt="Overview of the DTGL Framework" width="100%">
</p>

To learn skill knowledge implicit in the functional contact parts of tools from weakly supervised cross-view visual demonstrations of human-object interactions (without pixel-level masks or dense 3D contact annotations), **DTGL** introduces a two-stage framework:

1. **Cross-View Dual-Prototype Alignment (CVDPA)** (`models/CODA.py`): Under object-response gating, CVDPA decouples object structural features from task-relevant functional contact features and aggregates quality-weighted exocentric prototypes with EMA class anchors to align egocentric dual prototypes and supply a stable cross-view functional teacher reference.
2. **Contact-Knowledge-Guided Spatial Distribution Regularization (FCRL)** (`models/adaptive_loss.py`): Guided by the cross-view functional reference, FCRL fuses multi-source contact priors into a reliability-weighted target distribution and jointly constrains response position, effective area band, and core saliency (paired with uncertainty-based adaptive loss weighting), eliminating centroid drift and non-contact spillover.
3. **Whole-Hand Pose Mapping (WPM)** (see [Project Page](https://gbm2025.github.io/Ganbo_DTGL/) for six-task MuJoCo Shadow Hand rollouts): Aggregates visibility-filtered multi-view 2D contact heatmaps onto the 3D tool surface, establishes a part-aligned operation frame, and solves for executable coordinated wrist–finger configurations under kinematic and collision constraints.

---

## Main Results

### 1. Functional Contact Localization & Efficiency on FAH (Seen)

| Method | mKLD (↓) | mSIM (↑) | mNSS (↑) | Gesture AA (↑) | Params (M) | FLOPs (G) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GAAF-Dex (Baseline) | 1.458 | 0.311 | 1.316 | — | 37.925 | 22.029 | 4.699 |
| **DTGL (Ours)** | **1.367** | **0.342** | **1.413** | **93.48%** | **35.263** | **22.029** | **4.642** |

*Latency is measured as average single-image forward inference time on an NVIDIA RTX 5080 GPU.*

### 2. Six-Task Dexterous Tool Manipulation in MuJoCo (24-DoF Shadow Hand, 300 Trials)

| Task–Tool | Trials | Successes | Success Rate (%) | Mean Surface IoU (%) | Visualization |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hold-Hammer** | 50 | 46 | **92.00** | **89.07** | [Demo](https://gbm2025.github.io/Ganbo_DTGL/) |
| **Press-Drill** | 50 | 40 | **80.00** | 62.00 | [Demo](https://gbm2025.github.io/Ganbo_DTGL/) |
| **Click-Kettle** | 50 | 31 | 62.00 | 60.46 | [Demo](https://gbm2025.github.io/Ganbo_DTGL/) |
| **Clamp-Knife** | 50 | 44 | **88.00** | 59.28 | [Demo](https://gbm2025.github.io/Ganbo_DTGL/) |
| **Grip-Scissors** | 50 | 37 | 74.00 | 69.92 | [Demo](https://gbm2025.github.io/Ganbo_DTGL/) |
| **Open-Valve** | 50 | 49 | **98.00** | **88.69** | [Demo](https://gbm2025.github.io/Ganbo_DTGL/) |
| **Overall** | **300** | **247** | **82.33** | **71.57** | [All 6 GIFs](https://gbm2025.github.io/Ganbo_DTGL/) |

---

## Repository Structure

```text
Ganbo_DTGL/
├── train.py                  # Weakly supervised DTGL training script (CVDPA + FCRL)
├── eval.py                   # Standalone evaluation (mKLD, mSIM, mNSS & gesture AA)
├── test_grasp.py             # Per-task & per-tool functional gesture accuracy evaluation
├── test_grasp_map.py         # Gesture confusion matrices, reliability diagram & t-SNE plots
├── yinshi_labels.json        # 14-class functional gesture one-hot labels for FAH Seen split
├── requirements.txt          # Python dependencies
├── data/
│   ├── datatrain.py          # Cross-view FAH training dataloader (exocentric + egocentric)
│   └── datatest_func.py      # FAH egocentric test dataloader
├── models/
│   ├── GAAF_Dex.py           # DTGL backbone + dual-branch heads + CVDPA & FCRL integration
│   ├── CODA.py               # Cross-View Dual-Prototype Alignment (CVDPA)
│   ├── adaptive_loss.py      # Spatial distribution regularization (FCRL) & adaptive weighting
│   ├── model_util.py         # Model helper utilities
│   └── dino/                 # DINO ViT-S/16 visual backbone and pretrained weight loader
├── utils/
│   ├── evaluation.py         # KLD, SIM, NSS, and accuracy metrics
│   ├── util.py               # Seed, GT mask cache builder (process_gt), optimizer & normalization
│   └── viz.py                # Contact heatmap visualization helpers
└── checkpoints/              # Directory for downloaded pretrained weights
```

---

## Installation

1. **Create a Conda environment (Python 3.10 recommended):**

```bash
conda create -n dtgl python=3.10 -y
conda activate dtgl
```

2. **Install PyTorch (matching your CUDA version) and project dependencies:**

```bash
# Example for CUDA 11.8 / 12.1 (adjust according to your GPU environment)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

> **Backbone Weights:** The frozen DINO ViT-S/16 backbone (`dino_deitsmall16_pretrain.pth`) is automatically downloaded via `torch.hub` on first run (`models/dino/utils.py`).

---

## Dataset Preparation

All visual localization and gesture experiments are conducted on the **FAH** benchmark (18 tools, 6 functional tasks, 14 functional gestures; 3,951 exocentric training images, 1,555 egocentric training images, and 230 annotated egocentric test images). Please obtain the FAH dataset from the [GAAF-Dex repository](https://github.com/yangfan293/GAAF-DEX) and organize it as:

```text
dataset/
└── FAH_git/
    └── Seen/
        ├── trainset/
        │   ├── exocentric/<task>/<tool>/*.jpg
        │   └── egocentric/<task>/<tool>/*.jpg
        └── testset/
            ├── egocentric/<task>/<tool>/*.jpg
            └── GT/<task>/<tool>/*_heatmap.png
```

On the first evaluation run, `Seen_gt.t7` is automatically generated from `testset/GT/` by `process_gt`.

---

## Pretrained Checkpoint

The best DTGL checkpoint achieving the paper's reported localization accuracy (**mKLD = 1.367**, **mSIM = 0.342**, **mNSS = 1.413**) is hosted on [GitHub Releases (`v1.0`)](https://github.com/gbm2025/Ganbo_DTGL/releases/tag/v1.0):

| Checkpoint | Epoch | mKLD (↓) | mSIM (↑) | mNSS (↑) | Size | Download |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `best_aff_model_5_1.367_0.342_1.413.pth` | 5 | **1.367** | **0.342** | **1.413** | 133.8 MB | [Download v1.0](https://github.com/gbm2025/Ganbo_DTGL/releases/download/v1.0/best_aff_model_5_1.367_0.342_1.413.pth) |

```bash
mkdir -p checkpoints
wget -O checkpoints/best_aff_model_5_1.367_0.342_1.413.pth \
  https://github.com/gbm2025/Ganbo_DTGL/releases/download/v1.0/best_aff_model_5_1.367_0.342_1.413.pth
```

---

## Training Details

### Key Hyperparameters

| Category | Setting |
| :--- | :--- |
| **Visual Backbone** | DINO ViT-S/16 (`patch_size=16`, `embed_dim=384`) |
| **Input Resolution** | Resize `512 × 512` → RandomCrop `448 × 448` + RandomHorizontalFlip |
| **Normalization** | `mean = (0.592, 0.558, 0.523)`, `std = (0.228, 0.223, 0.229)` |
| **Exocentric Views** | `num_exo = 3` exocentric views paired per egocentric sample |
| **Optimizer & Schedule** | SGD (`lr=0.002`, `momentum=0.9`, `weight_decay=5e-4`, Nesterov), `StepLR(step_size=5, gamma=0.1)` |
| **Training Schedule** | `batch_size = 32`, `epochs = 15`, trained on 1 × NVIDIA A10 GPU |
| **CVDPA Weights** | `obj_proto=0.20`, `fun_proto=0.18`, `cross_view=0.06`, `dual_div=0.03`, `exo_func_ce=0.50` (`top_k`: obj `20%`, func `12%`, EMA `0.95`) |
| **FCRL Schedule & Weights** | Starts at epoch 3 (3-epoch ramp), `shape_func_residual_weight=0.08`; target priors (`self=0.62`, `teacher=0.30`, `support=0.04`, `prior=0.04`); distribution `0.06`, area band `0.04`, NSS peak `0.10`, contact rank `0.07`, outside suppression `0.06` |
| **Adaptive Loss Weighting** | Uncertainty log-variance weighting starts at epoch 2 (`lr=1e-3`, clamp `[-4.0, 4.0]`) |

### Run Training

```bash
python train.py \
  --data_root ./dataset/FAH_git \
  --divide Seen \
  --batch_size 32 \
  --epochs 15 \
  --lr 0.002 \
  --resize_size 512 \
  --crop_size 448 \
  --gpu 0 \
  --no_coda_si_viz \
  --no_shape_loss_viz
```

*Tip: Omit `--no_coda_si_viz` and `--no_shape_loss_viz` to save intermediate prototype and spatial-regularization diagnostic panels during training.*

---

## Evaluation

### 1. Functional Contact Localization (`mKLD`, `mSIM`, `mNSS`)

```bash
python eval.py \
  --data_root ./dataset/FAH_git \
  --checkpoint ./checkpoints/best_aff_model_5_1.367_0.342_1.413.pth \
  --gpu 0
```

### 2. Functional Gesture Prediction Accuracy (Per-Task & Per-Tool Table)

```bash
python test_grasp.py \
  --data_root ./dataset/FAH_git \
  --model_file ./checkpoints/best_aff_model_5_1.367_0.342_1.413.pth \
  --gesture_label_json ./yinshi_labels.json \
  --gpu 0
```

### 3. Gesture Confusion Heatmaps & t-SNE Visualization

```bash
python test_grasp_map.py \
  --data_root ./dataset/FAH_git \
  --model_file ./checkpoints/best_aff_model_5_1.367_0.342_1.413.pth \
  --gpu 0
```

---

## BibTeX

```bibtex
% Coming soon. BibTeX will be updated upon publication.
```

---

## Acknowledgements

This codebase builds upon [DINO](https://github.com/facebookresearch/dino), [LOCATE](https://github.com/Reagan1311/LOCATE), and [GAAF-Dex](https://github.com/yangfan293/GAAF-DEX). We thank the authors for sharing their code and the FAH dataset.
