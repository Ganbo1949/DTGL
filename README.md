<div align="center">

# Dexterous Tool Grasping Learning through Functional Contact Alignment Guided by Cross-View Knowledge

[![Project Page](https://img.shields.io/badge/Project_Page-Live-0072B2?style=for-the-badge&logo=githubpages&logoColor=white)](https://gbm2025.github.io/Ganbo_DTGL/)
[![Pretrained Model](https://img.shields.io/badge/Pretrained_Model-Download_v1.0-2E7D32?style=for-the-badge&logo=pytorch&logoColor=white)](https://github.com/gbm2025/Ganbo_DTGL/releases/download/v1.0/dtgl_best_1.367_0.342_1.413.pth.zip)
![Paper](https://img.shields.io/badge/Paper-Coming_Soon-6E6E6E?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-363636?style=for-the-badge)](LICENSE)

</div>

Official code repository for **Dexterous Tool Grasping Learning through Functional Contact Alignment Guided by Cross-View Knowledge (DTGL)**.

- **Project Page & Manipulation Visualizations:** https://gbm2025.github.io/Ganbo_DTGL/
- **Pretrained Checkpoint (`mKLD=1.367, mSIM=0.342, mNSS=1.413`):** [Download `dtgl_best_1.367_0.342_1.413.pth.zip`](https://github.com/gbm2025/Ganbo_DTGL/releases/download/v1.0/dtgl_best_1.367_0.342_1.413.pth.zip)

---

## Overview

<p align="center">
  <img src="framework.png" alt="Overview of the DTGL Framework" width="100%">
</p>

**DTGL** learns tool functional contact knowledge from weakly supervised cross-view human-object interaction demonstrations and translates it into multi-finger dexterous manipulation constraints via three core modules:

- **CVDPA (`models/cvdpa.py`):** Decouples object structural features from functional contact features under object-response gating and aligns egocentric dual prototypes with exocentric teacher references.
- **FCRL (`models/fcrl.py`):** Regularizes the spatial distribution of predicted functional contact heatmaps (position, effective area, and core saliency) to suppress centroid drift and non-contact spillover.
- **WPM:** Fuses visibility-filtered multi-view 2D contact heatmaps onto the 3D tool surface to solve for executable wrist–finger manipulation configurations (see animated six-task rollouts on the [Project Page](https://gbm2025.github.io/Ganbo_DTGL/)).

---

## Key Results

| Benchmark | Key Metrics |
| :--- | :--- |
| **FAH Localization (Seen)** | **mKLD = 1.367**, **mSIM = 0.342**, **mNSS = 1.413** |
| **FAH Functional Gesture** | **Overall Accuracy (AA) = 93.48%** |
| **Six-Task MuJoCo Manipulation (300 trials)** | **Overall Success Rate = 82.33%**, **Mean Surface IoU = 71.57%** |

---

## Repository Structure

```text
Ganbo_DTGL/
├── train.py                  # Weakly supervised DTGL training (CVDPA + FCRL)
├── eval.py                   # Functional contact localization & gesture evaluation
├── test_grasp.py             # Per-task & per-tool functional gesture accuracy
├── gesture_labels.json       # Functional gesture label mapping (FAH Seen)
├── requirements.txt          # Python dependencies
├── data/
│   ├── datatrain.py          # Cross-view training dataset
│   └── datatest.py           # Egocentric test dataset
├── models/
│   ├── dtgl.py               # DTGL network architecture & checkpoint loader
│   ├── cvdpa.py              # Cross-View Dual-Prototype Alignment (CVDPA)
│   ├── fcrl.py               # Contact-Knowledge-Guided Spatial Regularization (FCRL)
│   ├── model_util.py         # Helper functions
│   └── dino/                 # Frozen DINO ViT-S/16 visual backbone
├── utils/
│   ├── evaluation.py         # KLD, SIM, NSS metrics
│   ├── util.py               # Seed, GT mask cache, optimizer & normalization
│   └── viz.py                # Heatmap visualization helpers
└── checkpoints/              # Pretrained weights directory
```

---

## Quick Start

### 1. Environment

```bash
conda create -n dtgl python=3.10 -y
conda activate dtgl
pip install -r requirements.txt
```

The frozen DINO ViT-S/16 backbone weights are downloaded automatically via `torch.hub` on first run.

### 2. Dataset

Prepare the **FAH** dataset under `./dataset/FAH_git/`:

```text
dataset/FAH_git/Seen/
├── trainset/
│   ├── exocentric/<task>/<tool>/*.jpg
│   └── egocentric/<task>/<tool>/*.jpg
└── testset/
    ├── egocentric/<task>/<tool>/*.jpg
    └── GT/<task>/<tool>/*_heatmap.png
```

### 3. Pretrained Model

Download the released checkpoint into `checkpoints/` (lossless FP32 trained weights; loads directly as `.pth.zip` or unzipped `.pth`):

```bash
mkdir -p checkpoints
wget -O checkpoints/dtgl_best_1.367_0.342_1.413.pth.zip \
  https://github.com/gbm2025/Ganbo_DTGL/releases/download/v1.0/dtgl_best_1.367_0.342_1.413.pth.zip
```

### 4. Training

Key training settings: input resized to `512 × 512` and randomly cropped to `448 × 448`, SGD optimizer (`lr=0.002`, `momentum=0.9`, `weight_decay=5e-4`), `batch_size=32`, `epochs=15`.

```bash
python train.py --data_root ./dataset/FAH_git --divide Seen --batch_size 32 --epochs 15 --lr 0.002 --gpu 0
```

### 5. Evaluation

```bash
# Functional contact localization (mKLD, mSIM, mNSS)
python eval.py --data_root ./dataset/FAH_git --checkpoint ./checkpoints/dtgl_best_1.367_0.342_1.413.pth.zip --gpu 0

# Functional gesture accuracy
python test_grasp.py --data_root ./dataset/FAH_git --model_file ./checkpoints/dtgl_best_1.367_0.342_1.413.pth.zip --gpu 0
```

---

## BibTeX

```bibtex
% Coming soon. BibTeX will be updated upon publication.
```

---

## Acknowledgements

We thank the authors of [DINO](https://github.com/facebookresearch/dino) and the FAH benchmark for making their resources publicly available.
