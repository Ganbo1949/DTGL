<div align="center">

# Dexterous Tool Grasping Learning through Functional Contact Alignment Guided by Cross-View Knowledge

[![Project Page](https://img.shields.io/badge/Project_Page-Live-0072B2?style=for-the-badge&logo=githubpages&logoColor=white)](https://ganbo1949.github.io/DTGL/)
[![Pretrained Model](https://img.shields.io/badge/Pretrained_Model-Google_Drive-2E7D32?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/file/d/17PfNqhfxSKlUvlPC7AqAUnEHJIv7X6Pg/view?usp=sharing)
![Paper](https://img.shields.io/badge/Paper-Coming_Soon-6E6E6E?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-363636?style=for-the-badge)](LICENSE)

</div>

Official code repository for **Dexterous Tool Grasping Learning through Functional Contact Alignment Guided by Cross-View Knowledge (DTGL)**.

- **Project Page & Manipulation Visualizations:** https://ganbo1949.github.io/DTGL/
- **Pretrained Checkpoint (`mKLD=1.367, mSIM=0.342, mNSS=1.413`):** [Download `best_aff_model_5_1.367_0.342_1.413.pth` (Google Drive, 133.8 MB)](https://drive.google.com/file/d/17PfNqhfxSKlUvlPC7AqAUnEHJIv7X6Pg/view?usp=sharing)

---

## Overview

<p align="center">
  <img src="docs/framework.png" alt="Overview of the DTGL Framework" width="100%">
</p>

**DTGL** learns tool functional contact knowledge from weakly supervised cross-view human-object interaction demonstrations and translates it into multi-finger dexterous manipulation constraints via three core modules:

- **CVDPA (`models/cvdpa.py`):** Decouples object structural features from functional contact features under object-response gating and aligns egocentric dual prototypes with exocentric teacher references.
- **FCRL (`models/fcrl.py`):** Regularizes the spatial distribution of predicted functional contact heatmaps (position, effective area, and core saliency) to suppress centroid drift and non-contact spillover.
- **WPM:** Fuses visibility-filtered multi-view 2D contact heatmaps onto the 3D tool surface to solve for executable wrist–finger manipulation configurations (see animated six-task rollouts on the [Project Page](https://ganbo1949.github.io/DTGL/)).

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
DTGL/
├── checkpoints/              # Pretrained weights download guide (Google Drive)
├── data/                     # FAH dataloaders & functional gesture labels
├── docs/                     # Project page website (served via GitHub Pages)
├── models/                   # DTGL architecture (dtgl.py, cvdpa.py, fcrl.py, dino/)
├── utils/                    # Evaluation metrics & utilities
├── train.py                  # Weakly supervised DTGL training
├── eval.py                   # Functional contact localization & gesture evaluation
├── test_grasp.py             # Per-task & per-tool functional gesture accuracy
└── requirements.txt          # Python dependencies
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

Download the full pretrained DTGL checkpoint (`best_aff_model_5_1.367_0.342_1.413.pth`, 133.8 MB) from [Google Drive](https://drive.google.com/file/d/17PfNqhfxSKlUvlPC7AqAUnEHJIv7X6Pg/view?usp=sharing) and place it in `checkpoints/`:

```bash
mkdir -p checkpoints
# Optional CLI download via gdown (pip install gdown)
gdown 17PfNqhfxSKlUvlPC7AqAUnEHJIv7X6Pg -O checkpoints/best_aff_model_5_1.367_0.342_1.413.pth
```

### 4. Training

Key training settings: input resized to `512 × 512` and randomly cropped to `448 × 448`, SGD optimizer (`lr=0.002`, `momentum=0.9`, `weight_decay=5e-4`), `batch_size=32`, `epochs=15`.

```bash
python train.py --data_root ./dataset/FAH_git --divide Seen --batch_size 32 --epochs 15 --lr 0.002 --gpu 0
```

### 5. Evaluation

```bash
# Functional contact localization (mKLD, mSIM, mNSS)
python eval.py --data_root ./dataset/FAH_git --checkpoint ./checkpoints/best_aff_model_5_1.367_0.342_1.413.pth --gpu 0

# Functional gesture accuracy
python test_grasp.py --data_root ./dataset/FAH_git --model_file ./checkpoints/best_aff_model_5_1.367_0.342_1.413.pth --gpu 0
```

---

## BibTeX

```bibtex
% Coming soon. BibTeX will be updated upon publication.
```

---

## Acknowledgements

This codebase builds upon [DINO](https://github.com/facebookresearch/dino), [LOCATE](https://github.com/Reagan1311/LOCATE), and [GAAF-Dex](https://github.com/yangfan293/GAAF-DEX). We thank the authors for sharing their code and the FAH dataset.
