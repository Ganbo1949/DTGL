# Pretrained Checkpoints

Download the released lossless DTGL checkpoint from [GitHub Releases (`v1.0`)](https://github.com/gbm2025/Ganbo_DTGL/releases/tag/v1.0) and place it in this directory:

| Checkpoint | Split | mKLD (↓) | mSIM (↑) | mNSS (↑) | Download |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `dtgl_best_1.367_0.342_1.413.pth.zip` | FAH (Seen) | **1.367** | **0.342** | **1.413** | [Direct Download (v1.0)](https://github.com/gbm2025/Ganbo_DTGL/releases/download/v1.0/dtgl_best_1.367_0.342_1.413.pth.zip) |

*This archive stores all trained DTGL parameters in lossless FP32 format; the frozen DINO ViT-S/16 backbone auto-loads on first run and reproduces bit-exact outputs (`max_abs_diff = 0.0`). Both `eval.py` and `test_grasp.py` load `.pth.zip` directly.*
