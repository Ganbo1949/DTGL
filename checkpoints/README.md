# Pretrained Checkpoints

Download the full pretrained DTGL checkpoint from [Google Drive](https://drive.google.com/file/d/17PfNqhfxSKlUvlPC7AqAUnEHJIv7X6Pg/view?usp=sharing) and place it in this directory:

| Checkpoint | Split | mKLD (↓) | mSIM (↑) | mNSS (↑) | Size | MD5 | Download |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `best_aff_model_5_1.367_0.342_1.413.pth` | FAH (Seen) | **1.367** | **0.342** | **1.413** | 133.8 MB | `5a1d50c3747558be0c5c1c105cd75350` | [Google Drive](https://drive.google.com/file/d/17PfNqhfxSKlUvlPC7AqAUnEHJIv7X6Pg/view?usp=sharing) |

```bash
mkdir -p checkpoints
# Optional CLI download via gdown (pip install gdown)
gdown 17PfNqhfxSKlUvlPC7AqAUnEHJIv7X6Pg -O checkpoints/best_aff_model_5_1.367_0.342_1.413.pth
```
