# PAID-ViT

**Precision-Aware Illumination-Disentangled Vision Transformer for Spacecraft 6D Pose Estimation**

PAID-ViT estimates the camera-frame rotation and translation of a spacecraft from a target crop, its location in the original image, and camera intrinsics. This repository releases the full training and evaluation configuration described in the paper.

## Highlights

- End-to-end monocular spacecraft 6D pose estimation (no PnP solver at inference)
- **IDTD**: separates pose-relevant structure tokens from illumination-sensitive tokens
- **PAUP**: reliability-aware patch aggregation before pose regression
- Foreground mask supervision, PPC / FPM / SE(2) consistency, and illumination regularization
- Official configs for SPEED+ V2 (synthetic / lightbox / sunlamp)

## Repository layout

```text
configs/     train & eval YAML
datasets/    SPEED+ V2 loader and sunlamp-style augmentation
engine/      Trainer, evaluator, EMA, TTA, visualization
losses/      Pose, mask, illumination, and regularizers
models/      ViT backbone, IDTD, PAUP, pose recovery, mask head
scripts/     train.py / eval.py entry points
tests/       Unit tests (e.g. PAUP)
utils/       Geometry, logging, visualization helpers
```

## Requirements

- Python 3.10+
- A matching PyTorch / torchvision build for your GPU or CPU
- Dependencies in `requirements.txt` (`timm==0.9.16`, OpenCV, PyYAML, SciPy, …)

```bash
python -m pip install -r requirements.txt
```

The training config downloads a pretrained **timm ViT-B/16** backbone on first use.

## Data

Set `data.root` in `configs/train.yaml` and `configs/eval.yaml` to your SPEED+ V2 root. Paths below are relative to that root.

| Split | Images | Pose / box annotations |
| --- | --- | --- |
| Synthetic train | `synthetic/images/` | `synthetic/train.csv` |
| Synthetic val | `synthetic/images/` | `synthetic/val.csv` |
| Lightbox test | `lightbox/images/` | `lightbox/test_lightbox.csv` |
| Sunlamp test | `sunlamp/images/` | `sunlamp/test_sunlamp.csv` |

CSV header:

```text
filename,cx,cy,w,h,q_w,q_x,q_y,q_z,t_x,t_y,t_z
```

- Bounding box: center and size in **original-image pixels**
- Quaternion: **scalar-first**
- Translation: meters

Also provide:

- Binary synthetic masks under `synthetic/mask/synthetic/images/` (`{stem}.png`)
- Optional keypoint CSV for keypoint-region exposure augmentation:  
  `synthetic/heatmap/synthetic_keypoints_projections.csv`  
  with `filename`, `split`, and `kp{k}_u`, `kp{k}_v`, `kp{k}_vis` for `k = 0 … 10`

Data and annotations are obtained separately (not shipped in this repo).

## Training

From the repository root:

```bash
# single process
python scripts/train.py --config configs/train.yaml --no-dist

# multi-GPU example (4 GPUs)
torchrun --nproc_per_node=4 scripts/train.py --config configs/train.yaml --dist
```

Default setup: 90 epochs, seed 42, batch size 24 per GPU, 16 data workers, square-root LR scaling vs. a global batch of 32. Checkpoints and logs are written under `runs/paid_vit/`.

## Evaluation

This release contains **source and configs only**. After training, evaluate the epoch-90 EMA weights:

```bash
python scripts/eval.py \
  --config configs/eval.yaml \
  --checkpoint runs/paid_vit/checkpoints/epoch_90.pth \
  --weight-source ema

python -m unittest discover -s tests -v
```

Metrics are written under `runs/paid_vit/results/`.

## Method (brief)

1. ViT-B/16 extracts CLS and patch tokens from the spacecraft crop.
2. **IDTD** splits tokens into structure and illumination streams.
3. **PAUP** scores each structure patch by relative log-variance / RMS, applies a softsign correction, and (in training) SPM before centering.
4. The decoder fuses the weighted structure-patch sum with the structure CLS token and predicts 6D rotation intermediates plus translation-related intermediates.
5. Camera-geometry recovery uses intrinsics, crop bounds, and a depth-scale coefficient of `1.48132`.

Training uses coarse masks, heteroscedastic intermediate regression, structure–illumination orthogonality, PPC, FPM, SE(2) consistency, and illumination supervision. Standard evaluation uses the structural stream (`return_aux=True` exposes auxiliary outputs).

## Citation

If you use this code, please cite the paper:

```bibtex
@article{xie2026paidvit,
  title   = {Precision-Aware Illumination-Disentangled Vision Transformer for Spacecraft 6D Pose Estimation},
  author  = {Xie, Zongwu and Yang, Yifan and Zhang, Yonglong and Xie, Guanghu and Liu, Yang and Zhang, Shuo},
  journal = {IEEE Sensors Journal},
  year    = {2026},
  note    = {to appear / update DOI when available}
}
```

> Update the BibTeX entry with the final venue metadata and DOI after publication.

## License

This project is released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).

## Acknowledgements

Experiments are designed around the [SPEED+](https://github.com/stanfordasl/space_rendezvous_benchmark) / SPEED+ V2 spacecraft pose benchmark. Thanks to the dataset authors and the open-source PyTorch / timm ecosystems.
