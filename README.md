# MDL-Seg

This is the official code repository for the paper "Beyond the Embedding: Manifold-Guided Dynamic Learning for Semi-Supervised Medical Image Segmentation". The complete code is available now.

# MDL-Seg

Official PyTorch implementation for the paper:

**Beyond the Embedding: Manifold-Guided Dynamic Learning for Semi-Supervised Medical Image Segmentation**

The complete training and evaluation code is available in this repository.

## Overview

This repository provides semi-supervised medical image segmentation with domain-aware training, EMA teacher–student optimization, consistency regularization, and (when using the style-routing variant) raw-image–based style extraction for adaptive bottleneck weighting.

## Requirements

- Python ≥ 3.8 (recommended)
- PyTorch + CUDA (match your GPU driver)
- Typical dependencies (install as needed): `numpy`, `torchvision`, `tensorboardX`, `tqdm`, `matplotlib`, `Pillow`, `scipy`, `opencv-python`, `einops`, `timm`, `medpy` (used by `test.py` for HD/ASD metrics)

Example:

```bash
pip install torch torchvision tensorboardX tqdm matplotlib pillow scipy opencv-python einops timm medpy

## Data preparation

Dataloaders expect a layout compatible with the original Fundus / Prostate / MNMS setups used in the project. Default relative paths inside `dataloaders/dataloader.py` often look like `../../data/...`; **you must point `train_data_path` (and test paths in `test.py`) to your local dataset root.**

### Supported datasets in code

| Script | `--dataset` choices |
|--------|---------------------|
| `train_maskupdate_H_training_model_Adaptive_Contrastive_AoA.py` | `fundus`, `prostate` |
| `test.py` | `fundus`, `prostate`, `MNMS` |

Organize data so that `FundusSegmentation` / `ProstateSegmentation` / `MNMSSegmentation` can find `image/` and mask (or label) paths as in `dataloaders/dataloader.py`.

## Important: edit paths before running

In `train_maskupdate_H_training_model_Adaptive_Contrastive_AoA.py`, the block under `if __name__ == "__main__":` currently sets **`snapshot_path`** and **`train_data_path`** to machine-specific directories. **Replace them with your own output folder and dataset root.**

Similarly, `test.py` loads a checkpoint from a hard-coded path when evaluating—**update it** to your trained weights (or extend the script to use `argparse` for `--checkpoint`).

## Training

Example (Prostate, GPU 0, new run folder):

```bash
python train_maskupdate_H_training_model_Adaptive_Contrastive_AoA.py \
  --dataset prostate \
  --save_name my_exp \
  --overwrite \
  --gpu 0 \
  --model unet \
  --max_iterations 30000 \
  --label_bs 4 \
  --unlabel_bs 4
