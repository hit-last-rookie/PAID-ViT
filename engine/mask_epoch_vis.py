"""
每个 epoch 结束时：在完整验证集上统计逐样本 mask IoU，
选取 IoU 中位数与最差样本，保存四列对比图（全图原图 | crop | GT | Pred）。
"""

import logging
import os
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.visualization import (
    per_sample_mask_iou,
    save_mask_median_worst_with_original,
)


def _filename_from_batch(batch: dict, i: int) -> str:
    meta = batch["meta"]
    if isinstance(meta, list):
        return meta[i]["filename"]
    if isinstance(meta, dict):
        fn = meta["filename"]
        if isinstance(fn, (list, tuple)):
            return fn[i]
        return fn
    raise TypeError("unexpected meta type in batch")


def load_original_bgr_as_rgb(images_dir: str, filename: str) -> np.ndarray:
    path = os.path.join(images_dir, filename)
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        return np.zeros((64, 64, 3), dtype=np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@torch.no_grad()
def run_epoch_mask_visualization(
    model: torch.nn.Module,
    val_dataset,
    device: torch.device,
    cfg: dict,
    epoch: int,
    vis_dir: str,
    logger: Optional[logging.Logger] = None,
) -> None:
    if val_dataset is None:
        return

    mv = cfg.get("output", {}).get("mask_epoch_vis", {})
    if not mv.get("enable", True):
        return

    model.eval()
    bs = cfg["eval"]["batch_size"]
    nw = cfg["eval"]["num_workers"]
    loader = DataLoader(
        val_dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        pin_memory=True,
    )

    ious: list = []
    all_logits_cpu: list = []

    for batch in loader:
        image = batch["image"].to(device)
        bbox = batch["bbox"].to(device)
        K = batch["K"].to(device)
        mask_gt = batch["mask_gt"].to(device)

        out = model(image, bbox, K, return_aux=True)
        logits = out["mask_logits"]
        iou_b = per_sample_mask_iou(logits, mask_gt)

        B = image.shape[0]
        for j in range(B):
            ious.append(float(iou_b[j].item()))
            all_logits_cpu.append(logits[j : j + 1].detach().cpu())

    n = len(ious)
    if n == 0:
        return

    arr = np.array(ious, dtype=np.float64)
    order = np.argsort(arr)
    idx_worst = int(order[0])
    idx_median = int(order[n // 2])

    need = {idx_median, idx_worst}
    found = {}
    idx_g = 0
    for batch in loader:
        B = batch["image"].shape[0]
        for j in range(B):
            if idx_g in need:
                fn = _filename_from_batch(batch, j)
                found[idx_g] = {
                    "image": batch["image"][j].clone(),
                    "mask_gt": batch["mask_gt"][j].clone(),
                    "filename": fn,
                }
            idx_g += 1
        if len(found) >= len(need):
            break

    images_dir = val_dataset.images_dir

    def _one(tidx: int):
        s = found[tidx]
        orig_rgb = load_original_bgr_as_rgb(images_dir, s["filename"])
        return {
            "crop": s["image"],
            "mask_gt": s["mask_gt"],
            "mask_logits": all_logits_cpu[tidx],
            "orig": orig_rgb,
            "iou": float(arr[tidx]),
        }

    pm = _one(idx_median)
    pw = _one(idx_worst)

    out_path = os.path.join(vis_dir, f"epoch_{epoch + 1:04d}_mask.png")
    title = (
        f"Epoch {epoch + 1} — Mask IoU 中位数样本 vs 最差样本 "
        f"(验证集 n={n})"
    )
    save_mask_median_worst_with_original(
        median_crop=pm["crop"],
        median_mask_gt=pm["mask_gt"],
        median_mask_logits=pm["mask_logits"],
        median_orig_rgb=pm["orig"],
        median_iou=pm["iou"],
        worst_crop=pw["crop"],
        worst_mask_gt=pw["mask_gt"],
        worst_mask_logits=pw["mask_logits"],
        worst_orig_rgb=pw["orig"],
        worst_iou=pw["iou"],
        save_path=out_path,
        suptitle=title,
    )

    if logger:
        logger.info(
            f"Mask 可视化已保存: {out_path} "
            f"(median IoU={pm['iou']:.4f} idx={idx_median}, "
            f"worst IoU={pw['iou']:.4f} idx={idx_worst})"
        )
