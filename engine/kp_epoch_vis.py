"""
每个 epoch 结束时：在完整验证集上前向一遍，
按关键点向量 SmoothL1（仅可见点）选取 best / median / mean / worst 四个样本，
在 crop 上绘制 GT / Pred 关键点四宫格。
"""

import logging
import os
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.visualization import save_kp_vector_quad_figure


def _kp_err_per_sample(
    kp_pred: torch.Tensor,
    kp_gt: torch.Tensor,
    kp_vis: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """
    逐样本关键点误差（与损失一致：SmoothL1 对可见点求和再按点数归一）。

    Args:
        kp_pred: [B, Nk, 2]
        kp_gt:   [B, Nk, 2]
        kp_vis:  [B, Nk]
    Returns:
        [B] 标量误差（越小越好）
    """
    diff = torch.nn.functional.smooth_l1_loss(
        kp_pred, kp_gt, reduction="none", beta=beta
    )
    diff = diff.sum(dim=-1)
    mask = kp_vis.float()
    denom = mask.sum(dim=1).clamp(min=1e-8) * 2.0
    return (diff * mask).sum(dim=1) / denom


@torch.no_grad()
def run_epoch_keypoint_visualization(
    model: torch.nn.Module,
    val_dataset,
    device: torch.device,
    cfg: dict,
    epoch: int,
    vis_dir: str,
    logger: Optional[logging.Logger] = None,
) -> None:
    """选取 best/median/mean/worst 误差样本，保存关键点 GT/Pred 对比四宫格。"""
    if val_dataset is None:
        return
    if not cfg.get("keypoint", {}).get("enable", False):
        return

    kv = cfg.get("output", {}).get("kp_epoch_vis", {})
    if not kv.get("enable", True):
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

    err_list: list = []
    pred_cpu: list = []

    for batch in loader:
        image = batch["image"].to(device)
        bbox = batch["bbox"].to(device)
        K = batch["K"].to(device)
        kp_gt = batch.get("kp_uv_gt")
        kp_vis = batch.get("kp_vis")
        if kp_gt is None or kp_vis is None:
            return

        kp_gt_d = kp_gt.to(device)
        kp_vis_d = kp_vis.to(device)
        out = model(image, bbox, K)
        kp_pred = out.get("kp_uv")
        if kp_pred is None:
            return

        err_b = _kp_err_per_sample(kp_pred, kp_gt_d, kp_vis_d)
        B = image.shape[0]
        for j in range(B):
            err_list.append(float(err_b[j].item()))
            pred_cpu.append(kp_pred[j].detach().cpu())

    n = len(err_list)
    if n == 0:
        return

    arr = np.array(err_list, dtype=np.float64)
    order = np.argsort(arr)

    idx_best = int(order[0])
    idx_median = int(order[n // 2])
    idx_worst = int(order[-1])

    mean_val = arr.mean()
    idx_mean = int(order[np.argmin(np.abs(arr[order] - mean_val))])

    need = {idx_best, idx_median, idx_mean, idx_worst}
    found = {}
    idx_g = 0
    for batch in loader:
        B = batch["image"].shape[0]
        for j in range(B):
            if idx_g in need:
                found[idx_g] = {
                    "image": batch["image"][j].clone(),
                    "kp_gt": batch["kp_uv_gt"][j].clone(),
                    "kp_vis": batch["kp_vis"][j].clone(),
                }
            idx_g += 1
        if len(found) >= len(need):
            break

    panels = {}
    for key, tidx in [("best", idx_best), ("median", idx_median),
                       ("mean", idx_mean), ("worst", idx_worst)]:
        s = found[tidx]
        panels[key] = {
            "image": s["image"],
            "kp_gt": s["kp_gt"],
            "kp_pred": pred_cpu[tidx],
            "kp_vis": s["kp_vis"],
            "mse": float(arr[tidx]),
        }

    out_path = os.path.join(vis_dir, f"epoch_{epoch + 1:04d}_kp_vector.png")
    save_kp_vector_quad_figure(
        panels=panels,
        save_path=out_path,
        suptitle=f"Epoch {epoch + 1} — Keypoint UV (n={n})",
    )

    if logger:
        logger.info(
            f"Keypoint 向量可视化已保存: {out_path} "
            f"(best err={arr[idx_best]:.6f} idx={idx_best}, "
            f"median={arr[idx_median]:.6f}, "
            f"mean~={arr[idx_mean]:.6f}, "
            f"worst={arr[idx_worst]:.6f})"
        )
