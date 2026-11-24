"""Optional test-time averaging of pose intermediates over photometric or horizontally flipped views."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from models.pose_recovery import PoseRecovery
from utils.geometry import horizontal_flip_r6d


def _build_normalize_stats(
    cfg: dict, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """从 cfg.image.normalize 取 mean/std，返回 broadcast 形状 [1,3,1,1]。"""
    norm_cfg = (cfg.get("image", {}) or {}).get("normalize") or {}
    mean = torch.tensor(
        list(norm_cfg.get("mean", [0.5, 0.5, 0.5])),
        dtype=torch.float32,
        device=device,
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        list(norm_cfg.get("std", [0.25, 0.25, 0.25])),
        dtype=torch.float32,
        device=device,
    ).view(1, 3, 1, 1)
    return mean, std


def flip_horizontal_normalized(
    image_norm: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Horizontal flip in pixel space while preserving normalization stats."""
    pixel = image_norm * std + mean
    pixel = torch.flip(pixel, dims=[3])
    return (pixel - mean) / std


def apply_gamma_normalized(
    image_norm: torch.Tensor,
    gamma: float,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """
    对已 normalize 的 [B,3,H,W] 张量应用 gamma：
        x_pixel ∈ [0,1] = x_norm * std + mean
        x_pixel_g = clamp(x_pixel, 0, 1) ** gamma
        x_norm_new = (x_pixel_g - mean) / std

    Args:
        image_norm: [B,3,H,W]
        gamma: 标量
    Returns:
        [B,3,H,W]
    """
    if abs(gamma - 1.0) < 1e-6:
        return image_norm
    pixel = image_norm * std + mean
    pixel = pixel.clamp(min=1e-6, max=1.0)
    pixel = pixel.pow(gamma)
    return (pixel - mean) / std


@torch.no_grad()
def tta_intermediate_average(
    model: nn.Module,
    image: torch.Tensor,
    bbox: torch.Tensor,
    K: torch.Tensor,
    cfg: dict,
    pose_recovery: Optional[PoseRecovery] = None,
) -> dict:
    """
    多 gamma 视角下前向，对 UxUyUz / r6d_rot 取均值再走 PoseRecovery。

    Args:
        model: 待评估模型；其 forward 应支持 (image, bbox, K) 并返回 dict，
            包含 ``UxUyUz`` 和 ``r6d_rot``
        image: 已 normalize 的图像张量 [B,3,H,W]
        bbox:  [B,4]
        K:     [B,3,3]
        cfg:   全局配置；读取 ``image.normalize`` 与 ``eval.tta``
        pose_recovery: 可选，外部已有实例则复用，避免每次构造

    Returns:
        与 model.forward 同 schema 的 dict（其中 R/t 由平均后的中间量重算）
    """
    tta_cfg = (cfg.get("eval") or {}).get("tta") or {}
    gammas: List[float] = list(tta_cfg.get("gammas", [1.0]))
    if not gammas:
        gammas = [1.0]
    use_flip = bool(tta_cfg.get("flip", False))

    mean, std = _build_normalize_stats(cfg, image.device)

    sum_u = None
    sum_r = None
    last_outputs = None
    weight_total = 0.0

    branches: List[tuple] = []
    for g in gammas:
        branches.append((float(g), False))
        if use_flip:
            branches.append((float(g), True))

    for g, do_flip in branches:
        x = apply_gamma_normalized(image, g, mean, std)
        if do_flip:
            x = flip_horizontal_normalized(x, mean, std)
        out = model(x, bbox, K)
        u = out["UxUyUz"].clone()
        r = out["r6d_rot"].clone()
        if do_flip:
            u[:, 0] = -u[:, 0]
            r = horizontal_flip_r6d(r)
        last_outputs = out
        if sum_u is None:
            sum_u = torch.zeros_like(u)
            sum_r = torch.zeros_like(r)
        sum_u = sum_u + u
        sum_r = sum_r + r
        weight_total += 1.0

    avg_u = sum_u / weight_total
    avg_r = sum_r / weight_total

    if pose_recovery is None:
        pose_recovery = PoseRecovery(cfg).to(image.device)

    rec = pose_recovery(avg_u, avg_r, bbox, K)

    fused = dict(last_outputs) if last_outputs is not None else {}
    fused["UxUyUz"] = avg_u
    fused["r6d_rot"] = avg_r
    fused["R_pred"] = rec["R_pred"]
    fused["t_pred"] = rec["t_pred"]
    return fused
