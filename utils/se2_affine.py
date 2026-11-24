"""Batched SE(2)-style crop-plane warp (rotation ° scale about center), differentiable."""

from __future__ import annotations

import math

import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


def apply_se2_affine_batch(
    img: torch.Tensor,
    theta_rad: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """
    Args:
        img: [B, 3, H, W]
        theta_rad: [B] radians CCW about image center
        scale: [B] isotropic zoom (>1 zoom-in)
    """
    deg = theta_rad * (180.0 / math.pi)
    outs = []
    for i in range(img.shape[0]):
        outs.append(
            TF.affine(
                img[i],
                angle=float(deg[i]),
                translate=[0.0, 0.0],
                scale=float(scale[i]),
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.BILINEAR,
            )
        )
    return torch.stack(outs, dim=0)
