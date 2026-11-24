"""
IDTD — Illumination-Disentangled Token Decomposition

Splits backbone cls / patch tokens into structure (s) and illumination (l) channels;
pose_head consumes only s. IllumHead predicts sunlamp-style aug scalars from l_cls.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class IDTDSplitter(nn.Module):
    """
    Shared per-token MLPs: s = MLP_s(z), l = MLP_l(z) for cls and all patches.
    """

    def __init__(self, embed_dim: int, hidden_mult: float = 2.0, dropout: float = 0.0):
        super().__init__()
        h = max(int(embed_dim * hidden_mult), embed_dim)
        self.mlp_s = nn.Sequential(
            nn.Linear(embed_dim, h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h, embed_dim),
        )
        self.mlp_l = nn.Sequential(
            nn.Linear(embed_dim, h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h, embed_dim),
        )

    def split_cls(self, cls_token: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.mlp_s(cls_token), self.mlp_l(cls_token)

    def split_patches(
        self, patch_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.mlp_s(patch_tokens), self.mlp_l(patch_tokens)


class IllumHead(nn.Module):
    """Predict normalized aug-parameter targets from l_cls."""

    def __init__(
        self,
        embed_dim: int,
        num_targets: int,
        hidden_dim: int = 256,
        use_bn: bool = True,
    ):
        super().__init__()
        self.num_targets = num_targets
        layers = [
            nn.Linear(embed_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim) if use_bn else nn.Identity(),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_targets),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, l_cls: torch.Tensor) -> torch.Tensor:
        return self.net(l_cls)


def orth_cosine_loss(s: torch.Tensor, l: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Mean absolute cosine between paired vectors (per-row for [B,C])."""
    s_n = F.normalize(s, dim=-1, eps=eps)
    l_n = F.normalize(l, dim=-1, eps=eps)
    cos = (s_n * l_n).sum(dim=-1).abs()
    return cos.mean()
