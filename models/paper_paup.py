"""PAUP and the shared pose decoder from Eqs. (5)–(11) of the paper."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class _ResidualFFN(nn.Module):
    """Pre-LN + GELU FFN，输出残差相加。"""

    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.fc1(h)
        h = F.gelu(h)
        h = self.dropout(h)
        h = self.fc2(h)
        h = self.dropout(h)
        return x + h


def precision_bias(log_variance: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Center over patches within each image. Keep the RMS in the gradient graph."""
    if log_variance.dtype in (torch.float16, torch.bfloat16):
        log_variance = log_variance.float()
    centered = log_variance - log_variance.mean(dim=-1, keepdim=True)
    rms = (centered.square().mean(dim=-1, keepdim=True) + epsilon).sqrt()
    return -F.softsign(centered / rms)


class PaperPAUP(nn.Module):
    def __init__(self, dim: int, epsilon: float, mask_probability: float, boost: float):
        super().__init__()
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("RMS epsilon must be finite and positive")
        if not 0 <= mask_probability <= 1 or not math.isfinite(boost) or boost < 0:
            raise ValueError("SPM requires a probability in [0, 1] and a nonnegative finite boost")
        self.epsilon = epsilon
        self.mask_probability = mask_probability
        self.boost = boost
        self.content_score = nn.Linear(dim, 1, bias=False)
        hidden = max(dim // 4, 64)
        self.variance_head = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, patches: torch.Tensor):
        log_variance = self.variance_head(patches).squeeze(-1)
        scores = self.content_score(patches).squeeze(-1)
        spm_input = log_variance
        if self.training and self.mask_probability > 0:
            mask = torch.rand(log_variance.shape, device=patches.device) < self.mask_probability
            spm_input = log_variance + self.boost * mask.to(log_variance.dtype)
        attention = (scores + precision_bias(spm_input, self.epsilon)).softmax(dim=-1)
        pooled = (attention.unsqueeze(-1) * patches).sum(dim=1)
        return pooled.to(patches.dtype), attention, log_variance


class PaperPoseHead(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["model"]["embed_dim"]
        head = cfg["model"]["pose_head"]
        pool = head["patch_pool"]
        spm = head["stochastic_patch_mask"]
        self.pool = PaperPAUP(
            dim,
            epsilon=pool["epsilon"],
            mask_probability=spm["prob"] if spm["enable"] else 0.0,
            boost=spm["masked_log_var_boost"],
        )
        width = 2 * dim
        mlp = head["mlp"]
        blocks = [
            _ResidualFFN(width, mlp["ffn_hidden_dim"], mlp["dropout"])
            for _ in range(mlp["num_blocks"])
        ]
        self.decoder = nn.Sequential(*blocks, nn.LayerNorm(width))
        self.pose = nn.Linear(width, 9)
        aleatoric = pool["aleatoric"]
        self.pose_variance = (
            nn.Sequential(nn.Linear(width, dim), nn.GELU(), nn.Linear(dim, 9))
            if aleatoric["enable"] else None
        )
        self.log_min = math.log(aleatoric["var_min"])
        self.log_max = math.log(aleatoric["var_max"])

    def forward(self, structure_cls: torch.Tensor, structure_patches: torch.Tensor, return_variance: bool = True):
        pooled, attention, log_variance = self.pool(structure_patches)
        descriptor = self.decoder(torch.cat([structure_cls, pooled], dim=-1))
        rotation, translation = self.pose(descriptor).split([6, 3], dim=-1)
        result = {
            "r6d_rot": rotation,
            "UxUyUz": translation,
            "patch_log_var": log_variance,
            "patch_precision_attention": attention,
        }
        if return_variance and self.pose_variance is not None:
            # The shared NLL implementation packs its residuals as [U, r6d].
            rot_var, trans_var = self.pose_variance(descriptor).split([6, 3], dim=-1)
            packed = torch.cat([trans_var, rot_var], dim=-1)
            result["log_var_pose"] = packed.clamp(self.log_min, self.log_max)
        return result
