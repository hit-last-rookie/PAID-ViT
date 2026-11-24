"""
Convert SunlampStyleAugmentor param dicts to fixed-length tensors + masks for IllumHead.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

# Order must match IllumHead output indices
ILLUM_KEYS: List[str] = [
    "gamma",
    "clahe",
    "solarize",
    "specular_intensity",
    "specular_count",
    "shadow_alpha",
    "motion_kernel",
    "jpeg_q",
]


def illum_target_dim() -> int:
    return len(ILLUM_KEYS)


def aug_params_dict_to_tensor(
    params: Dict[str, Optional[float]],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
        targets: [K] normalized-ish scalars (zeros where inactive)
        mask:    [K] 1 where supervised, 0 where inactive
    """
    t_list = []
    m_list = []
    for k in ILLUM_KEYS:
        v = params.get(k) if params else None
        if v is None:
            t_list.append(0.0)
            m_list.append(0.0)
            continue
        val = float(v)
        # Light normalization for stability (IllumHead uses BN)
        if k == "gamma":
            nv = (val - 1.0) / 1.0
        elif k == "clahe":
            nv = (val - 2.0) / 2.0
        elif k == "solarize":
            nv = (val - 128.0) / 128.0
        elif k == "specular_intensity":
            nv = (val - 1.65) / 0.35
        elif k == "specular_count":
            nv = (val - 2.0) / 1.0
        elif k == "shadow_alpha":
            nv = (val - 0.5) / 0.2
        elif k == "motion_kernel":
            nv = (val - 5.0) / 2.0
        elif k == "jpeg_q":
            nv = (val - 65.0) / 25.0
        else:
            nv = val
        t_list.append(nv)
        m_list.append(1.0)
    targets = torch.tensor(t_list, device=device, dtype=dtype)
    mask = torch.tensor(m_list, device=device, dtype=dtype)
    return targets, mask


def batch_illum_targets(
    batch_params,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    batch_params: list of dict (per sample) from collate default list of dicts — actually
    DataLoader collates tensor fields; aug params need custom collate or stack in trainer.

    Here expect list length B of dicts -> [B, K], [B, K]
    """
    if batch_params is None:
        k = illum_target_dim()
        z = torch.zeros(0, k, device=device, dtype=dtype)
        return z, z
    rows_t = []
    rows_m = []
    for p in batch_params:
        tt, mm = aug_params_dict_to_tensor(p or {}, device=device, dtype=dtype)
        rows_t.append(tt)
        rows_m.append(mm)
    return torch.stack(rows_t, dim=0), torch.stack(rows_m, dim=0)
