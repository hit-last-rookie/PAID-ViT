"""
几何工具 —— 旋转表示转换、位姿相关的数学运算
"""

import torch
import torch.nn.functional as F
import numpy as np


# =====================================================================
# 旋转表示转换
# =====================================================================

def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """
    将四元数转为 3x3 旋转矩阵

    Args:
        q: [..., 4] 四元数，顺序 (w, x, y, z)
    Returns:
        R: [..., 3, 3] 旋转矩阵
    """
    q = F.normalize(q, dim=-1)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    # 预计算乘积项
    x2, y2, z2 = x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z

    R = torch.stack([
        1 - 2 * (y2 + z2), 2 * (xy - wz),     2 * (xz + wy),
        2 * (xy + wz),     1 - 2 * (x2 + z2), 2 * (yz - wx),
        2 * (xz - wy),     2 * (yz + wx),     1 - 2 * (x2 + y2),
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)

    return R


def rotation_6d_to_matrix(r6d: torch.Tensor) -> torch.Tensor:
    """
    将 6D 旋转表示转换为 3x3 旋转矩阵 (Zhou et al., 2019)

    Args:
        r6d: [..., 6] 6D 旋转向量
    Returns:
        R: [..., 3, 3] 旋转矩阵
    """
    # 取前两个列向量
    a1 = r6d[..., :3]
    a2 = r6d[..., 3:6]

    # Gram-Schmidt 正交化
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)

    # 拼合为旋转矩阵 (列向量排列)
    R = torch.stack([b1, b2, b3], dim=-1)
    return R


def matrix_to_rotation_6d(R: torch.Tensor) -> torch.Tensor:
    """
    将 3x3 旋转矩阵转为 6D 表示（取前两列，按列拼接）

    与 rotation_6d_to_matrix 严格对应:
        r6d[:3]  = R 的第一列
        r6d[3:6] = R 的第二列

    Args:
        R: [..., 3, 3]
    Returns:
        r6d: [..., 6]
    """
    col0 = R[..., :, 0]  # [..., 3]  第一列
    col1 = R[..., :, 1]  # [..., 3]  第二列
    return torch.cat([col0, col1], dim=-1)  # [..., 6]


def geodesic_distance(R1: torch.Tensor, R2: torch.Tensor) -> torch.Tensor:
    """
    计算两个旋转矩阵之间的测地距离（弧度）

    Args:
        R1: [..., 3, 3]
        R2: [..., 3, 3]
    Returns:
        角度误差 (弧度): [...]
    """
    R_diff = torch.matmul(R1.transpose(-1, -2), R2)
    # trace = R_diff 对角线之和
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    # clamp 防止数值不稳定
    cos_angle = (trace - 1.0) / 2.0
    cos_angle = torch.clamp(cos_angle, -1.0 + 1e-7, 1.0 - 1e-7)
    return torch.acos(cos_angle)


def rotation_error_deg(R_pred: torch.Tensor, R_gt: torch.Tensor) -> torch.Tensor:
    """
    计算旋转误差（角度，单位：度）

    Args:
        R_pred: [B, 3, 3]
        R_gt: [B, 3, 3]
    Returns:
        误差角度: [B]
    """
    return torch.rad2deg(geodesic_distance(R_pred, R_gt))


def horizontal_flip_r6d(r6d: torch.Tensor) -> torch.Tensor:
    """
    Map 6D rotation when the crop image is mirrored left-right.

    Uses reflection S = diag(-1, 1, -1) on both Gram-Schmidt columns:
        R'[:, i] = S @ R[:, i], i ∈ {0, 1}
    Consistent with flipping image x while keeping standard pinhole axes.
    """
    c0 = r6d[..., :3]
    c1 = r6d[..., 3:6]
    sgn = r6d.new_tensor([-1.0, 1.0, -1.0])
    return torch.cat([c0 * sgn, c1 * sgn], dim=-1)


def rz_rotate_r6d(theta_rad: torch.Tensor, r6d: torch.Tensor) -> torch.Tensor:
    """
    Left-multiply rotation by Rz(theta): R' = Rz(theta) @ R(r6d).

    theta_rad: scalar or [B] matching batch of r6d [B, 6]
    """
    R = rotation_6d_to_matrix(r6d)
    b = R.shape[0]
    if theta_rad.dim() == 0:
        theta_rad = theta_rad.expand(b)
    cz = torch.cos(theta_rad)
    sz = torch.sin(theta_rad)
    rz = R.new_zeros(b, 3, 3)
    rz[:, 0, 0] = cz
    rz[:, 0, 1] = -sz
    rz[:, 1, 0] = sz
    rz[:, 1, 1] = cz
    rz[:, 2, 2] = 1.0
    Rp = rz @ R
    return matrix_to_rotation_6d(Rp)


def translation_error(t_pred: torch.Tensor, t_gt: torch.Tensor) -> torch.Tensor:
    """
    计算平移误差（L2 距离）

    Args:
        t_pred: [B, 3]
        t_gt: [B, 3]
    Returns:
        误差: [B]
    """
    return torch.norm(t_pred - t_gt, dim=-1)


# =====================================================================
# SPEED+ / SPEC2021 官方位姿得分（与论文 Eq.1–4 一致）
# =====================================================================

# SPEC2021 标注不确定性下的“完美”阈值（HIL / lightbox / sunlamp）
SPEEDPLUS_THETA_Q_DEG = 0.169          # θ_q (°)
SPEEDPLUS_THETA_T_NORM = 2.173e-3      # θ_t = 2.173 mm/m → m/m


def speedplus_pose_errors(
    R_pred: torch.Tensor,
    R_gt: torch.Tensor,
    t_pred: torch.Tensor,
    t_gt: torch.Tensor,
    *,
    use_spec2021: bool = True,
) -> dict:
    """
    SPEED+ 位姿误差（Park et al., SPEED+ 论文 §5.3）。

    - E_t = ‖t̃ − t‖₂
    - E_q = geodesic(R̃, R)  [rad]，与 2·arccos(|⟨q̃,q⟩|) 等价
    - E_pose = E_q + E_t / ‖t‖
    - SPEC2021：若 E_q < θ_q 且 E_t/‖t‖ < θ_t，则 E_pose* = 0，否则 E_pose* = E_pose

    Returns:
        dict: et_m, eq_rad, eq_deg, et_norm, epose, epose_star  （均为 [B]）
    """
    et = translation_error(t_pred, t_gt)
    eq_rad = geodesic_distance(R_pred, R_gt)
    t_norm = torch.norm(t_gt, dim=-1).clamp(min=1e-8)
    et_norm = et / t_norm
    epose = eq_rad + et_norm

    if use_spec2021:
        eq_deg = torch.rad2deg(eq_rad)
        perfect = (eq_deg < SPEEDPLUS_THETA_Q_DEG) & (et_norm < SPEEDPLUS_THETA_T_NORM)
        epose_star = torch.where(perfect, torch.zeros_like(epose), epose)
    else:
        epose_star = epose

    return {
        "et_m": et,
        "eq_rad": eq_rad,
        "eq_deg": torch.rad2deg(eq_rad),
        "et_norm": et_norm,
        "epose": epose,
        "epose_star": epose_star,
    }


# =====================================================================
# Crop 坐标参数 — 所有涉及 Ux/Uy 的模块必须使用此函数，不允许各自重算
# =====================================================================

def bbox_to_crop_params(bbox: torch.Tensor) -> dict:
    """
    从 bbox [B, 4] (x1, y1, x2, y2) 提取 crop 的中心和宽高

    这是 Ux/Uy 归一化坐标的唯一参考基准：
        Ux = (u_pixel - crop_cx) / (crop_w / 2)
        Uy = (v_pixel - crop_cy) / (crop_h / 2)

    Args:
        bbox: [B, 4] (x1, y1, x2, y2) — dataset 输出的实际 crop 区域
    Returns:
        dict: crop_cx, crop_cy, crop_w, crop_h，均为 [B] 张量
    """
    x1, y1, x2, y2 = bbox[:, 0], bbox[:, 1], bbox[:, 2], bbox[:, 3]
    return {
        "crop_cx": (x1 + x2) / 2.0,
        "crop_cy": (y1 + y2) / 2.0,
        "crop_w": x2 - x1,
        "crop_h": y2 - y1,
    }
