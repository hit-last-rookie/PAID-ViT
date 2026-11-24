"""
Pose Recovery 几何模块 —— 将网络回归的中间量恢复为最终的旋转和平移

该模块负责将网络回归的中间量恢复为最终的旋转和平移

中间量定义:
    Ux, Uy: 目标在 crop 图中的归一化坐标，参考基准为 crop 中心
             Ux = (u_pixel - crop_cx) / (crop_w / 2)
             Uy = (v_pixel - crop_cy) / (crop_h / 2)
    Uz:     深度的对数编码。
            - 默认（无尺度先验）: Uz = log(Z / Z_ref)，Z_ref=10
            - 尺度先验开启:        Uz = log(Z / Z_prior)，其中
                Z_prior = a · f / crop_side_px   （bbox 表观大小 ∝ 1/Z 的几何先验）
              此时网络只回归"物体朝向引起的表观尺寸偏差"这一小残差，
              绝对尺度由 bbox 几何承载，深度对外观域偏移更鲁棒。
    r6d_rot: 旋转矩阵的 6D 连续表示

恢复流程:
    1) r6d_rot -> R_pred (6D → 旋转矩阵)
    2) Uz -> Z (对数深度解码)
    3) Ux, Uy, Z + crop_params + K -> X, Y (反投影得 3D 平移)

注意：crop_params 由 bbox_to_crop_params() 统一计算，
      gt_pose_to_intermediates() 使用同一函数，保证训练与恢复一致。
"""

import torch
import torch.nn as nn

from utils.geometry import rotation_6d_to_matrix, bbox_to_crop_params


def depth_prior_Z(bbox: torch.Tensor, K: torch.Tensor, depth_scale: float) -> torch.Tensor:
    """
    由 bbox 表观大小给出深度几何先验:  Z_prior = depth_scale · f / crop_side_px。

    crop_side_px 取 crop 的较长边（原图像素），与 dataset 实际 crop 区域一致。
    Args:
        bbox: [B, 4] (x1, y1, x2, y2) —— dataset 输出的实际 crop 区域
        K:    [B, 3, 3]
        depth_scale: 标量常数 a（米），在 train 上拟合使残差 Uz 中位≈0
    Returns:
        Z_prior: [B]
    """
    cp = bbox_to_crop_params(bbox)
    side = torch.maximum(cp["crop_w"], cp["crop_h"]).clamp(min=1.0)
    f = K[:, 0, 0]
    return depth_scale * f / side


class PoseRecovery(nn.Module):
    """
    从中间量恢复最终 6D 位姿 (R, t)

    注意: 该模块不含可学习参数，纯几何计算
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.input_size = cfg["image"]["input_size"]   # (H_crop, W_crop)
        self.Z_ref = 10.0
        # ---- 深度尺度几何先验（可选）----
        sp = (cfg.get("pose_recovery", {}) or {}).get("scale_prior", {}) or {}
        self.use_scale_prior = bool(sp.get("enable", False))
        self.depth_scale = float(sp.get("a", 1.0))

    def forward(
        self,
        UxUyUz: torch.Tensor,
        r6d_rot: torch.Tensor,
        bbox: torch.Tensor,
        K: torch.Tensor,
    ) -> dict:
        """
        从网络输出的中间量恢复绝对位姿

        Args:
            UxUyUz:  [B, 3]  (Ux, Uy, Uz) 中间量
            r6d_rot: [B, 6]  旋转 6D 表示
            bbox:    [B, 4]  crop bbox (x1, y1, x2, y2)
            K:       [B, 3, 3] 相机内参
        Returns:
            dict:
                "R_pred": [B, 3, 3] 预测旋转
                "t_pred": [B, 3]    预测平移
        """
        Ux = UxUyUz[:, 0]
        Uy = UxUyUz[:, 1]
        Uz = UxUyUz[:, 2]

        # ---- Step 1: r6d_rot -> R_pred ----
        R_pred = rotation_6d_to_matrix(r6d_rot)  # [B, 3, 3]

        # ---- Step 2: Uz -> Z ----
        if self.use_scale_prior:
            Z_prior = depth_prior_Z(bbox, K, self.depth_scale)  # [B]
            Z = Z_prior * torch.exp(Uz)
        else:
            Z = self.Z_ref * torch.exp(Uz)  # [B]

        # ---- Step 3: Ux, Uy, Z + crop_params + K -> X, Y ----
        # 使用统一的 bbox_to_crop_params 计算 crop 参考坐标
        cp = bbox_to_crop_params(bbox)

        # Ux, Uy 从 crop 归一化坐标映射回原图像素坐标
        u_pixel = cp["crop_cx"] + Ux * (cp["crop_w"] / 2.0)
        v_pixel = cp["crop_cy"] + Uy * (cp["crop_h"] / 2.0)

        # 反投影: (u, v, Z) -> (X, Y, Z)
        fx = K[:, 0, 0]
        fy = K[:, 1, 1]
        cx = K[:, 0, 2]
        cy = K[:, 1, 2]

        X = (u_pixel - cx) * Z / fx
        Y = (v_pixel - cy) * Z / fy

        t_pred = torch.stack([X, Y, Z], dim=-1)  # [B, 3]

        return {
            "R_pred": R_pred,
            "t_pred": t_pred,
        }


def gt_pose_to_intermediates(
    R_gt: torch.Tensor,
    t_gt: torch.Tensor,
    bbox: torch.Tensor,
    K: torch.Tensor,
    Z_ref: float = 10.0,
    use_scale_prior: bool = False,
    depth_scale: float = 1.0,
) -> dict:
    """
    从 GT 位姿反向构造中间量 —— PoseRecovery.forward 的精确逆过程

    用于:
        1) sanity check: 验证 recovery 的数值正确性
        2) 中间量监督: 为 L_u 和 L_r6d 提供 GT target

    使用与 PoseRecovery 相同的 bbox_to_crop_params()，保证坐标系一致

    Args:
        R_gt:  [B, 3, 3]
        t_gt:  [B, 3]
        bbox:  [B, 4]   
        K:     [B, 3, 3]
        Z_ref: 深度参考值
    Returns:
        dict: {"UxUyUz_gt": [B, 3], "r6d_rot_gt": [B, 6]}
    """
    from utils.geometry import matrix_to_rotation_6d, bbox_to_crop_params

    X, Y, Z = t_gt[:, 0], t_gt[:, 1], t_gt[:, 2]

    # Uz = log(Z / Z_prior)；无先验时 Z_prior = Z_ref
    if use_scale_prior:
        Z_prior = depth_prior_Z(bbox, K, depth_scale)
        Uz = torch.log(Z / Z_prior)
    else:
        Uz = torch.log(Z / Z_ref)

    # R -> r6d_rot
    r6d_rot_gt = matrix_to_rotation_6d(R_gt)  # [B, 6]

    # (X, Y, Z) + K -> 像素坐标
    fx, fy = K[:, 0, 0], K[:, 1, 1]
    cx, cy = K[:, 0, 2], K[:, 1, 2]
    u_pixel = fx * X / Z + cx
    v_pixel = fy * Y / Z + cy

    # 使用统一函数计算 crop 参数
    cp = bbox_to_crop_params(bbox)

    # 像素坐标 -> 归一化 crop 坐标
    Ux = (u_pixel - cp["crop_cx"]) / (cp["crop_w"] / 2.0)
    Uy = (v_pixel - cp["crop_cy"]) / (cp["crop_h"] / 2.0)

    UxUyUz_gt = torch.stack([Ux, Uy, Uz], dim=-1)  # [B, 3]

    return {
        "UxUyUz_gt": UxUyUz_gt,
        "r6d_rot_gt": r6d_rot_gt,
    }
