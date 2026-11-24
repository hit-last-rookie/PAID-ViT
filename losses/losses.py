"""
损失函数 —— 旋转、平移、mask、关键点热力图、中间量监督

损失体系:
    L_rot:   旋转矩阵测地距离 (主任务)
    L_trans: 平移 SmoothL1 (主任务)
    L_mask:  BCE + Dice (辅助监督)
    L_kp:    关键点 2D 向量 SmoothL1（仅 vis=1），pred/gt [B, Nk, 2] (辅助监督)
    L_u:     UxUyUz 中间量 SmoothL1 (中间量监督)
    L_r6d:   r6d_rot 6D 旋转表示 SmoothL1 (中间量监督)

中间量监督的作用:
    - 加速 pose head 收敛，直接指导中间量回归方向
    - 降低 recovery 模块把误差放大的风险
    - 便于 debug: 可分别观察"回归错了"还是"恢复错了"
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.geometry import geodesic_distance, rotation_6d_to_matrix


class RotationLoss(nn.Module):
    """测地距离旋转损失 (Geodesic Loss)"""

    def forward(self, R_pred: torch.Tensor, R_gt: torch.Tensor) -> torch.Tensor:
        angle_err = geodesic_distance(R_pred, R_gt)  # [B]
        return angle_err.mean()


class TranslationLoss(nn.Module):
    """平移损失 —— SmoothL1Loss"""

    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.loss_fn = nn.SmoothL1Loss(beta=beta)

    def forward(self, t_pred: torch.Tensor, t_gt: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(t_pred, t_gt)


class MaskLoss(nn.Module):
    """Mask 损失 —— BCE + Dice Loss 的组合"""

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(
        self, mask_logits: torch.Tensor, mask_gt: torch.Tensor
    ) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(mask_logits, mask_gt)

        pred_prob = torch.sigmoid(mask_logits)
        smooth = 1e-5
        intersection = (pred_prob * mask_gt).sum(dim=(1, 2, 3))
        union = pred_prob.sum(dim=(1, 2, 3)) + mask_gt.sum(dim=(1, 2, 3))
        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_loss = 1.0 - dice.mean()

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class KeypointVectorLoss(nn.Module):
    """
    关键点 2D 位置损失 —— 对可见点做 SmoothL1，按 vis 掩码平均。

    pred/gt 为 crop 内归一化坐标 [-1, 1]（与数据集 kp_uv_gt 一致）。
    """

    def __init__(self, beta: float = 0.1):
        super().__init__()
        self.beta = beta

    def forward(
        self,
        kp_pred: torch.Tensor,
        kp_gt: torch.Tensor,
        kp_vis: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            kp_pred: [B, Nk, 2]
            kp_gt:   [B, Nk, 2]
            kp_vis:  [B, Nk]  0/1
        """
        diff = F.smooth_l1_loss(kp_pred, kp_gt, reduction="none", beta=self.beta)
        diff = diff.sum(dim=-1)
        mask = kp_vis.float()
        denom = mask.sum() * 2.0 + 1e-8
        return (diff * mask).sum() / denom


class IntermediateLoss(nn.Module):
    """
    中间量监督 —— 直接监督 pose head 输出的 UxUyUz 和 r6d_rot

    GT 中间量由 gt_pose_to_intermediates() 从 GT 位姿逆向构造，
    使用与 PoseRecovery 相同的 bbox_to_crop_params()，保证坐标系一致

    ``mode=nll``：异方差 Gaussian NLL（需 pose_head 提供 ``log_var_pose`` [B,9]）。
    """

    def __init__(self, beta: float = 0.5, mode: str = "smoothl1"):
        super().__init__()
        self.mode = str(mode).lower()
        self.beta = beta
        self.u_loss_fn = nn.SmoothL1Loss(beta=beta)
        self.r6d_loss_fn = nn.SmoothL1Loss(beta=beta)

    def forward(
        self,
        UxUyUz_pred: torch.Tensor,
        UxUyUz_gt: torch.Tensor,
        r6d_rot_pred: torch.Tensor,
        r6d_rot_gt: torch.Tensor,
        log_var_pose: torch.Tensor = None,
    ) -> dict:
        """
        Args:
            UxUyUz_pred: [B, 3] 网络预测的位移中间量
            UxUyUz_gt:   [B, 3] GT 位姿反向构造的位移中间量
            r6d_rot_pred: [B, 6] 网络预测的旋转 6D 表示
            r6d_rot_gt:   [B, 6] GT 旋转矩阵转换的 6D 表示
        Returns:
            dict: {"loss_u": ..., "loss_r6d": ...}
        """
        if self.mode == "nll" and log_var_pose is not None:
            pred9 = torch.cat([UxUyUz_pred, r6d_rot_pred], dim=-1)
            gt9 = torch.cat([UxUyUz_gt, r6d_rot_gt], dim=-1)
            err = pred9 - gt9
            lv = log_var_pose.clamp(min=-12.0, max=4.0)
            nll = 0.5 * (torch.exp(-lv) * err.square() + lv).mean()
            return {"loss_u": 0.5 * nll, "loss_r6d": 0.5 * nll, "loss_inter_nll": nll}

        loss_u = self.u_loss_fn(UxUyUz_pred, UxUyUz_gt)
        loss_r6d = self.r6d_loss_fn(r6d_rot_pred, r6d_rot_gt)
        return {"loss_u": loss_u, "loss_r6d": loss_r6d}


def illum_param_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    beta: float = 0.2,
) -> torch.Tensor:
    """SmoothL1 on supervised dims only; mask [B,K] in {0,1}."""
    diff = F.smooth_l1_loss(pred, target, reduction="none", beta=beta)
    m = mask.float().clamp(0.0, 1.0)
    denom = m.sum() + 1e-8
    return (diff * m).sum() / denom


def ppc_structure_cosine_loss(s_a: torch.Tensor, s_b: torch.Tensor) -> torch.Tensor:
    """Symmetric stop-gradient cosine hinge (1 - cos)."""
    la = F.smooth_l1_loss(
        F.cosine_similarity(s_a, s_b.detach(), dim=-1),
        torch.ones_like(s_a[:, 0]),
        beta=0.1,
    )
    lb = F.smooth_l1_loss(
        F.cosine_similarity(s_a.detach(), s_b, dim=-1),
        torch.ones_like(s_b[:, 0]),
        beta=0.1,
    )
    return 0.5 * (la + lb)


def ppc_intermediate_loss(
    u_a: torch.Tensor,
    u_b: torch.Tensor,
    r_a: torch.Tensor,
    r_b: torch.Tensor,
    beta: float = 0.05,
) -> torch.Tensor:
    lu = 0.5 * F.smooth_l1_loss(u_a, u_b.detach(), beta=beta) + 0.5 * F.smooth_l1_loss(
        u_a.detach(), u_b, beta=beta
    )
    lr = 0.5 * F.smooth_l1_loss(r_a, r_b.detach(), beta=beta) + 0.5 * F.smooth_l1_loss(
        r_a.detach(), r_b, beta=beta
    )
    return lu + lr


def ppc_kp_loss(
    kp_a: torch.Tensor,
    kp_b: torch.Tensor,
    kp_vis: torch.Tensor,
    beta: float = 0.05,
) -> torch.Tensor:
    m = kp_vis.float().unsqueeze(-1)
    la = (F.smooth_l1_loss(kp_a, kp_b.detach(), reduction="none", beta=beta) * m).sum()
    lb = (F.smooth_l1_loss(kp_a.detach(), kp_b, reduction="none", beta=beta) * m).sum()
    denom = m.sum() * 2.0 + 1e-8
    return 0.5 * (la + lb) / denom


def se2_equivariance_loss(
    UxUyUz_ref: torch.Tensor,
    r6d_ref: torch.Tensor,
    UxUyUz_t: torch.Tensor,
    r6d_t: torch.Tensor,
    theta: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """
    Match transformed intermediates to SE(2) prediction from reference branch.

    theta: [B] radians in-plane; scale: [B] isotropic scale applied to image coords.
    """
    inv_s = 1.0 / scale.clamp(min=1e-4)
    c, s = torch.cos(theta), torch.sin(theta)
    rot = torch.stack([c, -s, s, c], dim=-1).view(-1, 2, 2)
    uv_ref = UxUyUz_ref[:, :2].unsqueeze(-1)
    uv_pred = (rot @ uv_ref).squeeze(-1) * inv_s.unsqueeze(-1)
    lu = F.smooth_l1_loss(UxUyUz_t[:, :2], uv_pred, beta=0.05)

    uz_pred = UxUyUz_ref[:, 2] - torch.log(scale.clamp(min=1e-4))
    lz = F.smooth_l1_loss(UxUyUz_t[:, 2], uz_pred, beta=0.05)

    Rref = rotation_6d_to_matrix(r6d_ref)
    Rpred_t = rotation_6d_to_matrix(r6d_t)
    b = Rref.shape[0]
    rz = Rref.new_zeros(b, 3, 3)
    rz[:, 0, 0] = c
    rz[:, 0, 1] = -s
    rz[:, 1, 0] = s
    rz[:, 1, 1] = c
    rz[:, 2, 2] = 1.0
    R_expect = rz @ Rref
    lr = geodesic_distance(Rpred_t, R_expect).mean()

    return lu + lz + lr


class TotalLoss(nn.Module):
    """
    总损失:
        L_total = w_rot * L_rot + w_trans * L_trans + w_mask * L_mask
                + w_kp * L_kp + w_u * L_u + w_r6d * L_r6d

    位姿估计是主任务，关键点向量与中间量监督加速收敛，mask 辅助泛化
    """

    def __init__(self, cfg: dict):
        super().__init__()
        weights = cfg["train"]["loss_weights"]
        self.w_rot = weights["rotation"]
        self.w_trans = weights["translation"]
        self.w_mask = weights["mask"]
        self.w_kp = weights.get("keypoint", 0.0)
        self.w_u = weights.get("intermediate_u", 0.0)
        self.w_r6d = weights.get("intermediate_r6d", 0.0)
        self.w_inter_nll = float(weights.get("intermediate_nll", 0.2))

        inter_cfg = (cfg.get("train") or {}).get("intermediate") or {}
        inter_mode = str(inter_cfg.get("mode", "smoothl1")).lower()
        inter_beta = float(inter_cfg.get("smoothl1_beta", 0.5))

        self.rot_loss = RotationLoss()
        self.trans_loss = TranslationLoss()
        self.mask_loss = MaskLoss()
        self.kp_loss = KeypointVectorLoss()
        self.intermediate_loss = IntermediateLoss(beta=inter_beta, mode=inter_mode)
        self.intermediate_is_nll = inter_mode == "nll"

        self.use_keypoint = self.w_kp > 0
        self.use_intermediate = (
            (self.w_u > 0)
            or (self.w_r6d > 0)
            or (self.intermediate_is_nll and self.w_inter_nll > 0)
        )

    def forward(
        self,
        R_pred: torch.Tensor,
        R_gt: torch.Tensor,
        t_pred: torch.Tensor,
        t_gt: torch.Tensor,
        mask_logits: torch.Tensor,
        mask_gt: torch.Tensor,
        kp_uv_pred: torch.Tensor = None,
        kp_uv_gt: torch.Tensor = None,
        kp_vis: torch.Tensor = None,
        UxUyUz_pred: torch.Tensor = None,
        UxUyUz_gt: torch.Tensor = None,
        r6d_rot_pred: torch.Tensor = None,
        r6d_rot_gt: torch.Tensor = None,
        log_var_pose: torch.Tensor = None,
    ) -> dict:
        """
        计算全部损失并返回细分项

        Returns:
            dict: loss_total, loss_rot, loss_trans, loss_mask, loss_kp, loss_u, loss_r6d
        """
        l_rot = self.rot_loss(R_pred, R_gt)
        l_trans = self.trans_loss(t_pred, t_gt)
        l_mask = self.mask_loss(mask_logits, mask_gt)

        l_total = self.w_rot * l_rot + self.w_trans * l_trans + self.w_mask * l_mask

        result = {
            "loss_total": l_total,
            "loss_rot": l_rot,
            "loss_trans": l_trans,
            "loss_mask": l_mask,
            "loss_kp": torch.tensor(0.0, device=l_total.device),
            "loss_u": torch.tensor(0.0, device=l_total.device),
            "loss_r6d": torch.tensor(0.0, device=l_total.device),
        }

        # 关键点向量监督
        if self.use_keypoint and kp_uv_gt is not None and kp_vis is not None:
            l_kp = self.kp_loss(kp_uv_pred, kp_uv_gt, kp_vis)
            result["loss_kp"] = l_kp
            result["loss_total"] = result["loss_total"] + self.w_kp * l_kp

        # 中间量监督
        if self.use_intermediate and UxUyUz_gt is not None:
            kw = {}
            if self.intermediate_is_nll and log_var_pose is not None:
                kw["log_var_pose"] = log_var_pose
            inter = self.intermediate_loss(
                UxUyUz_pred, UxUyUz_gt, r6d_rot_pred, r6d_rot_gt, **kw
            )
            result["loss_u"] = inter["loss_u"]
            result["loss_r6d"] = inter["loss_r6d"]
            if self.intermediate_is_nll and log_var_pose is not None:
                nll_v = inter.get(
                    "loss_inter_nll", inter["loss_u"] + inter["loss_r6d"]
                )
                result["loss_total"] = result["loss_total"] + self.w_inter_nll * nll_v
            elif self.intermediate_is_nll and log_var_pose is None:
                # 未产出 log_var_pose 时退回 SmoothL1 组合，仍用 intermediate_nll 权重
                result["loss_total"] = (
                    result["loss_total"]
                    + self.w_inter_nll
                    * (inter["loss_u"] + inter["loss_r6d"])
                )
            else:
                result["loss_total"] = (
                    result["loss_total"]
                    + self.w_u * inter["loss_u"]
                    + self.w_r6d * inter["loss_r6d"]
                )

        return result
