"""
可视化工具 —— 保存训练过程中的图像、mask 和位姿结果
"""

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def tensor_to_numpy_image(tensor: torch.Tensor) -> np.ndarray:
    """
    将 [C, H, W] 的图像张量转为 [H, W, C] numpy 数组 (0-1 范围)
    """
    img = tensor.detach().cpu()
    if img.dim() == 3:
        img = img.permute(1, 2, 0)
    img = img.numpy()
    img = np.clip(img, 0.0, 1.0)
    return img


def save_mask_comparison(
    image: torch.Tensor,
    mask_gt: torch.Tensor,
    mask_pred: torch.Tensor,
    save_path: str,
    title: str = "",
) -> None:
    """
    并排保存输入图像、GT mask 和预测 mask 的对比图

    Args:
        image: [3, H, W] 输入图像张量
        mask_gt: [1, Hm, Wm] GT mask 张量
        mask_pred: [1, Hm, Wm] 预测 mask 张量（logits 或 sigmoid 后）
        save_path: 保存路径
        title: 图标题
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    img_np = tensor_to_numpy_image(image)
    gt_np = mask_gt.squeeze(0).detach().cpu().numpy()

    # 如果是 logits，先过 sigmoid（支持 [1,H,W] 或 [1,1,H,W]）
    pred_np = mask_pred.detach().cpu().squeeze()
    if pred_np.dim() != 2:
        pred_np = pred_np.squeeze()
    if pred_np.min() < 0 or pred_np.max() > 1:
        pred_np = torch.sigmoid(pred_np)
    pred_np = pred_np.numpy()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img_np)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    axes[1].imshow(gt_np, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("GT Mask")
    axes[1].axis("off")

    axes[2].imshow(pred_np, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Pred Mask")
    axes[2].axis("off")

    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close(fig)


def per_sample_mask_iou(mask_logits: torch.Tensor, mask_gt: torch.Tensor) -> torch.Tensor:
    """
    逐样本 mask IoU（sigmoid 后与 GT 二值 mask 计算）。

    Args:
        mask_logits: [B, 1, H, W]
        mask_gt:     [B, 1, H, W] 取值 0~1
    Returns:
        [B] IoU，取值约 [0, 1]
    """
    pred = torch.sigmoid(mask_logits)
    eps = 1e-6
    inter = (pred * mask_gt).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + mask_gt.sum(dim=(1, 2, 3)) - inter
    return inter / (union + eps)


# ImageNet 反标准化 (与 SPEEDplusV2Dataset 一致)
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def denormalize_imagenet(image_chw: torch.Tensor) -> np.ndarray:
    """[3,H,W] 张量 → [H,W,3] float32, 0~1, numpy"""
    x = image_chw.detach().cpu().float()
    mean = _IMAGENET_MEAN.to(x.device)
    std = _IMAGENET_STD.to(x.device)
    x = x * std + mean
    x = x.clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return x


def save_mask_median_worst_with_original(
    *,
    median_crop: torch.Tensor,
    median_mask_gt: torch.Tensor,
    median_mask_logits: torch.Tensor,
    median_orig_rgb: np.ndarray,
    median_iou: float,
    worst_crop: torch.Tensor,
    worst_mask_gt: torch.Tensor,
    worst_mask_logits: torch.Tensor,
    worst_orig_rgb: np.ndarray,
    worst_iou: float,
    save_path: str,
    suptitle: str = "",
) -> None:
    """
    两行 × 四列：原图 (全分辨率) | 网络输入 crop | GT mask | Pred mask。
    上行：验证集 mask IoU 排名为中位数的样本；下行：IoU 最差样本。
    """
    d = os.path.dirname(save_path)
    if d:
        os.makedirs(d, exist_ok=True)

    def _pred_np(m_logits: torch.Tensor) -> np.ndarray:
        # 单样本 logits 常为 [1,1,H,W]；仅 squeeze(0) 会得到 [1,H,W]，imshow 需要 [H,W]
        t = m_logits.detach().cpu().squeeze()
        if t.dim() != 2:
            t = t.squeeze()
        if t.min() < 0 or t.max() > 1:
            t = torch.sigmoid(t)
        return t.numpy()

    def _imshow_orig(ax, arr: np.ndarray):
        if arr.dtype == np.uint8:
            ax.imshow(arr)
        else:
            ax.imshow(np.clip(arr.astype(np.float32), 0, 1))

    fig, axes = plt.subplots(2, 4, figsize=(16, 9))

    def _fill_row(
        r: int,
        crop: torch.Tensor,
        m_gt: torch.Tensor,
        m_log: torch.Tensor,
        orig: np.ndarray,
        row_label: str,
    ) -> None:
        crop_vis = denormalize_imagenet(crop)
        gt_np = m_gt.squeeze(0).detach().cpu().numpy()
        pred_np = _pred_np(m_log)
        _imshow_orig(axes[r, 0], orig)
        axes[r, 0].set_title(f"{row_label} | 原图 (全图)")
        axes[r, 0].axis("off")
        axes[r, 1].imshow(crop_vis)
        axes[r, 1].set_title("输入 crop")
        axes[r, 1].axis("off")
        axes[r, 2].imshow(gt_np, cmap="gray", vmin=0, vmax=1)
        axes[r, 2].set_title("GT mask")
        axes[r, 2].axis("off")
        axes[r, 3].imshow(pred_np, cmap="gray", vmin=0, vmax=1)
        axes[r, 3].set_title("Pred mask")
        axes[r, 3].axis("off")

    _fill_row(
        0, median_crop, median_mask_gt, median_mask_logits, median_orig_rgb,
        f"IoU 中位数={median_iou:.4f}",
    )
    _fill_row(
        1, worst_crop, worst_mask_gt, worst_mask_logits, worst_orig_rgb,
        f"IoU 最差={worst_iou:.4f}",
    )

    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def save_training_curves(
    losses_dict: dict,
    save_path: str,
) -> None:
    """
    保存训练损失曲线

    Args:
        losses_dict: {"loss_total": [...], "loss_rot": [...], ...}
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    for name, values in losses_dict.items():
        ax.plot(values, label=name)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title("Training Losses")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close(fig)


def _project_cam_point_to_crop(
    P: np.ndarray,
    K: np.ndarray,
    bbox: np.ndarray,
    out_h: int,
    out_w: int,
) -> Optional[Tuple[float, float]]:
    """相机坐标系 3D 点 → 全图像素 → crop 内像素 (列 u, 行 v)。"""
    X, Y, Z = float(P[0]), float(P[1]), float(P[2])
    if Z <= 1e-6:
        return None
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    u = fx * X / Z + cx
    v = fy * Y / Z + cy

    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    cw = x2 - x1
    ch = y2 - y1
    if cw <= 1e-6 or ch <= 1e-6:
        return None

    uc = (u - x1) / cw * (out_w - 1)
    vc = (v - y1) / ch * (out_h - 1)
    return uc, vc


def _axis_segments_from_pose(
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
    bbox: np.ndarray,
    out_h: int,
    out_w: int,
    axis_len_m: float,
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """
    物体坐标系三轴：原点为 t，方向为 R 的三列（相机系下）。

    Returns:
        最多三条线段 ((u0,v0), (u1,v1))，位于 crop 像素空间。
    """
    segs = []
    origin = t.reshape(3)
    if origin[2] <= 1e-6:
        return segs

    for a in range(3):
        direc = R[:, a]
        end = origin + axis_len_m * direc
        p0 = _project_cam_point_to_crop(origin, K, bbox, out_h, out_w)
        p1 = _project_cam_point_to_crop(end, K, bbox, out_h, out_w)
        if p0 is None or p1 is None:
            continue
        segs.append((p0, p1))
    return segs


def save_val_pose_quad_figure(
    panels: Dict[str, Dict[str, Any]],
    cfg: dict,
    save_path: str,
    title_prefix: str = "",
    pose_vis_cfg: Optional[dict] = None,
) -> None:
    """
    四宫格：best / median / mean / worst，叠画 GT 虚线轴与预测实线轴。

    颜色约定: X 红, Y 绿, Z 蓝。
    """
    pose_vis_cfg = pose_vis_cfg or {}
    d = os.path.dirname(save_path)
    if d:
        os.makedirs(d, exist_ok=True)

    inp = cfg["image"]["input_size"]
    out_h, out_w = int(inp[0]), int(inp[1])

    axis_len = float(pose_vis_cfg.get("axis_length_m", 0.35))
    colors = pose_vis_cfg.get(
        "axis_colors",
        [(0.95, 0.2, 0.2), (0.2, 0.75, 0.25), (0.2, 0.45, 0.95)],
    )

    order = ["best", "median", "mean", "worst"]
    titles_cn = {
        "best": "综合误差最小",
        "median": "综合误差中位数",
        "mean": "最接近平均误差",
        "worst": "综合误差最大",
    }

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes_flat = axes.flatten()

    for ax_idx, key in enumerate(order):
        ax = axes_flat[ax_idx]
        if key not in panels:
            ax.axis("off")
            ax.set_title(f"{titles_cn[key]} (无数据)")
            continue

        p = panels[key]
        img = denormalize_imagenet(p["image"])
        ax.imshow(img, origin="upper")

        R_gt = np.asarray(
            p["R_gt"].numpy() if torch.is_tensor(p["R_gt"]) else p["R_gt"],
            dtype=np.float64,
        )
        t_gt = np.asarray(
            p["t_gt"].numpy() if torch.is_tensor(p["t_gt"]) else p["t_gt"],
            dtype=np.float64,
        ).reshape(3)
        R_pred = np.asarray(
            p["R_pred"].numpy() if torch.is_tensor(p["R_pred"]) else p["R_pred"],
            dtype=np.float64,
        )
        t_pred = np.asarray(
            p["t_pred"].numpy() if torch.is_tensor(p["t_pred"]) else p["t_pred"],
            dtype=np.float64,
        ).reshape(3)

        K = np.asarray(
            p["K"].numpy() if torch.is_tensor(p["K"]) else p["K"],
            dtype=np.float64,
        )
        bbox = np.asarray(
            p["bbox"].numpy() if torch.is_tensor(p["bbox"]) else p["bbox"],
            dtype=np.float64,
        )

        z_ref = max(float(np.linalg.norm(t_gt)), float(np.linalg.norm(t_pred)), 1e-3)
        alen = max(axis_len, 0.05 * z_ref)

        segs_gt = _axis_segments_from_pose(R_gt, t_gt, K, bbox, out_h, out_w, alen)
        segs_pr = _axis_segments_from_pose(R_pred, t_pred, K, bbox, out_h, out_w, alen)

        for si, seg in enumerate(segs_gt):
            (u0, v0), (u1, v1) = seg
            c = colors[si % len(colors)]
            ax.plot(
                [u0, u1], [v0, v1],
                linestyle="--", linewidth=2.6, color=c, alpha=0.95,
            )
        for si, seg in enumerate(segs_pr):
            (u0, v0), (u1, v1) = seg
            c = colors[si % len(colors)]
            ax.plot(
                [u0, u1], [v0, v1],
                linestyle="-", linewidth=2.0, color=c, alpha=0.88,
            )

        ax.set_xlim(0, out_w - 1)
        ax.set_ylim(out_h - 1, 0)
        ax.set_aspect("equal")
        ax.axis("off")

        sub = (
            f"{titles_cn[key]}\n"
            f"combined={p['combined']:.3f} | "
            f"rot={p['rot_deg']:.2f}° | trans={p['trans_m']:.4f}m"
        )
        ax.set_title(sub, fontsize=10)

    fig.suptitle(
        title_prefix + "\n虚线=GT 真值坐标系 | 实线=预测坐标系 | 颜色: X红 Y绿 Z蓝",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_kp_vector_quad_figure(
    panels: Dict[str, Dict[str, Any]],
    save_path: str,
    suptitle: str = "",
) -> None:
    """
    四宫格：best / median / mean / worst 关键点向量误差样本。
    每格：crop 上 GT 点 (绿圆) 与预测点 (红叉)；仅 vis=1 的关键点。

    Args:
        panels: {"best": {"image": [3,H,W], "kp_gt": [Nk,2], "kp_pred": [Nk,2], "kp_vis": [Nk], "mse": float}, ...}
    """
    d = os.path.dirname(save_path)
    if d:
        os.makedirs(d, exist_ok=True)

    order = ["best", "median", "mean", "worst"]
    titles = {
        "best": "L1 Best",
        "median": "L1 Median",
        "mean": "L1 ~Mean",
        "worst": "L1 Worst",
    }

    fig, axes = plt.subplots(4, 1, figsize=(6, 18))

    for row_idx, key in enumerate(order):
        ax = axes[row_idx]
        if key not in panels:
            ax.axis("off")
            continue

        p = panels[key]
        crop_vis = denormalize_imagenet(p["image"])
        h, w = crop_vis.shape[0], crop_vis.shape[1]
        gt_k = p["kp_gt"].detach().cpu().numpy()
        pr_k = p["kp_pred"].detach().cpu().numpy()
        vis = p["kp_vis"].detach().cpu().numpy()
        mse_val = p["mse"]

        ax.imshow(crop_vis)
        for k in range(gt_k.shape[0]):
            if vis[k] < 0.5:
                continue
            ux = (gt_k[k, 0] + 1.0) * 0.5 * (w - 1)
            vy = (gt_k[k, 1] + 1.0) * 0.5 * (h - 1)
            px = (pr_k[k, 0] + 1.0) * 0.5 * (w - 1)
            py = (pr_k[k, 1] + 1.0) * 0.5 * (h - 1)
            ax.plot(ux, vy, "o", color="lime", markersize=4, alpha=0.85)
            ax.plot(px, py, "x", color="red", markersize=5, alpha=0.9)
        ax.set_title(f"{titles[key]} | vis KP (green=GT red=Pred) err={mse_val:.5f}", fontsize=9)
        ax.axis("off")

    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def _draw_eval_pose_panel(
    ax,
    p: Dict[str, Any],
    cfg: dict,
    pose_vis_cfg: Optional[dict],
    subtitle: str,
) -> None:
    """在单个 axes 上画 crop + GT 虚线轴 / 预测实线轴。"""
    pose_vis_cfg = pose_vis_cfg or {}
    inp = cfg["image"]["input_size"]
    out_h, out_w = int(inp[0]), int(inp[1])
    axis_len = float(pose_vis_cfg.get("axis_length_m", 0.35))
    colors = pose_vis_cfg.get(
        "axis_colors",
        [(0.95, 0.2, 0.2), (0.2, 0.75, 0.25), (0.2, 0.45, 0.95)],
    )

    img = denormalize_imagenet(p["image"])
    ax.imshow(img, origin="upper")

    R_gt = np.asarray(
        p["R_gt"].numpy() if torch.is_tensor(p["R_gt"]) else p["R_gt"],
        dtype=np.float64,
    )
    t_gt = np.asarray(
        p["t_gt"].numpy() if torch.is_tensor(p["t_gt"]) else p["t_gt"],
        dtype=np.float64,
    ).reshape(3)
    R_pred = np.asarray(
        p["R_pred"].numpy() if torch.is_tensor(p["R_pred"]) else p["R_pred"],
        dtype=np.float64,
    )
    t_pred = np.asarray(
        p["t_pred"].numpy() if torch.is_tensor(p["t_pred"]) else p["t_pred"],
        dtype=np.float64,
    ).reshape(3)

    K = np.asarray(
        p["K"].numpy() if torch.is_tensor(p["K"]) else p["K"],
        dtype=np.float64,
    )
    bbox = np.asarray(
        p["bbox"].numpy() if torch.is_tensor(p["bbox"]) else p["bbox"],
        dtype=np.float64,
    )

    z_ref = max(float(np.linalg.norm(t_gt)), float(np.linalg.norm(t_pred)), 1e-3)
    alen = max(axis_len, 0.05 * z_ref)

    segs_gt = _axis_segments_from_pose(R_gt, t_gt, K, bbox, out_h, out_w, alen)
    segs_pr = _axis_segments_from_pose(R_pred, t_pred, K, bbox, out_h, out_w, alen)

    for si, seg in enumerate(segs_gt):
        (u0, v0), (u1, v1) = seg
        c = colors[si % len(colors)]
        ax.plot(
            [u0, u1], [v0, v1],
            linestyle="--", linewidth=1.8, color=c, alpha=0.95,
        )
    for si, seg in enumerate(segs_pr):
        (u0, v0), (u1, v1) = seg
        c = colors[si % len(colors)]
        ax.plot(
            [u0, u1], [v0, v1],
            linestyle="-", linewidth=1.4, color=c, alpha=0.88,
        )

    ax.set_xlim(0, out_w - 1)
    ax.set_ylim(out_h - 1, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    fn = p.get("filename", "")
    if len(fn) > 28:
        fn = "…" + fn[-26:]
    ax.set_title(
        f"{subtitle}\n{fn}\nrot={p['rot_deg']:.2f}° trans={p['trans_m']:.3f}m c={p['combined']:.2f}",
        fontsize=7,
    )


def save_eval_best_worst_grid(
    panels_best: List[Dict[str, Any]],
    panels_worst: List[Dict[str, Any]],
    cfg: dict,
    save_path: str,
    split_name: str,
    trans_w: float,
    pose_vis_cfg: Optional[dict] = None,
) -> None:
    """
    动态网格：上半为综合误差最小的 K 个，下半为最大的 K 个（每行最多 5 列）。
    虚线=GT，实线=预测；颜色 X 红 Y 绿 Z 蓝。
    """
    d = os.path.dirname(save_path)
    if d:
        os.makedirs(d, exist_ok=True)

    kb = len(panels_best)
    kw = len(panels_worst)
    if kb == 0 or kw == 0:
        return
    k = min(kb, kw)
    cols = 5
    rows_per_block = (k + cols - 1) // cols
    nrows = 2 * rows_per_block
    fig_h = max(10.0, 3.6 * nrows)
    fig, axes = plt.subplots(nrows, cols, figsize=(22, fig_h))
    axes_flat = np.atleast_2d(axes)
    drawn = np.zeros((nrows, cols), dtype=bool)

    for i in range(k):
        r, c = i // cols, i % cols
        _draw_eval_pose_panel(
            axes_flat[r, c], panels_best[i], cfg, pose_vis_cfg,
            subtitle=f"Best #{i + 1}",
        )
        drawn[r, c] = True
    for i in range(k):
        r, c = rows_per_block + i // cols, i % cols
        _draw_eval_pose_panel(
            axes_flat[r, c], panels_worst[i], cfg, pose_vis_cfg,
            subtitle=f"Worst #{i + 1}",
        )
        drawn[r, c] = True

    for r in range(nrows):
        for c in range(cols):
            if not drawn[r, c]:
                axes_flat[r, c].axis("off")

    fig.suptitle(
        f"[{split_name}] 评估可视化 | combined = rot(°) + {trans_w:.1f}×trans(m)\n"
        f"上 {rows_per_block} 行: 误差最小 {k} | 下 {rows_per_block} 行: 误差最大 {k} | "
        f"虚线=GT 实线=Pred",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=115, bbox_inches="tight")
    plt.close(fig)
