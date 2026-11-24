"""
验证集位姿可视化 —— 按综合误差选取样本并绘制 GT/预测坐标轴

仅在主进程、完整验证集上运行（不使用 DDP 分片），与 evaluate 的指标统计独立。

流程:
  1) 全量 val 一次前向，记录每个样本的综合误差及 R_pred、t_pred
  2) 再遍历一遍 dataloader，仅取出四个下标对应的图像与 GT（无 forward）
"""

import logging
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.geometry import rotation_error_deg, translation_error
from utils.visualization import save_val_pose_quad_figure


@torch.no_grad()
def run_validation_pose_visualization(
    model: torch.nn.Module,
    val_dataset,
    device: torch.device,
    cfg: dict,
    epoch: int,
    vis_dir: str,
    logger: Optional[logging.Logger] = None,
    split_name: str = "val",
) -> None:
    """
    在指定数据集上前向一次，按综合误差选取 best / median / mean-approx / worst 四个样本，
    将物体坐标系轴投影到 crop 上：GT 虚线、预测实线。
    """
    pv = cfg.get("output", {}).get("pose_vis", {})
    if not pv.get("enable", True):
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

    trans_w = float(pv.get("trans_weight", 10.0))

    combined_list: List[float] = []
    rot_list: List[float] = []
    trans_list: List[float] = []
    all_R_pred: List[torch.Tensor] = []
    all_t_pred: List[torch.Tensor] = []

    # ---- Pass 1: 全量误差 + 缓存预测 ----
    valid_flags: List[bool] = []
    for batch in loader:
        image = batch["image"].to(device)
        bbox = batch["bbox"].to(device)
        K = batch["K"].to(device)
        R_gt = batch["R_gt"].to(device)
        t_gt = batch["t_gt"].to(device)

        # 提取 image_valid 标记
        meta = batch.get("meta", {})
        img_valid = meta.get("image_valid") if isinstance(meta, dict) else None

        outputs = model(image, bbox, K)
        R_pred = outputs["R_pred"]
        t_pred = outputs["t_pred"]

        rot_e = rotation_error_deg(R_pred, R_gt)
        trans_e = translation_error(t_pred, t_gt)
        comb = rot_e + trans_w * trans_e

        B = image.shape[0]
        for i in range(B):
            v = bool(img_valid[i]) if img_valid is not None else True
            valid_flags.append(v)
            combined_list.append(float(comb[i].item()) if v else float("nan"))
            rot_list.append(float(rot_e[i].item()) if v else float("nan"))
            trans_list.append(float(trans_e[i].item()) if v else float("nan"))
            all_R_pred.append(R_pred[i].detach().cpu())
            all_t_pred.append(t_pred[i].detach().cpu())

    n = len(combined_list)
    if n == 0:
        return

    err = np.array(combined_list, dtype=np.float64)
    rot_a = np.array(rot_list)
    trans_a = np.array(trans_list)

    # 过滤缺失图像
    valid_mask = ~np.isnan(err)
    valid_indices = np.where(valid_mask)[0]
    if len(valid_indices) == 0:
        return
    err_valid = err[valid_indices]
    order_v = np.argsort(err_valid)

    nv = len(valid_indices)
    idx_best = int(valid_indices[order_v[0]])
    idx_worst = int(valid_indices[order_v[-1]])
    idx_median = int(valid_indices[order_v[nv // 2]])
    mean_err = float(err_valid.mean())
    idx_mean = int(valid_indices[np.argmin(np.abs(err_valid - mean_err))])

    targets = {
        "best": idx_best,
        "median": idx_median,
        "mean": idx_mean,
        "worst": idx_worst,
    }

    need = set(targets.values())
    found = {}
    idx = 0
    for batch in loader:
        B = batch["image"].shape[0]
        for i in range(B):
            if idx in need:
                found[idx] = {
                    "image": batch["image"][i].clone(),
                    "bbox": batch["bbox"][i].clone(),
                    "K": batch["K"][i].clone(),
                    "R_gt": batch["R_gt"][i].clone(),
                    "t_gt": batch["t_gt"][i].clone(),
                }
            idx += 1
        if len(found) >= len(need):
            break

    panels = {}
    for name, tidx in targets.items():
        if tidx not in found:
            continue
        s = found[tidx]
        panels[name] = {
            "image": s["image"],
            "bbox": s["bbox"],
            "K": s["K"],
            "R_gt": s["R_gt"],
            "t_gt": s["t_gt"],
            "R_pred": all_R_pred[tidx],
            "t_pred": all_t_pred[tidx],
            "rot_deg": float(rot_a[tidx]),
            "trans_m": float(trans_a[tidx]),
            "combined": float(err[tidx]),
        }

    out_path = f"{vis_dir.rstrip('/')}/{split_name}_epoch_{epoch + 1:04d}_pose_axes.png"
    title_prefix = f"[{split_name}] Epoch {epoch + 1} | combined = rot° + {trans_w:.1f}×trans(m)"
    save_val_pose_quad_figure(
        panels,
        cfg,
        out_path,
        title_prefix=title_prefix,
        pose_vis_cfg=pv,
    )

    if logger:
        logger.info(
            f"[{split_name}] 位姿可视化已保存: {out_path} "
            f"(best/median/mean/worst idx={idx_best},{idx_median},{idx_mean},{idx_worst})"
        )
