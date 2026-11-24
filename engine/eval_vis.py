"""
评估阶段可视化：按综合误差选出最优 / 最差各 K 个样本，保存坐标轴对比网格图。
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from utils.geometry import rotation_error_deg, translation_error
from utils.visualization import save_eval_best_worst_grid


def _filename_from_batch(batch: dict, i: int) -> str:
    meta = batch["meta"]
    if isinstance(meta, list):
        return str(meta[i]["filename"])
    if isinstance(meta, dict):
        fn = meta["filename"]
        if isinstance(fn, (list, tuple)):
            return str(fn[i])
        return str(fn)
    return ""


@torch.no_grad()
def collect_extreme_panels(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    cfg: dict,
    idx_best: List[int],
    idx_worst: List[int],
    rot_list: List[float],
    trans_list: List[float],
    trans_w: float,
) -> Tuple[List[dict], List[dict]]:
    """
    第二遍遍历：取出指定全局下标的样本并前向，构造 save_eval_best_worst_grid 所需 panel 字典。
    """
    need = set(idx_best + idx_worst)
    found: Dict[int, dict] = {}
    idx = 0

    for batch in dataloader:
        B = batch["image"].shape[0]
        for i in range(B):
            if idx in need:
                image = batch["image"][i : i + 1].to(device)
                bbox = batch["bbox"][i : i + 1].to(device)
                K = batch["K"][i : i + 1].to(device)
                R_gt = batch["R_gt"][i : i + 1].to(device)
                t_gt = batch["t_gt"][i : i + 1].to(device)

                out = model(image, bbox, K)
                R_pred = out["R_pred"][0].cpu()
                t_pred = out["t_pred"][0].cpu()

                rdeg = rot_list[idx]
                tm = trans_list[idx]
                comb = rdeg + trans_w * tm

                found[idx] = {
                    "image": batch["image"][i].clone(),
                    "bbox": batch["bbox"][i].clone(),
                    "K": batch["K"][i].clone(),
                    "R_gt": batch["R_gt"][i].clone(),
                    "t_gt": batch["t_gt"][i].clone(),
                    "R_pred": R_pred,
                    "t_pred": t_pred,
                    "rot_deg": float(rdeg),
                    "trans_m": float(tm),
                    "combined": float(comb),
                    "filename": _filename_from_batch(batch, i),
                }
            idx += 1
        if len(found) >= len(need):
            break

    panels_best = [found[j] for j in idx_best if j in found]
    panels_worst = [found[j] for j in idx_worst if j in found]
    return panels_best, panels_worst


def run_eval_extremes_visualization(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    cfg: dict,
    split_name: str,
    rot_list: List[float],
    trans_list: List[float],
    out_dir: str,
    logger: Optional[logging.Logger],
    k: int = 10,
) -> None:
    """
    根据第一遍评估得到的逐样本 rot/trans，选综合误差最小/最大各 k 个，保存 PNG。
    """
    eval_cfg = cfg.get("eval", {})
    if not eval_cfg.get("vis_extremes", True):
        return

    k = int(eval_cfg.get("vis_topk", k))
    trans_w = float(eval_cfg.get("vis_trans_weight", 10.0))

    n = len(rot_list)
    if n == 0 or k <= 0:
        return

    rot_a = np.array(rot_list, dtype=np.float64)
    trans_a = np.array(trans_list, dtype=np.float64)
    combined = rot_a + trans_w * trans_a

    # 过滤掉缺失图像 (NaN) 的样本
    valid_mask = ~np.isnan(combined)
    valid_indices = np.where(valid_mask)[0]
    if len(valid_indices) == 0:
        return
    combined_valid = combined[valid_indices]
    order = valid_indices[np.argsort(combined_valid)]

    kk = min(k, len(order))
    idx_best = order[:kk].astype(int).tolist()
    idx_worst = order[-kk:][::-1].astype(int).tolist()

    pose_vis_cfg = cfg.get("output", {}).get("pose_vis", {})

    panels_best, panels_worst = collect_extreme_panels(
        model,
        dataloader,
        device,
        cfg,
        idx_best,
        idx_worst,
        rot_list,
        trans_list,
        trans_w,
    )

    if len(panels_best) < kk or len(panels_worst) < kk:
        if logger:
            logger.warning(
                f"[{split_name}] 可视化样本未凑齐 (best={len(panels_best)}, worst={len(panels_worst)}/{kk})"
            )

    if not panels_best and not panels_worst:
        return

    vis_root = eval_cfg.get("vis_dir")
    if vis_root:
        vis_root = os.path.abspath(vis_root)
    else:
        vis_root = os.path.join(os.path.abspath(out_dir), "eval_vis")

    os.makedirs(vis_root, exist_ok=True)
    save_path = os.path.join(vis_root, f"{split_name}_best{k}_worst{k}.png")

    save_eval_best_worst_grid(
        panels_best,
        panels_worst,
        cfg,
        save_path,
        split_name,
        trans_w,
        pose_vis_cfg=pose_vis_cfg,
    )

    if logger:
        logger.info(
            f"[{split_name}] 最优/最差 Top-{kk} 可视化已保存: {save_path}"
        )
