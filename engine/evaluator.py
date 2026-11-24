"""
评估器 —— 在指定数据集上评估模型位姿预测精度

支持分别在 synthetic val / lightbox / sunlamp 上评估
评估结果输出到终端、日志文件和 CSV/JSON 汇总表
"""

import json
import csv
import os
import logging

import torch
from torch.utils.data import DataLoader

from engine.metrics import PoseMetrics
from engine.tta import tta_intermediate_average
from models.pose_recovery import PoseRecovery
from utils.geometry import rotation_error_deg, translation_error


def _get_valid_mask(batch: dict) -> torch.Tensor:
    """
    从 batch["meta"]["image_valid"] 提取逐样本有效标记。

    DataLoader collate 后 meta["image_valid"] 为 list[bool]。
    若该字段不存在，默认全部有效。
    """
    meta = batch.get("meta", {})
    if isinstance(meta, dict):
        flags = meta.get("image_valid")
    else:
        flags = None

    if flags is None:
        return torch.ones(batch["image"].shape[0], dtype=torch.bool)

    if isinstance(flags, (list, tuple)):
        return torch.tensor(flags, dtype=torch.bool)
    if isinstance(flags, torch.Tensor):
        return flags.bool()
    return torch.ones(batch["image"].shape[0], dtype=torch.bool)


def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    split_name: str = "val",
    logger: logging.Logger = None,
    *,
    return_per_sample_errors: bool = False,
    cfg: dict = None,
):
    """
    在单个数据集划分上执行评估

    图像文件缺失 (image_valid=False) 的样本会被跳过，不计入指标。

    Args:
        return_per_sample_errors: True 时额外返回逐样本 rot(°)、trans(m) 列表（用于可视化）
        cfg: 完整配置；若提供且 ``cfg.eval.tta.enable=True``，则启用中间量 TTA
            （仅评估期，不影响训练）
    Returns:
        评估结果字典；若 return_per_sample_errors 则为 (results, rot_list, trans_list)
    """
    model.eval()
    metrics = PoseMetrics()
    rot_list: list = []
    trans_list: list = []
    total_samples = len(dataloader.dataset)
    skipped = 0

    # ---- 中间量 TTA：按 cfg.eval.tta.enable 决定 ----
    use_tta = bool(((cfg or {}).get("eval") or {}).get("tta", {}).get("enable", False))
    pose_recovery: torch.nn.Module = None
    if use_tta:
        if cfg is None:
            raise ValueError("启用 TTA 需要传入 cfg")
        pose_recovery = PoseRecovery(cfg).to(device)
        gammas = list((cfg.get("eval", {}).get("tta") or {}).get("gammas", [1.0]))
        if logger:
            logger.info(f"[{split_name}] TTA 启用：gammas={gammas}")

    if logger:
        logger.info(f"开始评估 [{split_name}]，共 {total_samples} 个样本")

    with torch.no_grad():
        for batch in dataloader:
            valid = _get_valid_mask(batch)
            n_invalid = int((~valid).sum().item())
            skipped += n_invalid

            if not valid.any():
                if return_per_sample_errors:
                    rot_list.extend([float("nan")] * valid.shape[0])
                    trans_list.extend([float("nan")] * valid.shape[0])
                continue

            image = batch["image"].to(device)
            bbox = batch["bbox"].to(device)
            K = batch["K"].to(device)
            R_gt = batch["R_gt"].to(device)
            t_gt = batch["t_gt"].to(device)

            if use_tta:
                outputs = tta_intermediate_average(
                    model, image, bbox, K, cfg, pose_recovery=pose_recovery
                )
            else:
                outputs = model(image, bbox, K)

            if return_per_sample_errors:
                rot_e = rotation_error_deg(outputs["R_pred"], R_gt)
                trans_e = translation_error(outputs["t_pred"], t_gt)
                for j in range(valid.shape[0]):
                    if valid[j]:
                        rot_list.append(float(rot_e[j].item()))
                        trans_list.append(float(trans_e[j].item()))
                    else:
                        rot_list.append(float("nan"))
                        trans_list.append(float("nan"))

            # 仅用有效样本累积指标
            v = valid.to(device)
            if v.all():
                metrics.update(outputs["R_pred"], R_gt, outputs["t_pred"], t_gt)
            else:
                metrics.update(
                    outputs["R_pred"][v], R_gt[v],
                    outputs["t_pred"][v], t_gt[v],
                )

    results = metrics.compute()
    results["split"] = split_name
    results["skipped_missing"] = skipped

    if logger:
        if skipped > 0:
            logger.info(
                f"[{split_name}] 跳过 {skipped}/{total_samples} 张缺失图像，"
                f"实际评估 {total_samples - skipped} 张"
            )
        logger.info(f"[{split_name}] 评估结果:")
        logger.info("\n" + metrics.summary_string())

    if return_per_sample_errors:
        return results, rot_list, trans_list
    return results


def evaluate_all_splits(
    model: torch.nn.Module,
    dataloaders: dict,
    device: torch.device,
    output_dir: str,
    logger: logging.Logger = None,
    cfg: dict = None,
    metrics_basename: str = "eval_results.json",
) -> dict:
    """
    在所有指定划分上评估，并保存结果到文件

    Args:
        cfg: 完整配置；若 eval.vis_extremes 为 True，则各 split 保存最优/最差 Top-K 可视化
    """
    os.makedirs(output_dir, exist_ok=True)
    metrics_basename = metrics_basename or "eval_results.json"
    all_results = {}
    cfg = cfg or {}
    do_vis = bool(cfg.get("eval", {}).get("vis_extremes", True))

    for split_name, dataloader in dataloaders.items():
        if do_vis:
            results, rot_list, trans_list = evaluate(
                model,
                dataloader,
                device,
                split_name,
                logger,
                return_per_sample_errors=True,
                cfg=cfg,
            )
        else:
            results = evaluate(
                model,
                dataloader,
                device,
                split_name,
                logger,
                return_per_sample_errors=False,
                cfg=cfg,
            )
            rot_list, trans_list = [], []

        all_results[split_name] = {k: v for k, v in results.items() if not k.startswith("_")}

        if do_vis and rot_list:
            from engine.eval_vis import run_eval_extremes_visualization

            run_eval_extremes_visualization(
                model,
                dataloader,
                device,
                cfg,
                split_name,
                rot_list,
                trans_list,
                output_dir,
                logger,
            )

    # 保存 JSON 汇总（主名可配置：用于区分 raw / EMA 输出）
    json_path = os.path.join(output_dir, metrics_basename)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    stem = metrics_basename.rsplit(".", 1)[0] if "." in metrics_basename else metrics_basename
    csv_path = os.path.join(output_dir, f"{stem}.csv")
    if all_results:
        first_key = list(all_results.keys())[0]
        fieldnames = list(all_results[first_key].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for split_results in all_results.values():
                writer.writerow(split_results)

    if logger:
        logger.info(f"评估结果已保存至 {json_path} 和 {csv_path}")

    return all_results
