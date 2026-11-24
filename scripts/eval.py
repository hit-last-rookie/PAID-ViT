"""Evaluate PAID-ViT on the configured splits using a trained checkpoint."""

import argparse
import os
import sys
from typing import Optional

import yaml
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datasets.speedplusv2_dataset import SPEEDplusV2Dataset
from models.model_fastposevit_mask import FastPoseViTMask
from engine.evaluator import evaluate_all_splits
from engine.ema import ModelEMA
from utils.seed import set_seed
from utils.logger import setup_logger


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _abspath_cwd(p: str) -> str:
    p = os.path.expanduser(p)
    if os.path.isabs(p):
        return os.path.normpath(p)
    return os.path.normpath(os.path.join(os.getcwd(), p))


def resolve_checkpoint(cfg: dict, checkpoint_arg: Optional[str]) -> str:
    """命令行 > 配置 eval.checkpoint > output.checkpoint_dir/best.pth"""
    if checkpoint_arg:
        return _abspath_cwd(checkpoint_arg)
    eval_cfg = cfg.get("eval", {})
    if eval_cfg.get("checkpoint"):
        return _abspath_cwd(str(eval_cfg["checkpoint"]))
    d = cfg["output"]["checkpoint_dir"]
    return _abspath_cwd(os.path.join(d, "best.pth"))


def main():
    parser = argparse.ArgumentParser(description="FastPoseViT-Mask 评估脚本")
    parser.add_argument(
        "--config", type=str,
        default="configs/eval.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="模型 checkpoint 路径；省略则使用配置中 eval.checkpoint 或 <checkpoint_dir>/best.pth",
    )
    parser.add_argument(
        "--weight-source",
        choices=("main", "ema"),
        default=None,
        help="选择 main 或 ema，默认读取配置中的 eval.weight_source",
    )
    parser.add_argument(
        "--metrics-json",
        type=str,
        default="eval_results.json",
        help="写入 result_dir 下的 JSON / CSV 主文件名（如 eval_results_raw.json）",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.weight_source is None:
        args.weight_source = cfg.get("eval", {}).get("weight_source", "main")
    if args.weight_source not in ("main", "ema"):
        parser.error("eval.weight_source must be main or ema")
    ckpt_path = resolve_checkpoint(cfg, args.checkpoint)
    if not os.path.isfile(ckpt_path):
        default_hint = _abspath_cwd(
            os.path.join(cfg["output"]["checkpoint_dir"], "best.pth")
        )
        print(
            f"错误: 找不到 checkpoint 文件:\n  {ckpt_path}\n\n"
            f"请显式指定权重，例如:\n"
            f"  python scripts/eval.py --config {args.config} "
            f"--checkpoint {default_hint}\n"
            f"或在 configs 里设置 eval.checkpoint，并完成训练生成 best.pth。",
            file=sys.stderr,
        )
        sys.exit(1)

    set_seed(cfg.get("seed", 42))

    device = torch.device(
        cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    )

    os.makedirs(cfg["output"]["log_dir"], exist_ok=True)
    logger = setup_logger("eval", cfg["output"]["log_dir"])
    logger.info(f"评估配置: {args.config}")
    logger.info(f"Checkpoint: {ckpt_path} | weight-source={args.weight_source}")

    # ---- 构建模型并加载权重 ----
    model = FastPoseViTMask(cfg).to(device)
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)

    if args.weight_source == "main":
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info("已加载 checkpoint['model_state_dict']")
        eval_module = model
    else:
        ema_blob = ckpt.get("ema_state_dict")
        if ema_blob is None:
            logger.error(
                "checkpoint 中无 ema_state_dict；请在训练输出的 epoch_*.pth 上使用 --weight-source ema。"
            )
            sys.exit(1)
        decay = float((ema_blob.get("decay") or 0.999))
        ema_wrap = ModelEMA(model, decay=decay, start_step=0)
        ema_wrap.load_state_dict(ema_blob)
        eval_module = ema_wrap.module
        logger.info("已加载 EMA 副本 (ema_state_dict['module'])")

    # ---- 构建各划分的 DataLoader ----
    eval_splits = cfg["eval"]["splits"]
    dataloaders = {}

    for split in eval_splits:
        dataset = SPEEDplusV2Dataset(cfg, split=split, transform=None)
        loader = DataLoader(
            dataset,
            batch_size=cfg["eval"]["batch_size"],
            shuffle=False,
            num_workers=cfg["eval"]["num_workers"],
            pin_memory=True,
        )
        dataloaders[split] = loader
        logger.info(f"[{split}] 数据集: {len(dataset)} 样本")

    # ---- 执行评估 ----
    result_dir = cfg["output"]["result_dir"]
    all_results = evaluate_all_splits(
        eval_module,
        dataloaders,
        device,
        result_dir,
        logger,
        cfg=cfg,
        metrics_basename=args.metrics_json,
    )

    # ---- 打印结果汇总表 ----
    logger.info("=" * 60)
    logger.info("评估结果汇总:")
    logger.info("=" * 60)
    for split_name, results in all_results.items():
        logger.info(f"\n--- {split_name} ---")
        logger.info(f"  旋转误差 (mean): {results['rot_mean_deg']:.2f}°")
        logger.info(f"  旋转误差 (median): {results['rot_median_deg']:.2f}°")
        logger.info(f"  平移误差 (mean): {results['trans_mean_m']:.4f}m")
        logger.info(f"  平移误差 (median): {results['trans_median_m']:.4f}m")

    logger.info(f"\n详细结果已保存至: {result_dir}")


if __name__ == "__main__":
    main()
