"""Train PAID-ViT on SPEED+ V2."""

from __future__ import annotations

import argparse
import os
import sys
import subprocess

import yaml
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torchvision.transforms as T

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datasets.speedplusv2_dataset import SPEEDplusV2Dataset
from models.model_fastposevit_mask import FastPoseViTMask
from engine.trainer import Trainer
from utils.seed import set_seed
from utils.logger import setup_logger


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def effective_resume_path(
    args: argparse.Namespace, cfg: dict, config_path: str = ""
) -> str:
    """命令行 --resume 优先，否则使用 cfg['train']['resume']；返回绝对路径或空字符串。"""
    p = (getattr(args, "resume", None) or "").strip()
    if not p:
        r = (cfg.get("train") or {}).get("resume")
        p = str(r).strip() if r else ""
    if not p:
        return ""
    p = os.path.expanduser(p)
    if os.path.isabs(p):
        return p
    abs_cwd = os.path.abspath(p)
    if os.path.isfile(abs_cwd):
        return abs_cwd
    if config_path:
        # 配置文件通常在 configs/ 下，checkpoint 路径相对项目根（与 configs 同级）
        cfg_dir = os.path.dirname(os.path.abspath(config_path))
        rel_proj = os.path.normpath(os.path.join(cfg_dir, "..", p))
        if os.path.isfile(rel_proj):
            return rel_proj
    return abs_cwd


def apply_backbone_freeze(model: torch.nn.Module, cfg: dict) -> None:
    """
    按 ``train.freeze`` 将 ViT backbone 部分参数 ``requires_grad=False``。
    需在构建优化器之前调用；优化器应只传入 ``requires_grad=True`` 的参数。
    """
    fz = cfg.get("train", {}).get("freeze", {})
    if not fz.get("enable", False):
        return

    vit = model.backbone.vit
    n_blocks = len(vit.blocks)
    n_freeze = min(max(int(fz.get("vit_blocks", 0)), 0), n_blocks)

    if fz.get("patch_embed", True):
        for p in vit.patch_embed.parameters():
            p.requires_grad = False

    for i in range(n_freeze):
        for p in vit.blocks[i].parameters():
            p.requires_grad = False

    if fz.get("vit_norm", False) and getattr(vit, "norm", None) is not None:
        for p in vit.norm.parameters():
            p.requires_grad = False


def build_augmentation(cfg: dict):
    """根据配置构建训练数据增强"""
    aug_cfg = cfg.get("augmentation", {})
    if not aug_cfg.get("enable", False):
        return None

    transforms_list = []
    cj = aug_cfg.get("color_jitter", {})
    if cj:
        transforms_list.append(
            T.ColorJitter(
                brightness=cj.get("brightness", 0),
                contrast=cj.get("contrast", 0),
                saturation=cj.get("saturation", 0),
                hue=cj.get("hue", 0),
            )
        )
    re = aug_cfg.get("random_erasing", {})
    if re and re.get("enable", False):
        transforms_list.append(T.RandomErasing(p=re.get("p", 0.3)))

    return T.Compose(transforms_list) if transforms_list else None


def launch_distributed(args, gpu_ids: list, cfg: dict):
    """
    用 torchrun 以子进程方式启动多卡 DDP 训练

    通过设置 CUDA_VISIBLE_DEVICES 限定可见 GPU，
    torchrun 在其基础上分配 LOCAL_RANK 0, 1, 2, ...

    Args:
        args: 命令行参数
        gpu_ids: 指定的 GPU ID 列表，如 [0, 2, 5]
    """
    nproc = len(gpu_ids)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_ids)

    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={nproc}",
        "--master_port", str(args.master_port),
        os.path.abspath(__file__),
        "--config", args.config,
        "--dist",
        "--_launched",  # 内部标记：已经由 launcher 启动，无需再 spawn
    ]
    resume = effective_resume_path(args, cfg, args.config)
    if resume:
        cmd.extend(["--resume", resume])
    if getattr(args, "no_val_pose_vis", False):
        cmd.append("--no-val-pose-vis")
    if getattr(args, "no_mask_epoch_vis", False):
        cmd.append("--no-mask-epoch-vis")

    sys.exit(subprocess.call(cmd, env=env))


def setup_distributed():
    """
    初始化分布式训练环境 (由 torchrun 自动注入环境变量)

    Returns:
        (local_rank, world_size, is_main)
    """
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    return local_rank, world_size, (local_rank == 0)


def cleanup_distributed():
    """清理分布式环境"""
    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="FastPoseViT-Mask 训练脚本")
    parser.add_argument(
        "--config", type=str,
        default="configs/train.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--gpu", type=str, default=None,
        help="指定使用的 GPU 卡号，逗号分隔。"
             "单卡: --gpu 2 | 多卡: --gpu 0,1,2,3",
    )
    parser.add_argument(
        "--dist", action="store_true",
        help="启用分布式多卡训练",
    )
    parser.add_argument(
        "--no-dist",
        action="store_true",
        help="强制单进程训练，忽略配置文件 dist.enable（单机调试 / 避免自动 torchrun）",
    )
    parser.add_argument(
        "--master_port", type=int, default=29500,
        help="DDP master port (多实验并行时需不同端口)",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="恢复训练的 checkpoint 路径",
    )
    parser.add_argument(
        "--no-val-pose-vis",
        action="store_true",
        help="禁用每次验证后的位姿坐标轴四宫格可视化（全量验证集，略耗时）",
    )
    parser.add_argument(
        "--no-mask-epoch-vis",
        action="store_true",
        help="禁用每个 epoch 结束的 mask IoU 中位数/最差可视化（全量验证集 forward 一次）",
    )
    parser.add_argument(
        "--_launched", action="store_true",
        help=argparse.SUPPRESS,  # 内部标记，用户不可见
    )
    args = parser.parse_args()

    # ---- 加载配置 ----
    cfg = load_config(args.config)
    if args.no_val_pose_vis:
        cfg.setdefault("output", {}).setdefault("pose_vis", {})["enable"] = False
    if args.no_mask_epoch_vis:
        cfg.setdefault("output", {}).setdefault("mask_epoch_vis", {})["enable"] = False

    # ---- 解析 GPU 参数 ----
    use_dist = False if args.no_dist else (args.dist or cfg.get("dist", {}).get("enable", False))

    if args.gpu is not None and not args._launched:
        gpu_ids = [int(g.strip()) for g in args.gpu.split(",")]

        if len(gpu_ids) > 1 and use_dist:
            # 多卡 + --dist: 自动用 torchrun 启动子进程
            launch_distributed(args, gpu_ids, cfg)
            return  # launch_distributed 内部已 sys.exit
        elif len(gpu_ids) > 1 and not use_dist:
            # 多卡但没加 --dist: 自动启用
            use_dist = True
            launch_distributed(args, gpu_ids, cfg)
            return
        else:
            # 单卡: 直接设置 CUDA_VISIBLE_DEVICES
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])

    # ---- 分布式初始化 ----
    if use_dist and ("LOCAL_RANK" in os.environ):
        local_rank, world_size, is_main = setup_distributed()
        device = torch.device(f"cuda:{local_rank}")
    elif use_dist and ("LOCAL_RANK" not in os.environ):
        # --dist 但未由 torchrun 启动，且没指定 --gpu，用所有可见卡
        gpu_count = torch.cuda.device_count()
        if gpu_count > 1:
            gpu_ids = list(range(gpu_count))
            launch_distributed(args, gpu_ids, cfg)
            return
        else:
            use_dist = False
            local_rank, world_size, is_main = 0, 1, True
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        local_rank, world_size, is_main = 0, 1, True
        device = torch.device(
            cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
        )

    # ---- 设置随机种子 (加 rank 偏移保证各卡数据不同) ----
    set_seed(cfg.get("seed", 42) + local_rank)

    # ---- 日志 (仅主进程输出) ----
    if is_main:
        os.makedirs(cfg["output"]["log_dir"], exist_ok=True)
        logger = setup_logger("train", cfg["output"]["log_dir"])
        logger.info(f"配置文件: {args.config}")
        visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
        logger.info(
            f"设备: {device} | 分布式: {use_dist} | 卡数: {world_size} | "
            f"可见 GPU: {visible_gpus}"
        )
    else:
        logger = setup_logger("train_worker", cfg["output"]["log_dir"])
        import logging
        logger.setLevel(logging.WARNING)

    # ---- 构建数据增强 ----
    train_transform = build_augmentation(cfg)

    # ---- 构建数据集 ----
    train_dataset = SPEEDplusV2Dataset(cfg, split="train", transform=train_transform)
    val_dataset = SPEEDplusV2Dataset(cfg, split="val", transform=None)

    # 测试集 (lightbox / sunlamp) —— 仅主进程加载，用于每轮可视化
    test_datasets = {}
    if is_main:
        for split_name in ("lightbox", "sunlamp"):
            try:
                test_datasets[split_name] = SPEEDplusV2Dataset(
                    cfg, split=split_name, transform=None
                )
                logger.info(f"测试集 [{split_name}]: {len(test_datasets[split_name])} 样本")
            except Exception as e:
                logger.warning(f"无法加载 {split_name} 数据集: {e}")

    # ---- 构建 DataLoader ----
    # DDP 模式下使用 DistributedSampler 保证各卡数据不重叠
    if use_dist:
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=local_rank, shuffle=True
        )
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=world_size, rank=local_rank, shuffle=False
        )
    else:
        train_sampler = None
        val_sampler = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["eval"]["batch_size"],
        shuffle=False,
        sampler=val_sampler,
        num_workers=cfg["eval"]["num_workers"],
        pin_memory=True,
    )

    if is_main:
        logger.info(f"训练集: {len(train_dataset)} 样本")
        logger.info(f"验证集: {len(val_dataset)} 样本")
        if getattr(train_dataset, "kp_region_exposure", False):
            logger.info(
                "训练集关键点凸包曝光增强: prob=%s",
                train_dataset.kp_region_exposure_prob,
            )
        if use_dist:
            effective_bs = cfg["train"]["batch_size"] * world_size
            logger.info(f"有效 batch size: {effective_bs} ({cfg['train']['batch_size']} x {world_size} 卡)")

    # ---- 构建模型 ----
    model = FastPoseViTMask(cfg).to(device)
    apply_backbone_freeze(model, cfg)

    if use_dist:
        # DDP 包装，find_unused_parameters=True 兼容可能的分支未使用情况
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    if is_main:
        # 统计参数量 (DDP 下取 .module)
        raw_model = model.module if use_dist else model
        n_train = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in raw_model.parameters())
        logger.info(f"可训练参数量: {n_train:,} / 总参数量: {n_total:,}")
        fz = cfg.get("train", {}).get("freeze", {})
        if fz.get("enable", False):
            logger.info(
                "Backbone 冻结: patch_embed=%s | vit_blocks=%s | vit_norm=%s",
                fz.get("patch_embed", True),
                fz.get("vit_blocks", 0),
                fz.get("vit_norm", False),
            )

    # ---- 计算实际学习率 (按全局 batch size 缩放) ----
    opt_cfg = cfg["train"]["optimizer"]
    base_lr = opt_cfg["lr"]
    actual_lr = base_lr

    lr_scale_cfg = cfg["train"].get("lr_scale", {})
    if lr_scale_cfg.get("enable", False):
        base_bs = lr_scale_cfg.get("base_batch_size", cfg["train"]["batch_size"])
        effective_bs = cfg["train"]["batch_size"] * world_size
        scale_mode = lr_scale_cfg.get("mode", "linear")

        if scale_mode == "linear":
            # 线性缩放: lr_new = lr_base × (effective_bs / base_bs)
            actual_lr = base_lr * (effective_bs / base_bs)
        elif scale_mode == "sqrt":
            # 平方根缩放: lr_new = lr_base × √(effective_bs / base_bs)
            # AdamW 等自适应优化器推荐此方式
            import math
            actual_lr = base_lr * math.sqrt(effective_bs / base_bs)
        # mode == "none" 时保持 base_lr 不变

        if is_main:
            logger.info(
                f"LR 缩放 [{scale_mode}]: base_lr={base_lr:.2e} × "
                f"({effective_bs}/{base_bs}) → actual_lr={actual_lr:.2e}"
            )

    # ---- 构建优化器（仅含 requires_grad=True，与 freeze 一致）----
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("冻结后无任何可训练参数，请检查 train.freeze 配置")
    optimizer = torch.optim.AdamW(
        trainable,
        lr=actual_lr,
        weight_decay=opt_cfg["weight_decay"],
    )

    # ---- 构建学习率调度器 (支持 warmup) ----
    sch_cfg = cfg["train"]["scheduler"]
    warmup_cfg = cfg["train"].get("warmup", {})
    total_epochs = cfg["train"]["epochs"]

    if warmup_cfg.get("enable", False):
        warmup_epochs = warmup_cfg.get("epochs", 5)
        start_factor = warmup_cfg.get("start_factor", 0.01)

        # cosine 阶段的 T_max = 总 epoch 减去 warmup
        cosine_t_max = total_epochs - warmup_epochs

        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=start_factor,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cosine_t_max,
            eta_min=sch_cfg["eta_min"],
        )
        # SequentialLR: 先 warmup 再 cosine
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs],
        )
        if is_main:
            logger.info(
                f"Warmup: {warmup_epochs} epochs, "
                f"lr {actual_lr * start_factor:.2e} → {actual_lr:.2e}, "
                f"然后 Cosine 衰减 {cosine_t_max} epochs → {sch_cfg['eta_min']:.2e}"
            )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs,
            eta_min=sch_cfg["eta_min"],
        )

    # ---- 恢复训练 ----
    resume_ckpt = effective_resume_path(args, cfg, args.config)
    resume_start_epoch = 0
    resume_best_metric = None
    resume_loss_history = None
    resume_ema_state = None
    if resume_ckpt:
        if not os.path.isfile(resume_ckpt):
            raise FileNotFoundError(f"resume checkpoint 不存在: {resume_ckpt}")
        if is_main:
            logger.info(f"从 checkpoint 恢复训练: {resume_ckpt}")
        try:
            ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(resume_ckpt, map_location=device)
        raw_model = model.module if use_dist else model
        resume_control = cfg.get("train", {})
        partial_model_load = bool(resume_control.get("partial_model_load", False))
        ckpt_state = ckpt["model_state_dict"]
        if partial_model_load:
            model_state = raw_model.state_dict()
            compatible = {
                k: v
                for k, v in ckpt_state.items()
                if k in model_state and model_state[k].shape == v.shape
            }
            skipped = [
                k
                for k, v in ckpt_state.items()
                if k not in model_state or model_state[k].shape != v.shape
            ]
            model_state.update(compatible)
            raw_model.load_state_dict(model_state)
            if is_main:
                logger.info(
                    "部分加载模型权重: loaded=%d skipped=%d",
                    len(compatible),
                    len(skipped),
                )
                for name in skipped[:20]:
                    logger.info("跳过不兼容权重: %s", name)
                if len(skipped) > 20:
                    logger.info("还有 %d 个不兼容权重未逐项列出", len(skipped) - 20)
        else:
            raw_model.load_state_dict(ckpt_state)
        resume_start_epoch = int(ckpt.get("epoch", -1)) + 1
        load_best_metric = bool(resume_control.get("resume_best_metric", True))
        load_loss_history = bool(resume_control.get("resume_loss_history", True))
        load_optimizer = bool(resume_control.get("resume_optimizer", True))
        load_scheduler = bool(resume_control.get("resume_scheduler", True))

        if load_best_metric and ckpt.get("best_metric") is not None:
            resume_best_metric = float(ckpt["best_metric"])
        if load_loss_history:
            resume_loss_history = ckpt.get("loss_history")

        if partial_model_load:
            resume_ema_state = None
            if is_main and ckpt.get("ema_state_dict") is not None:
                logger.info("部分加载模型权重时跳过 EMA 状态恢复，将重新维护 EMA")
        else:
            resume_ema_state = ckpt.get("ema_state_dict")

        if load_optimizer and ckpt.get("optimizer_state_dict"):
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except (ValueError, KeyError) as e:
                if is_main:
                    logger.warning(
                        "优化器状态未加载（常与 train.freeze 或结构变更有关），将使用全新优化器状态: %s",
                        e,
                    )
        elif is_main and ckpt.get("optimizer_state_dict"):
            logger.info("按配置跳过 optimizer 状态加载，使用当前 fine-tune 学习率")

        if load_scheduler and ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        elif is_main and ckpt.get("scheduler_state_dict"):
            logger.info("按配置跳过 scheduler 状态加载，使用当前 fine-tune 调度器")
        if is_main:
            prev_idx = int(ckpt.get("epoch", resume_start_epoch - 1))
            logger.info(
                "断点续训: checkpoint 内 epoch 索引=%d → 下一轮为第 %d/%d 个 epoch",
                prev_idx,
                resume_start_epoch + 1,
                cfg["train"]["epochs"],
            )

    # ---- 启动训练 ----
    trainer = Trainer(
        cfg=cfg,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        logger=logger,
        is_distributed=use_dist,
        is_main=is_main,
        val_dataset=val_dataset if is_main else None,
        test_datasets=test_datasets if is_main else None,
        start_epoch=resume_start_epoch,
        resume_best_metric=resume_best_metric,
        resume_loss_history=resume_loss_history,
        resume_ema_state=resume_ema_state,
    )
    trainer.train()

    if is_main:
        logger.info("训练流程结束")

    # ---- 清理 ----
    if use_dist:
        cleanup_distributed()


if __name__ == "__main__":
    main()
