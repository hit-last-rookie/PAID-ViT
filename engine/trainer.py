"""
训练器 —— 管理完整训练流程，支持单卡和多卡 DDP

训练器统一管理位姿损失和 mask 辅助损失
并在训练过程中持续保存中间结果，便于分析跨域效果
"""

import math
import os
import logging
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from losses.losses import (
    TotalLoss,
    illum_param_loss,
    ppc_structure_cosine_loss,
    ppc_intermediate_loss,
    ppc_kp_loss,
    se2_equivariance_loss,
)
from models.pose_recovery import gt_pose_to_intermediates
from models.idtd import orth_cosine_loss
from utils.illum_targets import illum_target_dim
from utils.se2_affine import apply_se2_affine_batch
from engine.evaluator import evaluate
from engine.ema import build_ema_from_cfg
from engine.val_pose_vis import run_validation_pose_visualization
from engine.mask_epoch_vis import run_epoch_mask_visualization
from engine.kp_epoch_vis import run_epoch_keypoint_visualization
from utils.visualization import save_mask_comparison, save_training_curves


class Trainer:
    """
    完整训练流程管理器

    负责:
        - 前向计算与反向传播
        - 损失记录
        - Checkpoint 保存与恢复
        - 验证集评估
        - 训练可视化
        - DDP 多卡同步
    """

    def __init__(
        self,
        cfg: dict,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        logger: logging.Logger,
        is_distributed: bool = False,
        is_main: bool = True,
        val_dataset=None,
        test_datasets: dict = None,
        start_epoch: int = 0,
        resume_best_metric: Optional[float] = None,
        resume_loss_history: Optional[Dict[str, List]] = None,
        resume_ema_state: Optional[dict] = None,
    ):
        self.cfg = cfg
        _sp = (cfg.get("pose_recovery", {}) or {}).get("scale_prior", {}) or {}
        self._depth_use_scale_prior = bool(_sp.get("enable", False))
        self._depth_scale = float(_sp.get("a", 1.0))
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.val_dataset = val_dataset  # 完整验证集，用于位姿坐标轴可视化（非 DDP 分片）
        self.test_datasets = test_datasets or {}  # {"lightbox": ds, "sunlamp": ds}
        self.device = device
        self.logger = logger
        self.is_distributed = is_distributed
        self.is_main = is_main  # 仅主进程执行日志/保存/可视化

        # 损失函数
        self.criterion = TotalLoss(cfg)

        # 输出路径
        self.ckpt_dir = cfg["output"]["checkpoint_dir"]
        self.vis_dir = cfg["output"]["vis_dir"]
        if self.is_main:
            os.makedirs(self.ckpt_dir, exist_ok=True)
            os.makedirs(self.vis_dir, exist_ok=True)

        # 梯度裁剪配置
        grad_clip_cfg = cfg["train"].get("grad_clip", {})
        self.grad_clip_enable = grad_clip_cfg.get("enable", False)
        self.grad_clip_max_norm = grad_clip_cfg.get("max_norm", 1.0)

        # keypoint 配置
        self.use_keypoint = cfg.get("keypoint", {}).get("enable", False)

        lw = cfg["train"]["loss_weights"]
        self.w_illum = float(lw.get("illum", 0.0))
        self.w_orth = float(lw.get("orth", 0.0))
        self.w_ppc_s = float(lw.get("ppc_structure", 0.0))
        self.w_ppc_inter = float(lw.get("ppc_intermediate", 0.0))
        self.w_ppc_kp = float(lw.get("ppc_keypoint", 0.0))
        self.w_se2 = float(lw.get("se2", 0.0))

        ppc_cfg = (cfg.get("train") or {}).get("ppc") or {}
        self.ppc_enable_cfg = bool(ppc_cfg.get("enable", False))
        self.ppc_ramp_start = int(ppc_cfg.get("ramp_start_epoch", 30))
        self.ppc_ramp_end = int(
            ppc_cfg.get(
                "ramp_end_epoch",
                max(self.ppc_ramp_start + 15, self.ppc_ramp_start + 1),
            )
        )

        se2_cfg = (cfg.get("train") or {}).get("se2") or {}
        self.se2_enable = bool(se2_cfg.get("enable", False))
        self.se2_prob = float(se2_cfg.get("prob", 0.3))
        self.se2_angle_deg = float(se2_cfg.get("angle_deg_max", 15.0))
        self.se2_scale_min = float(se2_cfg.get("scale_min", 0.9))
        self.se2_scale_max = float(se2_cfg.get("scale_max", 1.1))

        self.use_idtd = bool(
            ((cfg.get("model") or {}).get("idtd") or {}).get("enable", False)
        )

        # lightbox / sunlamp 等测试集评估间隔（每 N 个 epoch 一次）
        tse = cfg.get("output", {}).get("test_splits_eval", {})
        self.test_splits_interval = int(tse.get("interval_epochs", 10))
        self.extra_checkpoint_epochs = {
            int(value)
            for value in (cfg.get("output", {}).get("checkpoint_epochs") or [])
        }

        # 训练状态（支持断点续训）
        self.start_epoch = max(0, int(start_epoch))
        self.epoch = self.start_epoch
        self.best_metric = (
            float(resume_best_metric)
            if resume_best_metric is not None
            else float("inf")
        )
        self.loss_history = {
            "loss_total": [],
            "loss_rot": [],
            "loss_trans": [],
            "loss_mask": [],
            "loss_kp": [],
            "loss_u": [],
            "loss_r6d": [],
        }
        if resume_loss_history:
            for key in self.loss_history:
                if key in resume_loss_history and isinstance(
                    resume_loss_history[key], list
                ):
                    self.loss_history[key] = list(resume_loss_history[key])

        # ---- EMA（仅主进程维护副本）----
        # DDP 各 rank 在 optimizer.step() 后参数完全一致；只在主进程保存与评估 EMA 副本。
        ema_cfg = (cfg.get("train") or {}).get("ema") or {}
        self.ema_enable = bool(ema_cfg.get("enable", False))
        self.ema_eval = bool(ema_cfg.get("eval_ema", True))
        self.ema = None
        if self.ema_enable and self.is_main:
            raw_model_for_ema = (
                self.model.module if self.is_distributed else self.model
            )
            self.ema = build_ema_from_cfg(
                raw_model_for_ema,
                cfg,
                steps_per_epoch=max(len(self.train_loader), 1),
            )
            if self.ema is not None:
                self.logger.info(
                    "EMA 启用：decay=%s，start_step=%s",
                    self.ema.decay,
                    self.ema.start_step,
                )
                if resume_ema_state is not None:
                    self.ema.load_state_dict(resume_ema_state)
                    self.logger.info("已从 checkpoint 恢复 EMA 状态")

    def train(self):
        """执行完整训练循环"""
        num_epochs = self.cfg["train"]["epochs"]
        start = self.start_epoch
        if start >= num_epochs:
            if self.is_main:
                self.logger.warning(
                    f"断点 epoch ({start}) 已不小于总轮数 ({num_epochs})，跳过训练"
                )
            return
        if self.is_main:
            if start > 0:
                self.logger.info(
                    f"断点续训: 从第 {start + 1}/{num_epochs} 个 epoch 继续"
                )
            else:
                self.logger.info(f"开始训练，共 {num_epochs} 个 epoch")

        for epoch in range(start, num_epochs):
            self.epoch = epoch

            # DDP: 设置 sampler epoch 保证每轮数据打乱不同
            if self.is_distributed and hasattr(self.train_loader, "sampler"):
                sampler = self.train_loader.sampler
                if hasattr(sampler, "set_epoch"):
                    sampler.set_epoch(epoch)

            if self.is_main:
                self.logger.info(f"===== Epoch {epoch + 1}/{num_epochs} =====")

            # 训练一个 epoch
            train_losses = self._train_one_epoch()

            # 记录损失
            for key in self.loss_history:
                self.loss_history[key].append(train_losses[key])

            if self.is_main:
                log_msg = (
                    f"Train | total: {train_losses['loss_total']:.4f} | "
                    f"rot: {train_losses['loss_rot']:.4f} | "
                    f"trans: {train_losses['loss_trans']:.4f} | "
                    f"mask: {train_losses['loss_mask']:.4f}"
                )
                if train_losses.get("loss_kp", 0) > 0:
                    log_msg += f" | kp: {train_losses['loss_kp']:.4f}"
                if train_losses.get("loss_u", 0) > 0 or train_losses.get("loss_r6d", 0) > 0:
                    log_msg += (
                        f" | u: {train_losses['loss_u']:.4f}"
                        f" | r6d: {train_losses['loss_r6d']:.4f}"
                    )
                self.logger.info(log_msg)

            # 学习率调度
            if self.scheduler is not None:
                self.scheduler.step()
                if self.is_main:
                    current_lr = self.optimizer.param_groups[0]["lr"]
                    self.logger.info(f"当前学习率: {current_lr:.2e}")

            # 验证集评估 (仅主进程，或各进程独立评估后汇总)
            if self.is_main and self.val_loader is not None:
                raw_model = (
                    self.model.module if self.is_distributed else self.model
                )
                val_results = evaluate(
                    raw_model,
                    self.val_loader,
                    self.device,
                    "val",
                    self.logger,
                    cfg=self.cfg,
                )

                rot_raw = val_results["rot_mean_deg"]

                # ---- EMA 评估（已起步时，与 raw 各跑一次 val）----
                rot_ema = None
                if (
                    self.ema is not None
                    and self.ema_eval
                    and self.ema.started
                ):
                    val_results_ema = evaluate(
                        self.ema.module,
                        self.val_loader,
                        self.device,
                        "val(EMA)",
                        self.logger,
                        cfg=self.cfg,
                    )
                    rot_ema = val_results_ema["rot_mean_deg"]

                # ---- 选优 best.pth：raw 与 EMA 取较小者，分别保存对应权重 ----
                candidates = [("raw", rot_raw, raw_model)]
                if rot_ema is not None:
                    candidates.append(("ema", rot_ema, self.ema.module))
                # 当前 epoch 内最佳
                tag, best_rot_now, weights_module = min(
                    candidates, key=lambda x: x[1]
                )
                if best_rot_now < self.best_metric:
                    self.best_metric = best_rot_now
                    self._save_checkpoint(
                        "best.pth", weights_module=weights_module, source=tag
                    )
                    self.logger.info(
                        f"新的最优模型! 旋转误差: {best_rot_now:.2f}° "
                        f"(来源={tag})"
                    )

                # val 位姿可视化（仍用 raw 模型，避免 EMA 评估反复增加可视化耗时）
                if self.val_dataset is not None:
                    run_validation_pose_visualization(
                        raw_model,
                        self.val_dataset,
                        self.device,
                        self.cfg,
                        self.epoch,
                        self.vis_dir,
                        self.logger,
                        split_name="val",
                    )

                # lightbox / sunlamp 等测试集评估 + 位姿可视化（按 interval 降频）
                ep = epoch + 1
                if (
                    self.test_splits_interval > 0
                    and self.test_datasets
                    and (
                        ep % self.test_splits_interval == 0 or ep == num_epochs
                    )
                ):
                    self.logger.info(
                        f"lightbox / sunlamp 测试集评估与可视化 "
                        f"(epoch {ep}/{num_epochs}，interval={self.test_splits_interval})"
                    )
                    self._evaluate_test_splits(raw_model)
                    if (
                        self.ema is not None
                        and self.ema_eval
                        and self.ema.started
                    ):
                        self.logger.info("EMA 测试集评估")
                        self._evaluate_test_splits(self.ema.module, tag="EMA")

            # DDP 同步 barrier，确保所有进程完成评估再继续
            if self.is_distributed:
                dist.barrier()

            # 保存可视化和定期 checkpoint (仅主进程)
            if self.is_main:
                self._save_epoch_visualization()
                if (
                    (epoch + 1) % 10 == 0
                    or (epoch + 1) == num_epochs
                    or (epoch + 1) in self.extra_checkpoint_epochs
                ):
                    self._save_checkpoint(f"epoch_{epoch + 1}.pth")

        if self.is_main:
            save_training_curves(
                self.loss_history,
                os.path.join(self.vis_dir, "training_curves.png"),
            )
            self.logger.info("训练完成")

    def _evaluate_test_splits(
        self,
        raw_model: torch.nn.Module,
        tag: Optional[str] = None,
    ):
        """
        在 lightbox / sunlamp 等测试集上评估并可视化位姿坐标轴。

        Args:
            raw_model: 待评估模型（raw 或 EMA module）
            tag: 评估标签；非空时拼到日志和 split_name 后缀，避免 EMA 评估覆盖
                可视化路径
        """
        if not self.test_datasets:
            return

        bs = self.cfg["eval"]["batch_size"]
        nw = self.cfg["eval"]["num_workers"]
        suffix = f"({tag})" if tag else ""

        for split_name, ds in self.test_datasets.items():
            loader = DataLoader(
                ds,
                batch_size=bs,
                shuffle=False,
                num_workers=nw,
                pin_memory=True,
            )
            display_name = split_name + suffix
            test_results = evaluate(
                raw_model,
                loader,
                self.device,
                display_name,
                self.logger,
                cfg=self.cfg,
            )
            self.logger.info(
                f"[{display_name}] rot: {test_results['rot_mean_deg']:.2f}° | "
                f"trans: {test_results['trans_mean_m']:.4f}m"
            )
            # 仅 raw 评估时跑可视化（EMA 共用同一份 axis 视图，避免重复 IO）
            if tag is None:
                run_validation_pose_visualization(
                    raw_model,
                    ds,
                    self.device,
                    self.cfg,
                    self.epoch,
                    self.vis_dir,
                    self.logger,
                    split_name=split_name,
                )

    def _ppc_ramp(self) -> float:
        """Linear 0→1 multiplier on PPC auxiliary terms."""
        e = self.epoch
        if e < self.ppc_ramp_start:
            return 0.0
        if e >= self.ppc_ramp_end:
            return 1.0
        denom = max(self.ppc_ramp_end - self.ppc_ramp_start, 1)
        return float(e - self.ppc_ramp_start) / float(denom)

    def _train_one_epoch(self) -> dict:
        """训练单个 epoch（支持 PPC 双视图拼接与 IDTD / SE2 附加损失）。"""
        self.model.train()
        running_losses = {
            "loss_total": 0,
            "loss_rot": 0,
            "loss_trans": 0,
            "loss_mask": 0,
            "loss_kp": 0,
            "loss_u": 0,
            "loss_r6d": 0,
        }
        num_batches = 0
        ppc_ramp = self._ppc_ramp()

        for batch_idx, batch in enumerate(self.train_loader):
            bbox = batch["bbox"].to(self.device)
            K = batch["K"].to(self.device)
            R_gt = batch["R_gt"].to(self.device)
            t_gt = batch["t_gt"].to(self.device)
            mask_gt = batch["mask_gt"].to(self.device)

            ppc_on = (
                self.ppc_enable_cfg
                and ("image_strong" in batch)
                and ("image_weak" in batch)
            )
            if ppc_on:
                img_w = batch["image_weak"].to(self.device)
                img_s = batch["image_strong"].to(self.device)
                B = img_w.shape[0]
                image = torch.cat([img_w, img_s], dim=0)
                forward_views = 2
                supervised_views = 2
                bbox_forward = torch.cat([bbox] * forward_views, dim=0)
                K_forward = torch.cat([K] * forward_views, dim=0)
                bbox_supervised = torch.cat([bbox] * supervised_views, dim=0)
                K_supervised = torch.cat([K] * supervised_views, dim=0)
                R_gt_supervised = torch.cat([R_gt] * supervised_views, dim=0)
                t_gt_supervised = torch.cat([t_gt] * supervised_views, dim=0)
                mask_gt_supervised = torch.cat([mask_gt] * supervised_views, dim=0)
            else:
                image = batch["image"].to(self.device)
                B = image.shape[0]
                forward_views = supervised_views = 1
                bbox_forward = bbox_supervised = bbox
                K_forward = K_supervised = K
                R_gt_supervised, t_gt_supervised = R_gt, t_gt
                mask_gt_supervised = mask_gt

            outputs = self.model(image, bbox_forward, K_forward)
            supervised_count = supervised_views * B

            with torch.no_grad():
                gt_inter = gt_pose_to_intermediates(
                    R_gt_supervised,
                    t_gt_supervised,
                    bbox_supervised,
                    K_supervised,
                    use_scale_prior=self._depth_use_scale_prior,
                    depth_scale=self._depth_scale,
                )

            kp_kwargs = {}
            if self.use_keypoint and "kp_uv_gt" in batch:
                if ppc_on:
                    kp_gt = torch.cat(
                        [batch["kp_uv_gt"]] * supervised_views, dim=0
                    ).to(self.device)
                    kp_vis = torch.cat(
                        [batch["kp_vis"]] * supervised_views, dim=0
                    ).to(self.device)
                else:
                    kp_gt = batch["kp_uv_gt"].to(self.device)
                    kp_vis = batch["kp_vis"].to(self.device)
                kp_pred = outputs.get("kp_uv")
                kp_kwargs["kp_uv_pred"] = (
                    kp_pred[:supervised_count] if kp_pred is not None else None
                )
                kp_kwargs["kp_uv_gt"] = kp_gt
                kp_kwargs["kp_vis"] = kp_vis

            lv_pose = outputs.get("log_var_pose")
            loss_dict = self.criterion(
                outputs["R_pred"][:supervised_count],
                R_gt_supervised,
                outputs["t_pred"][:supervised_count],
                t_gt_supervised,
                outputs["mask_logits"][:supervised_count],
                mask_gt_supervised,
                **kp_kwargs,
                UxUyUz_pred=outputs["UxUyUz"][:supervised_count],
                UxUyUz_gt=gt_inter["UxUyUz_gt"],
                r6d_rot_pred=outputs["r6d_rot"][:supervised_count],
                r6d_rot_gt=gt_inter["r6d_rot_gt"],
                log_var_pose=(
                    lv_pose[:supervised_count] if lv_pose is not None else None
                ),
            )
            extra = torch.tensor(0.0, device=self.device)

            # ---- IllumHead + orth (IDTD) ----
            if (
                self.use_idtd
                and outputs.get("illum_pred") is not None
                and "illum_target" in batch
                and "illum_mask" in batch
            ):
                kdim = illum_target_dim()
                strong_t = batch["illum_target"].to(self.device)
                strong_m = batch["illum_mask"].to(self.device)
                if ppc_on:
                    zt = torch.zeros(B, kdim, device=self.device)
                    zm = torch.zeros(B, kdim, device=self.device)
                    illum_tgt = torch.cat([zt, strong_t], dim=0)
                    illum_msk = torch.cat([zm, strong_m], dim=0)
                else:
                    illum_tgt = strong_t
                    illum_msk = strong_m

                extra = extra + self.w_illum * illum_param_loss(
                    outputs["illum_pred"][:supervised_count],
                    illum_tgt,
                    illum_msk,
                )

                s_cls = outputs.get("s_cls")
                l_cls = outputs.get("l_cls")
                if s_cls is not None and l_cls is not None:
                    extra = extra + self.w_orth * orth_cosine_loss(
                        s_cls[:supervised_count], l_cls[:supervised_count]
                    )
                    sp = outputs.get("s_patches")
                    lp = outputs.get("l_patches")
                    if sp is not None and lp is not None:
                        extra = extra + self.w_orth * orth_cosine_loss(
                            sp[:supervised_count].reshape(-1, sp.shape[-1]),
                            lp[:supervised_count].reshape(-1, lp.shape[-1]),
                        )

            # ---- PPC ----
            if (
                ppc_on
                and ppc_ramp > 0.0
                and outputs.get("s_cls") is not None
            ):
                ramp = ppc_ramp
                s_w = outputs["s_cls"][:B]
                s_s = outputs["s_cls"][B : 2 * B]
                extra = extra + ramp * self.w_ppc_s * ppc_structure_cosine_loss(s_w, s_s)

                extra = extra + ramp * self.w_ppc_inter * ppc_intermediate_loss(
                    outputs["UxUyUz"][:B],
                    outputs["UxUyUz"][B : 2 * B],
                    outputs["r6d_rot"][:B],
                    outputs["r6d_rot"][B : 2 * B],
                )

                if self.use_keypoint and outputs.get("kp_uv") is not None:
                    extra = extra + ramp * self.w_ppc_kp * ppc_kp_loss(
                        outputs["kp_uv"][:B],
                        outputs["kp_uv"][B : 2 * B],
                        batch["kp_vis"].to(self.device),
                    )

            loss_dict["loss_total"] = loss_dict["loss_total"] + extra

            # ---- SE(2) equivariance（额外一次前向）----
            #
            # 不能在 main loss backward 前做第二次 model forward：
            # mask head / IllumHead 中的 BatchNorm 会在第二次 forward 原地更新
            # running stats，导致第一次 forward 保存的反传版本号不一致。
            # 因此这里只准备 detached reference，真正的 SE2 forward/backward
            # 放到 main backward 之后、optimizer.step() 之前。
            se2_ctx = None
            if self.se2_enable and self.w_se2 > 0.0:
                se2_gate = torch.rand((), device=self.device)
                if self.is_distributed:
                    dist.broadcast(se2_gate, src=0)
                if se2_gate.item() < self.se2_prob:
                    ref_img = (
                        batch["image_weak"].to(self.device)
                        if ppc_on
                        else batch["image"].to(self.device)
                    )
                    theta = (
                        torch.rand(B, device=self.device)
                        * (2 * self.se2_angle_deg * math.pi / 180.0)
                        - (self.se2_angle_deg * math.pi / 180.0)
                    )
                    scale = torch.empty(B, device=self.device).uniform_(
                        self.se2_scale_min, self.se2_scale_max
                    )
                    with torch.no_grad():
                        if ppc_on:
                            u_ref = outputs["UxUyUz"][:B].detach()
                            r_ref = outputs["r6d_rot"][:B].detach()
                        else:
                            u_ref = outputs["UxUyUz"].detach()
                            r_ref = outputs["r6d_rot"].detach()
                    se2_ctx = (ref_img, theta, scale, u_ref, r_ref)

            self.optimizer.zero_grad()
            loss_dict["loss_total"].backward()

            if se2_ctx is not None:
                ref_img, theta, scale, u_ref, r_ref = se2_ctx
                img_t = apply_se2_affine_batch(ref_img, theta, scale)
                out_t = self.model(img_t, bbox, K)
                l_se2 = se2_equivariance_loss(
                    u_ref,
                    r_ref,
                    out_t["UxUyUz"],
                    out_t["r6d_rot"],
                    theta,
                    scale,
                )
                weighted_se2 = self.w_se2 * l_se2
                weighted_se2.backward()
                loss_dict["loss_total"] = (
                    loss_dict["loss_total"].detach() + weighted_se2.detach()
                )

            if self.grad_clip_enable:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip_max_norm
                )

            self.optimizer.step()

            if self.ema is not None:
                raw_for_ema = (
                    self.model.module if self.is_distributed else self.model
                )
                self.ema.update(raw_for_ema)

            for key in running_losses:
                running_losses[key] += loss_dict[key].item()
            num_batches += 1

            if self.is_main and (batch_idx + 1) % 50 == 0:
                avg_total = running_losses["loss_total"] / num_batches
                self.logger.info(
                    f"  [{batch_idx + 1}/{len(self.train_loader)}] "
                    f"loss: {avg_total:.4f}"
                )

        for key in running_losses:
            running_losses[key] /= max(num_batches, 1)

        if self.is_distributed:
            for key in running_losses:
                tensor = torch.tensor(running_losses[key], device=self.device)
                dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
                running_losses[key] = tensor.item()

        return running_losses

    def _save_epoch_visualization(self):
        """保存当前 epoch 的 mask / keypoint 可视化。"""
        raw_model = self.model.module if self.is_distributed else self.model
        if self.val_dataset is not None:
            run_epoch_mask_visualization(
                raw_model,
                self.val_dataset,
                self.device,
                self.cfg,
                self.epoch,
                self.vis_dir,
                self.logger,
            )
            if self.use_keypoint:
                run_epoch_keypoint_visualization(
                    raw_model,
                    self.val_dataset,
                    self.device,
                    self.cfg,
                    self.epoch,
                    self.vis_dir,
                    self.logger,
                )
            return

        raw_model.eval()
        with torch.no_grad():
            batch = next(iter(self.val_loader or self.train_loader))
            image = batch["image"][:1].to(self.device)
            bbox = batch["bbox"][:1].to(self.device)
            K = batch["K"][:1].to(self.device)
            mask_gt = batch["mask_gt"][:1]

            outputs = raw_model(image, bbox, K, return_aux=True)

            save_mask_comparison(
                image[0].cpu(),
                mask_gt[0],
                outputs["mask_logits"][0].cpu(),
                os.path.join(self.vis_dir, f"epoch_{self.epoch + 1}_mask.png"),
                title=f"Epoch {self.epoch + 1}",
            )

    def _save_checkpoint(
        self,
        filename: str,
        weights_module: Optional[torch.nn.Module] = None,
        source: str = "raw",
    ):
        """
        保存 checkpoint (DDP 下保存原始模型权重，非 DDP wrapper)。

        Args:
            filename: 保存到 ``{ckpt_dir}/{filename}``
            weights_module: 主权重来源；None 时取 raw 模型；可传 EMA module
                以便 ``best.pth`` 直接保存 EMA 权重
            source: 标记权重来源（``"raw"`` / ``"ema"``），写入 ckpt 元数据
        """
        raw_model = self.model.module if self.is_distributed else self.model
        weights = weights_module if weights_module is not None else raw_model
        path = os.path.join(self.ckpt_dir, filename)
        ckpt = {
            "epoch": self.epoch,
            "model_state_dict": weights.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict()
                if self.scheduler is not None
                else None
            ),
            "best_metric": self.best_metric,
            "loss_history": self.loss_history,
            "weights_source": source,
        }
        # 同 ckpt 中额外保存 EMA 副本（若可用），便于断点续训复活 EMA 通道
        if self.ema is not None:
            ckpt["ema_state_dict"] = self.ema.state_dict()
        torch.save(ckpt, path)
        self.logger.info(f"Checkpoint 已保存: {path} (source={source})")
