"""Exponential moving average of model parameters. Buffers are copied from the online model."""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn


class ModelEMA:
    """
    指数移动平均封装。

    用法:
        ema = ModelEMA(raw_model, decay=0.999, start_step=N)
        # 训练循环
        for step in range(...):
            optimizer.step()
            ema.update(raw_model)
        # 评估
        results = evaluate(ema.module, ...)

    Args:
        model:   被跟踪的源模型（DDP 下传 raw_model = model.module）
        decay:   EMA 衰减；常用 0.999；越接近 1 越平滑
        start_step: 累积起始 step；在此之前每次 update 都直接拷贝权重，
                    避免训练初期不稳定权重污染 EMA
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        start_step: int = 0,
    ):
        self.module: nn.Module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.start_step = int(start_step)
        self.step_counter = 0
        self.started = False  # True 表示已经过 start_step

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """对 EMA 副本做一次更新；step < start_step 时直接拷贝权重。"""
        self.step_counter += 1
        # 如果 DDP 包装了 model，取 .module
        src = model.module if hasattr(model, "module") else model

        if not self.started:
            if self.step_counter < self.start_step:
                # 起步阶段：保持 EMA = src（不算累积）
                self._copy(src)
                return
            # 越过 start_step 边界后第一次 update：再做一次硬拷贝作为初值
            self._copy(src)
            self.started = True
            return

        d = self.decay
        for p_ema, p in zip(self.module.parameters(), src.parameters()):
            p_ema.data.mul_(d).add_(p.data, alpha=1.0 - d)
        for b_ema, b in zip(self.module.buffers(), src.buffers()):
            b_ema.data.copy_(b.data)

    def _copy(self, src: nn.Module) -> None:
        """把 src 的 parameter / buffer 完整复制到 EMA。"""
        for p_ema, p in zip(self.module.parameters(), src.parameters()):
            p_ema.data.copy_(p.data)
        for b_ema, b in zip(self.module.buffers(), src.buffers()):
            b_ema.data.copy_(b.data)

    # ---------------- 状态字典 IO（断点续训）----------------

    def state_dict(self) -> dict:
        return {
            "module": self.module.state_dict(),
            "decay": self.decay,
            "start_step": self.start_step,
            "step_counter": self.step_counter,
            "started": self.started,
        }

    def load_state_dict(self, state: Optional[dict]) -> None:
        if state is None:
            return
        if "module" in state:
            self.module.load_state_dict(state["module"])
        self.decay = float(state.get("decay", self.decay))
        self.start_step = int(state.get("start_step", self.start_step))
        self.step_counter = int(state.get("step_counter", 0))
        self.started = bool(state.get("started", False))


def build_ema_from_cfg(
    raw_model: nn.Module,
    cfg: dict,
    steps_per_epoch: int,
) -> Optional[ModelEMA]:
    """
    根据 ``cfg.train.ema`` 构造 EMA；未启用返回 None。

    Args:
        raw_model: 解 DDP 后的模型实例
        steps_per_epoch: 每 epoch 的 optimizer step 数（用于把 ratio 转 step）
    """
    ema_cfg = ((cfg.get("train") or {}).get("ema") or {})
    if not ema_cfg.get("enable", False):
        return None
    decay = float(ema_cfg.get("decay", 0.999))
    ratio = float(ema_cfg.get("start_epoch_ratio", 0.6))
    total_epochs = int(cfg.get("train", {}).get("epochs", 100))
    start_epoch = max(0, int(total_epochs * ratio))
    start_step = max(0, start_epoch * max(steps_per_epoch, 1))
    return ModelEMA(raw_model, decay=decay, start_step=start_step)
