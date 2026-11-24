"""Photometric augmentation for synthetic training crops. Returns the image and augmentation parameters for illumination supervision."""

from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np


def _rng_uniform(rng: np.random.RandomState, lo: float, hi: float) -> float:
    """从 RandomState 取均匀采样标量，避免 np.random 全局污染。"""
    if hi <= lo:
        return float(lo)
    return float(rng.uniform(lo, hi))


class SunlampStyleAugmentor:
    """
    光度域随机化链。每个子变换独立按 prob 触发；不触发的项在 params 中以 None 记录。

    Args:
        cfg_aug_sunlamp: 配置字典 ``augmentation.sunlamp_style`` 子段
        rng: 可选 numpy RandomState，便于复现性实验；不传则使用全局 np.random
    """

    def __init__(self, cfg_aug_sunlamp: Optional[dict] = None,
                 rng: Optional[np.random.RandomState] = None):
        self.cfg = cfg_aug_sunlamp or {}
        self.enabled = bool(self.cfg.get("enable", False))
        self.rng = rng if rng is not None else np.random.RandomState()

    @staticmethod
    def empty_params() -> Dict[str, Optional[float]]:
        """返回一组全 None 的占位参数字典（推理或未触发时使用）。"""
        return {
            "gamma": None,
            "clahe": None,
            "solarize": None,
            "specular_intensity": None,
            "specular_count": None,
            "shadow_alpha": None,
            "motion_kernel": None,
            "jpeg_q": None,
        }

    # =========================================================
    # 单图入口
    # =========================================================

    def augment(self, image: np.ndarray) -> tuple:
        """
        Args:
            image: ``[H, W, 3]`` uint8（speedplusv2 灰度图复制 3 通道）
        Returns:
            (image_aug, params)
                image_aug: ``[H, W, 3]`` uint8
                params: dict，记录每项实际参数；未触发为 None
        """
        params = self.empty_params()
        if not self.enabled or image is None or image.size == 0:
            return image, params

        out = image
        out, params["gamma"] = self._apply_gamma(out)
        out, params["clahe"] = self._apply_clahe(out)
        out, params["solarize"] = self._apply_solarize(out)
        out, p_spec = self._apply_specular(out)
        params["specular_intensity"] = p_spec[0]
        params["specular_count"] = p_spec[1]
        out, params["shadow_alpha"] = self._apply_cast_shadow(out)
        out, params["motion_kernel"] = self._apply_motion_blur(out)
        out, params["jpeg_q"] = self._apply_jpeg(out)
        return out, params

    # =========================================================
    # 子变换实现（每个返回 image + 触发参数 / None）
    # =========================================================

    def _apply_gamma(self, image: np.ndarray):
        """整图 gamma 抖动；γ<1 提亮、γ>1 压暗（对应 sunlamp 的高/低曝光）。"""
        cfg = self.cfg.get("gamma") or {}
        prob = float(cfg.get("prob", 0.0))
        if prob <= 0 or self.rng.rand() >= prob:
            return image, None
        gamma = _rng_uniform(self.rng, float(cfg.get("min", 0.4)), float(cfg.get("max", 2.5)))
        # 防 gamma=0 数值病；用 LUT 加速
        inv_gamma = 1.0 / max(gamma, 1e-3)
        lut = (np.linspace(0, 1, 256) ** inv_gamma * 255.0).clip(0, 255).astype(np.uint8)
        out = cv2.LUT(image, lut)
        return out, gamma

    def _apply_clahe(self, image: np.ndarray):
        """CLAHE 局部自适应对比度均衡，缩小整体亮度域差。"""
        cfg = self.cfg.get("clahe") or {}
        prob = float(cfg.get("prob", 0.0))
        if prob <= 0 or self.rng.rand() >= prob:
            return image, None
        clip = _rng_uniform(self.rng, float(cfg.get("clip_min", 1.0)), float(cfg.get("clip_max", 4.0)))
        tile = int(cfg.get("tile_grid", 8))
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
        # 灰度复制三通道，单通道做 CLAHE 即可
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        eq = clahe.apply(gray)
        out = np.stack([eq, eq, eq], axis=-1) if image.ndim == 3 else eq
        return out, clip

    def _apply_solarize(self, image: np.ndarray):
        """Solarize：亮度高于阈值的像素被翻折，模拟过曝传感器饱和翻转。"""
        cfg = self.cfg.get("solarize") or {}
        prob = float(cfg.get("prob", 0.0))
        if prob <= 0 or self.rng.rand() >= prob:
            return image, None
        lo = int(cfg.get("thresh_min", 96))
        hi = int(cfg.get("thresh_max", 192))
        thresh = int(self.rng.randint(min(lo, hi), max(lo, hi) + 1))
        out = np.where(image >= thresh, 255 - image, image).astype(np.uint8)
        return out, float(thresh)

    def _apply_specular(self, image: np.ndarray):
        """
        镜面高光斑：随机 1~N 个高斯亮斑乘性叠加到图像。
        模拟 sunlamp 强方向光在金属/太阳能板上的镜面反射。
        """
        cfg = self.cfg.get("specular_blob") or {}
        prob = float(cfg.get("prob", 0.0))
        if prob <= 0 or self.rng.rand() >= prob:
            return image, (None, None)
        n_min = int(cfg.get("num_min", 1))
        n_max = int(cfg.get("num_max", 3))
        n = int(self.rng.randint(min(n_min, n_max), max(n_min, n_max) + 1))
        sigma_lo = float(cfg.get("sigma_min", 3.0))
        sigma_hi = float(cfg.get("sigma_max", 12.0))
        I_lo = float(cfg.get("intensity_min", 1.3))
        I_hi = float(cfg.get("intensity_max", 2.0))

        h, w = image.shape[:2]
        out = image.astype(np.float32)
        max_intensity = 1.0
        for _ in range(max(n, 1)):
            cx = int(self.rng.randint(0, w))
            cy = int(self.rng.randint(0, h))
            sigma = _rng_uniform(self.rng, sigma_lo, sigma_hi)
            intensity = _rng_uniform(self.rng, I_lo, I_hi)
            max_intensity = max(max_intensity, intensity)

            # 构建高斯亮斑（仅在 ±3σ 内有效）
            r = int(np.ceil(3.0 * sigma))
            x0, x1 = max(cx - r, 0), min(cx + r + 1, w)
            y0, y1 = max(cy - r, 0), min(cy + r + 1, h)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
            mult = 1.0 + (intensity - 1.0) * g  # ∈ [1, intensity]
            patch = out[y0:y1, x0:x1, :] * mult[..., None]
            out[y0:y1, x0:x1, :] = patch

        out = np.clip(out, 0.0, 255.0).astype(np.uint8)
        return out, (float(max_intensity), int(n))

    def _apply_cast_shadow(self, image: np.ndarray):
        """
        投射阴影：随机方向半平面 + 距边界的高斯软化，被覆盖一侧乘性压暗。
        """
        cfg = self.cfg.get("cast_shadow") or {}
        prob = float(cfg.get("prob", 0.0))
        if prob <= 0 or self.rng.rand() >= prob:
            return image, None
        alpha_lo = float(cfg.get("alpha_min", 0.3))
        alpha_hi = float(cfg.get("alpha_max", 0.7))
        edge = float(cfg.get("edge_softness", 8.0))
        alpha = _rng_uniform(self.rng, alpha_lo, alpha_hi)

        h, w = image.shape[:2]
        # 随机方向 (cos θ, sin θ) 与中心点
        theta = self.rng.uniform(0, 2 * np.pi)
        nx, ny = np.cos(theta), np.sin(theta)
        cx = self.rng.uniform(0.3, 0.7) * w
        cy = self.rng.uniform(0.3, 0.7) * h

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # 有符号距离：>0 一侧不变，<0 一侧被压暗，sigmoid 软化边界
        d = (xx - cx) * nx + (yy - cy) * ny
        soft = 1.0 / (1.0 + np.exp(d / max(edge, 1e-3)))   # ≈1 在阴影侧、≈0 在受光侧
        # mult 在阴影侧逼近 alpha，在受光侧逼近 1
        mult = 1.0 - (1.0 - alpha) * soft
        out = image.astype(np.float32) * mult[..., None]
        out = np.clip(out, 0.0, 255.0).astype(np.uint8)
        return out, alpha

    def _apply_motion_blur(self, image: np.ndarray):
        """运动模糊：随机方向、随机 kernel 大小的方向卷积。"""
        cfg = self.cfg.get("motion_blur") or {}
        prob = float(cfg.get("prob", 0.0))
        if prob <= 0 or self.rng.rand() >= prob:
            return image, None
        kernels: List[int] = [int(k) for k in cfg.get("kernels", [3, 5, 7])]
        if not kernels:
            return image, None
        k = int(kernels[self.rng.randint(0, len(kernels))])
        if k < 3:
            k = 3
        if k % 2 == 0:
            k += 1

        kernel = np.zeros((k, k), dtype=np.float32)
        # 在 kernel 中心画一条随机方向的细线
        theta = self.rng.uniform(0, np.pi)
        cx = (k - 1) / 2.0
        cy = (k - 1) / 2.0
        dx, dy = np.cos(theta), np.sin(theta)
        half = (k - 1) / 2.0
        for s in np.linspace(-half, half, k * 2):
            x = int(round(cx + s * dx))
            y = int(round(cy + s * dy))
            if 0 <= x < k and 0 <= y < k:
                kernel[y, x] = 1.0
        s = kernel.sum()
        kernel = kernel / s if s > 0 else kernel
        out = cv2.filter2D(image, -1, kernel)
        return out, float(k)

    def _apply_jpeg(self, image: np.ndarray):
        """模拟真实采集压缩噪声：随机 JPEG 质量。"""
        cfg = self.cfg.get("jpeg") or {}
        prob = float(cfg.get("prob", 0.0))
        if prob <= 0 or self.rng.rand() >= prob:
            return image, None
        q_lo = int(cfg.get("quality_min", 40))
        q_hi = int(cfg.get("quality_max", 90))
        q = int(self.rng.randint(min(q_lo, q_hi), max(q_lo, q_hi) + 1))
        ok, enc = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return image, None
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR if image.ndim == 3 else cv2.IMREAD_GRAYSCALE)
        if out is None:
            return image, None
        if out.ndim == 2 and image.ndim == 3:
            out = np.stack([out, out, out], axis=-1)
        return out, float(q)
