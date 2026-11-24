"""
SPEEDplusV2 数据集 —— 加载图像、mask、位姿标注，返回 crop 后的张量

实际数据结构:
    DATASET/speedplusv2/
    ├── synthetic/
    │   ├── images/            # 灰度 JPG (1920x1200)
    │   ├── mask/synthetic/images/  # 二值 mask PNG (0/255)
    │   ├── train.csv          # filename,cx,cy,w,h,q_w,q_x,q_y,q_z,t_x,t_y,t_z
    │   └── val.csv
    ├── sunlamp/
    │   ├── images/
    │   └── test_sunlamp.csv
    └── lightbox/
        ├── images/
        └── test_lightbox.csv

CSV 格式: filename,cx,cy,w,h,q_w,q_x,q_y,q_z,t_x,t_y,t_z
    - cx,cy,w,h: 2D bbox (中心坐标 + 宽高)
    - q_w,q_x,q_y,q_z: 四元数 (w,x,y,z)
    - t_x,t_y,t_z: 平移向量

训练增强 augmentation.keypoint_region_exposure: 按 prob 对 crop 图上关键点凸包区域随机填全白或全黑 (仅 split=train)。
"""

import csv
import os
import warnings
from typing import Dict, List, Optional, Tuple

import cv2

# 缺失/损坏图像时减少 imread 的重复 C++ 日志（仍可用 warnings 看到 Python 侧提示）
try:
    # imread 失败时 OpenCV 会刷 C++ WARN；此处压低日志，缺失样本改用占位图 + warnings.warn
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except Exception:
    pass

import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

from utils.geometry import quaternion_to_matrix
from utils.illum_targets import aug_params_dict_to_tensor
from datasets.sunlamp_style_aug import SunlampStyleAugmentor


class SPEEDplusV2Dataset(Dataset):
    """
    SPEEDplusV2 6D 位姿估计数据集

    这里返回 crop 后图像、对应的 coarse mask 监督、位姿标注和相机参数
    mask 仅在训练中用于辅助监督，不参与位姿前向输入
    """

    # 各 split 到 CSV 文件与图像目录的映射
    SPLIT_INFO = {
        "train": {"domain": "synthetic", "csv_key": "train_csv"},
        "val": {"domain": "synthetic", "csv_key": "val_csv"},
        "lightbox": {"domain": "lightbox", "csv_key": "test_csv"},
        "sunlamp": {"domain": "sunlamp", "csv_key": "test_csv"},
    }

    def __init__(self, cfg: dict, split: str = "train", transform=None):
        """
        Args:
            cfg: 完整配置字典
            split: 数据集划分名 ("train" / "val" / "lightbox" / "sunlamp")
            transform: 额外的图像增强 (仅作用于图像，不影响 mask 和标注)
        """
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.transform = transform

        data_root = cfg["data"]["root"]
        info = self.SPLIT_INFO[split]
        domain = info["domain"]
        domain_cfg = cfg["data"][domain]

        # 图像目录 (绝对路径)
        self.images_dir = os.path.join(data_root, domain_cfg["images_dir"])

        # mask 目录 (仅 synthetic 域有)
        self.has_mask = "masks_dir" in domain_cfg
        if self.has_mask:
            self.masks_dir = os.path.join(data_root, domain_cfg["masks_dir"])

        # 相机内参 (per domain)
        cam = cfg["camera"][domain]
        self.K = np.array([
            [cam["fx"], 0, cam["cx"]],
            [0, cam["fy"], cam["cy"]],
            [0, 0, 1],
        ], dtype=np.float32)

        # 图像和 mask 目标尺寸
        self.input_size = tuple(cfg["image"]["input_size"])   # (H, W) 送入网络
        self.mask_size = tuple(cfg["mask"]["output_size"])     # (Hm, Wm) mask 监督尺寸

        # 全图尺寸 [W, H]，读图失败时用黑图占位（与 SPEED 默认一致）
        orig = cfg["image"].get("original_size", [1920, 1200])
        self._orig_w, self._orig_h = int(orig[0]), int(orig[1])

        # 加载 CSV 标注
        csv_path = os.path.join(data_root, domain_cfg[info["csv_key"]])
        self.annotations = self._load_csv(csv_path)

        # 灰度感知 normalize（替换 ImageNet RGB 统计；与 image.normalize 配置一致）
        norm_cfg = (cfg.get("image", {}) or {}).get("normalize") or {}
        norm_mean = norm_cfg.get("mean", [0.5, 0.5, 0.5])
        norm_std = norm_cfg.get("std", [0.25, 0.25, 0.25])
        self.norm_mean = torch.tensor(norm_mean, dtype=torch.float32)
        self.norm_std = torch.tensor(norm_std, dtype=torch.float32)
        self.normalize = T.Normalize(mean=list(norm_mean), std=list(norm_std))
        # 每图 standardize：在 normalize 之前做 (x - x.mean()) / (x.std() + eps)
        # 把 sunlamp 整体亮度漂移在输入端消解一大部分
        self.per_image_standardize = bool(
            (cfg.get("image", {}) or {}).get("per_image_standardize", False)
        )

        # ---- 关键点投影表：训练监督与/或关键点凸包曝光增强共用 ----
        kp_cfg = cfg.get("keypoint", {})
        self.use_keypoint = kp_cfg.get("enable", False)
        self.num_keypoints = int(kp_cfg.get("num_keypoints", 11))

        aug_cfg = cfg.get("augmentation", {})
        kr = aug_cfg.get("keypoint_region_exposure", {})
        self.kp_region_exposure = self.split == "train" and bool(kr.get("enable", False))
        self.kp_region_exposure_prob = float(kr.get("prob", 0.0))

        # ---- Sunlamp 风格光度增强：仅 split=train 生效 ----
        sl_cfg = aug_cfg.get("sunlamp_style") or {}
        ppc_cfg = (cfg.get("train") or {}).get("ppc") or {}
        self.ppc_enable = self.split == "train" and bool(ppc_cfg.get("enable", False))
        self.use_sunlamp_on_strong_only = self.ppc_enable and bool(
            ppc_cfg.get("strong_sunlamp", True)
        )
        self.use_sunlamp_aug = (
            self.split == "train"
            and bool(aug_cfg.get("enable", False))
            and bool(sl_cfg.get("enable", False))
            and not (self.ppc_enable and self.use_sunlamp_on_strong_only)
        )
        # 注意：worker 进程会各自 pickle 一份 dataset；augmentor 内 RandomState
        # 不预设 seed，让多进程下默认随机源天然互不相同，避免每个 worker 输出同样增强。
        self.sunlamp_augmentor: Optional[SunlampStyleAugmentor] = (
            SunlampStyleAugmentor(sl_cfg) if self.use_sunlamp_aug else None
        )
        self.sunlamp_augmentor_strong: Optional[SunlampStyleAugmentor] = (
            SunlampStyleAugmentor(sl_cfg)
            if (
                self.ppc_enable
                and bool(aug_cfg.get("enable", False))
                and bool(sl_cfg.get("enable", False))
                and self.use_sunlamp_on_strong_only
            )
            else None
        )

        # ---- FPM：synthetic 频域振幅混合 ----
        fpm_cfg = aug_cfg.get("fpm") or {}
        self.fpm_enable = (
            self.split == "train"
            and bool(aug_cfg.get("enable", False))
            and bool(fpm_cfg.get("enable", False))
        )
        self.fpm_prob = float(fpm_cfg.get("prob", 0.4))
        self.fpm_lambda_min = float(fpm_cfg.get("lambda_min", 0.3))
        self.fpm_lambda_max = float(fpm_cfg.get("lambda_max", 0.8))
        self.fpm_pool_size = int(fpm_cfg.get("pool_size", 200))
        self._fpm_amp_pool: List[np.ndarray] = []


        self.kp_proj_table: Dict[Tuple[str, str], dict] = {}
        if self.use_keypoint or self.kp_region_exposure:
            csv_rel = kp_cfg.get(
                "projections_csv",
                "synthetic/heatmap/synthetic_keypoints_projections.csv",
            )
            csv_abs = os.path.join(data_root, csv_rel)
            if os.path.isfile(csv_abs):
                with open(csv_abs, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        fn = os.path.basename(str(row["filename"]).strip())
                        sp = str(row["split"]).strip()
                        self.kp_proj_table[(fn, sp)] = row
            else:
                if self.use_keypoint:
                    warnings.warn(
                        f"关键点 CSV 不存在，将使用全零监督: {csv_abs}",
                        UserWarning,
                        stacklevel=2,
                    )
                if self.kp_region_exposure:
                    warnings.warn(
                        f"关键点凸包曝光增强已开启但 CSV 不存在，增强将无效: {csv_abs}",
                        UserWarning,
                        stacklevel=2,
                    )
                    self.kp_region_exposure = False

        # 仅提示有限次，避免 DataLoader 多进程刷屏
        self._warned_unreadable: set = set()

    def _load_gray_as_rgb(self, img_path: str) -> tuple:
        """
        读取灰度图并复制为 3 通道。若文件缺失或损坏，返回全黑占位图 [H,W,3]。

        Returns:
            (image_rgb, valid): image [H,W,3], valid 为 True 表示图像真实存在且可读
        """
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.size == 0 or gray.ndim != 2:
            if img_path not in self._warned_unreadable and len(self._warned_unreadable) < 48:
                self._warned_unreadable.add(img_path)
                warnings.warn(
                    f"无法读取图像，已用黑图占位 ({self._orig_h}x{self._orig_w}): {img_path}",
                    UserWarning,
                    stacklevel=2,
                )
            gray = np.zeros((self._orig_h, self._orig_w), dtype=np.uint8)
            return np.stack([gray, gray, gray], axis=-1), False
        return np.stack([gray, gray, gray], axis=-1), True

    @staticmethod
    def _load_csv(csv_path: str) -> list:
        """
        读取 CSV 标注文件

        CSV 列: filename,cx,cy,w,h,q_w,q_x,q_y,q_z,t_x,t_y,t_z
        """
        annotations = []
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                anno = {
                    "filename": os.path.basename(row["filename"]),
                    "bbox_cx": float(row["cx"]),
                    "bbox_cy": float(row["cy"]),
                    "bbox_w": float(row["w"]),
                    "bbox_h": float(row["h"]),
                    "q": [
                        float(row["q_w"]), float(row["q_x"]),
                        float(row["q_y"]), float(row["q_z"]),
                    ],
                    "t": [
                        float(row["t_x"]), float(row["t_y"]),
                        float(row["t_z"]),
                    ],
                }
                annotations.append(anno)
        return annotations

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int) -> dict:
        """
        返回单条样本，包含 crop 后的图像、mask、位姿和相机参数
        """
        anno = self.annotations[idx]

        # ---- 读取灰度图像并转为 3 通道（ViT 需要 RGB 输入）----
        img_path = os.path.join(self.images_dir, anno["filename"])
        image, image_valid = self._load_gray_as_rgb(img_path)  # [H, W, 3], bool
        image_raw_shape = image.shape[:2]  # (H, W) 用于热力图缺失时占位

        # ---- 读取 mask (仅 synthetic 域) ----
        if self.has_mask:
            mask_name = os.path.splitext(anno["filename"])[0] + ".png"
            mask_path = os.path.join(self.masks_dir, mask_name)
            if os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            else:
                mask = np.zeros(image.shape[:2], dtype=np.uint8)
        else:
            # sunlamp / lightbox 无 mask，用全零占位
            mask = np.zeros(image.shape[:2], dtype=np.uint8)

        # ---- 位姿标注 ----
        q = np.array(anno["q"], dtype=np.float32)   # (w, x, y, z)
        t_gt = np.array(anno["t"], dtype=np.float32)  # (x, y, z)
        # 四元数转旋转矩阵
        R_gt = quaternion_to_matrix(torch.from_numpy(q)).numpy()  # [3, 3]

        # ---- 相机内参 ----
        K = self.K.copy()

        # ---- 从 CSV 的 (cx, cy, w, h) 构造 bbox (x1, y1, x2, y2) ----
        cx, cy = anno["bbox_cx"], anno["bbox_cy"]
        bw, bh = anno["bbox_w"], anno["bbox_h"]
        bbox = np.array([
            cx - bw / 2, cy - bh / 2,
            cx + bw / 2, cy + bh / 2,
        ], dtype=np.float32)

        # ---- Crop 并 resize ----
        image_crop, mask_crop, bbox_tensor = self._crop_and_resize(
            image, mask, bbox
        )

        # ---- 训练时：按概率对关键点凸包区域做过曝(全白)/欠曝(全黑) ----
        if self.kp_region_exposure and self.kp_region_exposure_prob > 0.0:
            if np.random.random() < self.kp_region_exposure_prob:
                image_crop = self._apply_keypoint_region_exposure(
                    image_crop, bbox_tensor, anno
                )

        # ---- 训练：光度增强 / PPC 双视图 / FPM ----
        aug_params: Dict[str, Optional[float]] = SunlampStyleAugmentor.empty_params()

        if self.split == "train" and self.ppc_enable:
            weak_u8 = image_crop.copy()
            strong_u8 = image_crop.copy()
            if self.sunlamp_augmentor_strong is not None:
                strong_u8, aug_params = self.sunlamp_augmentor_strong.augment(strong_u8)
            strong_u8 = self._apply_fpm(strong_u8)
            image_weak_t = self._rgb_uint8_to_tensor(weak_u8)
            image_strong_t = self._rgb_uint8_to_tensor(strong_u8)
            image_tensor = image_weak_t
        else:
            if self.sunlamp_augmentor is not None:
                image_crop, aug_params = self.sunlamp_augmentor.augment(image_crop)
            image_crop = self._apply_fpm(image_crop)
            image_tensor = self._rgb_uint8_to_tensor(image_crop)

        # mask: [1, Hm, Wm], float32, 0 或 1
        mask_resized = cv2.resize(
            mask_crop, (self.mask_size[1], self.mask_size[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        mask_tensor = torch.from_numpy(mask_resized).unsqueeze(0).float() / 255.0

        R_tensor = torch.from_numpy(R_gt)
        t_tensor = torch.from_numpy(t_gt)
        K_tensor = torch.from_numpy(K)

        meta = {
            "filename": anno["filename"],
            "split": self.split,
            "index": idx,
            "image_valid": image_valid,
        }

        # ``aug_params`` 中 None 不能被 default_collate；转成定长 tensor + mask
        illum_target_t, illum_mask_t = aug_params_dict_to_tensor(
            aug_params, device=torch.device("cpu")
        )

        sample = {
            "mask_gt": mask_tensor,      # [1, Hm, Wm]
            "R_gt": R_tensor,            # [3, 3]
            "t_gt": t_tensor,            # [3]
            "K": K_tensor,               # [3, 3]
            "bbox": bbox_tensor,         # [4]  (x1, y1, x2, y2)
            "meta": meta,
            "illum_target": illum_target_t,   # [K]
            "illum_mask": illum_mask_t,       # [K]
        }
        if self.split == "train" and self.ppc_enable:
            sample["image_weak"] = image_weak_t
            sample["image_strong"] = image_strong_t
            sample["image"] = image_weak_t
        else:
            sample["image"] = image_tensor

        # ---- 关键点 GT：CSV 全图 (u,v) -> 与图像同一正方形 crop + resize 后的 [-1,1] 归一化 ----
        if self.use_keypoint:
            x1n, y1n, x2n, y2n = bbox_tensor.float().tolist()
            uv_gt, vis = self._keypoints_from_projection_row(
                self.kp_proj_table.get((anno["filename"], self.split)),
                x1n,
                y1n,
                x2n,
                y2n,
            )
            sample["kp_uv_gt"] = torch.from_numpy(uv_gt)
            sample["kp_vis"] = torch.from_numpy(vis)

        return sample

    def _rgb_uint8_to_tensor(self, image_crop: np.ndarray) -> torch.Tensor:
        """HWC uint8 -> normalized [3,H,W] tensor with optional torchvision aug."""
        image_tensor = torch.from_numpy(image_crop).permute(2, 0, 1).float() / 255.0
        if self.transform is not None:
            image_tensor = self.transform(image_tensor)
        if self.per_image_standardize:
            mu = image_tensor.mean()
            sd = image_tensor.std().clamp(min=1e-3)
            image_tensor = (image_tensor - mu) / sd
        return self.normalize(image_tensor)

    def _fpm_maybe_push(self, amp: np.ndarray) -> None:
        if self.fpm_pool_size <= 0:
            return
        a = amp.astype(np.float32, copy=False)
        if len(self._fpm_amp_pool) < self.fpm_pool_size:
            self._fpm_amp_pool.append(a.copy())
            return
        j = int(np.random.randint(0, len(self._fpm_amp_pool)))
        self._fpm_amp_pool[j] = a.copy()

    def _apply_fpm(self, image_hwc: np.ndarray) -> np.ndarray:
        """Frequency amplitude mix; keeps phase (geometry) fixed."""
        if not self.fpm_enable:
            return image_hwc
        gray = image_hwc.mean(axis=2).astype(np.float32)
        Fa = np.fft.fft2(gray)
        amp_a = np.abs(Fa)
        phase_a = np.angle(Fa)
        self._fpm_maybe_push(amp_a)

        if len(self._fpm_amp_pool) == 0 or np.random.random() >= self.fpm_prob:
            return image_hwc

        amp_b = self._fpm_amp_pool[int(np.random.randint(0, len(self._fpm_amp_pool)))]
        if amp_b.shape != amp_a.shape:
            return image_hwc
        lam = float(np.random.uniform(self.fpm_lambda_min, self.fpm_lambda_max))
        amp_mix = (1.0 - lam) * amp_a + lam * amp_b.astype(np.float32)
        gray_new = np.real(np.fft.ifft2(amp_mix * np.exp(1j * phase_a)))
        gray_new_u8 = np.clip(gray_new, 0.0, 255.0).astype(np.uint8)
        return np.stack([gray_new_u8, gray_new_u8, gray_new_u8], axis=-1)

    def _apply_keypoint_region_exposure(
        self,
        image_crop: np.ndarray,
        bbox_tensor: torch.Tensor,
        anno: dict,
    ) -> np.ndarray:
        """
        在 crop 图上，将可见关键点 2D 投影的凸包区域整体置为全白(过曝)或全黑(欠曝)。

        Args:
            image_crop: [H, W, 3] uint8
            bbox_tensor: 正方形 crop 在全图上的 [x1,y1,x2,y2]
            anno: 含 filename
        """
        if not self.kp_proj_table:
            return image_crop
        row = self.kp_proj_table.get((anno["filename"], self.split))
        x1n, y1n, x2n, y2n = bbox_tensor.float().tolist()
        uv_gt, vis = self._keypoints_from_projection_row(
            row, x1n, y1n, x2n, y2n
        )
        h, w = image_crop.shape[:2]
        pts = []
        for k in range(self.num_keypoints):
            if float(vis[k]) < 0.5:
                continue
            un, vn = float(uv_gt[k, 0]), float(uv_gt[k, 1])
            px = (un + 1.0) * 0.5 * float(max(w - 1, 1))
            py = (vn + 1.0) * 0.5 * float(max(h - 1, 1))
            pts.append([px, py])
        if len(pts) < 3:
            return image_crop

        pts_arr = np.asarray(pts, dtype=np.float32)
        hull = cv2.convexHull(pts_arr.astype(np.int32))
        if hull is None or len(hull) < 3:
            return image_crop

        out = image_crop.copy()
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 255)
        if np.random.random() < 0.5:
            out[mask > 0] = 255
        else:
            out[mask > 0] = 0
        return out

    @staticmethod
    def _uv_full_to_crop_norm(
        u: float,
        v: float,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        out_h: int,
        out_w: int,
    ) -> tuple:
        """全图像素坐标 -> resize 后 crop 内相对中心的 [-1,1] 归一化 (与 Ux/Uy 尺度一致)。"""
        cw = max(float(x2 - x1), 1e-6)
        ch = max(float(y2 - y1), 1e-6)
        uc = float(u) - x1
        vc = float(v) - y1
        u_in = uc * (float(out_w) / cw)
        v_in = vc * (float(out_h) / ch)
        un = (u_in - float(out_w) / 2.0) / (float(out_w) / 2.0)
        vn = (v_in - float(out_h) / 2.0) / (float(out_h) / 2.0)
        return un, vn

    def _keypoints_from_projection_row(
        self,
        row: Optional[dict],
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            uv_gt: [Nk, 2] float32
            vis:   [Nk] float32  0/1
        """
        nk = self.num_keypoints
        uv_gt = np.zeros((nk, 2), dtype=np.float32)
        vis = np.zeros((nk,), dtype=np.float32)
        oh, ow = int(self.input_size[0]), int(self.input_size[1])
        if row is None:
            return uv_gt, vis
        for k in range(nk):
            try:
                vk = int(float(row[f"kp{k}_vis"]))
            except (KeyError, ValueError):
                vk = 0
            if not vk:
                continue
            try:
                u = float(row[f"kp{k}_u"])
                v = float(row[f"kp{k}_v"])
            except (KeyError, ValueError):
                continue
            if u < -0.5 and v < -0.5:
                continue
            un, vn = self._uv_full_to_crop_norm(u, v, x1, y1, x2, y2, oh, ow)
            uv_gt[k, 0] = np.clip(un, -1.0, 1.0)
            uv_gt[k, 1] = np.clip(vn, -1.0, 1.0)
            vis[k] = 1.0
        return uv_gt, vis

    def _crop_and_resize(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        bbox: np.ndarray,
    ) -> tuple:
        """
        根据 bbox 对图像和 mask 进行正方形 crop，并统一 resize 到目标尺寸
        对图像和 mask 做同步几何变换，保证空间对齐

        Args:
            image: [H, W, 3] 原始图像
            mask: [H, W] 原始 mask
            bbox: [4] (x1, y1, x2, y2)
        Returns:
            image_crop: [input_H, input_W, 3]
            mask_crop: [input_H, input_W]
            bbox_tensor: [4] 实际使用的 bbox
        """
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]

        # 以 bbox 中心为基准做正方形 crop，带 10% margin
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1) * 1.1

        x1_new = int(max(0, cx - side / 2))
        y1_new = int(max(0, cy - side / 2))
        x2_new = int(min(w, cx + side / 2))
        y2_new = int(min(h, cy + side / 2))

        # 同步 crop
        image_crop = image[y1_new:y2_new, x1_new:x2_new]
        mask_crop = mask[y1_new:y2_new, x1_new:x2_new]

        # 同步 resize
        image_crop = cv2.resize(
            image_crop, (self.input_size[1], self.input_size[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        mask_crop = cv2.resize(
            mask_crop, (self.input_size[1], self.input_size[0]),
            interpolation=cv2.INTER_NEAREST,
        )

        bbox_tensor = torch.tensor(
            [x1_new, y1_new, x2_new, y2_new], dtype=torch.float32
        )
        return image_crop, mask_crop, bbox_tensor
