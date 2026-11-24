"""
Coarse Mask Head —— 从 patch tokens 预测前景 mask

coarse mask 分支用于提供前景和轮廓监督
目标是帮助 backbone 学习更稳定的前景表征，从而提升跨域泛化能力
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CoarseMaskHead(nn.Module):
    """
    将 ViT patch tokens reshape 为二维 feature map，经卷积上采样输出 coarse mask

    结构: reshape -> conv -> upsample -> conv -> upsample -> 1x1 conv

    输出: mask_logits [B, 1, Hm, Wm]（未经 sigmoid）
    """

    def __init__(self, cfg: dict):
        super().__init__()
        in_channels = cfg["model"]["mask_head"]["in_channels"]
        mid_channels = cfg["model"]["mask_head"]["mid_channels"]
        self.out_size = tuple(cfg["model"]["mask_head"]["out_size"])  # (Hm, Wm)

        # patch token 对应的空间网格尺寸
        patch_size = cfg["model"]["patch_size"]
        input_h, input_w = cfg["image"]["input_size"]
        self.grid_h = input_h // patch_size  # 14 for 224/16
        self.grid_w = input_w // patch_size  # 14 for 224/16

        # 卷积上采样路径
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels // 2),
            nn.ReLU(inplace=True),
        )
        # 最终 1x1 conv 输出单通道 mask logits
        self.out_conv = nn.Conv2d(mid_channels // 2, 1, kernel_size=1)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            patch_tokens: [B, N, C] ViT patch tokens
        Returns:
            mask_logits: [B, 1, Hm, Wm] 未经 sigmoid 的 mask 预测
        """
        B, N, C = patch_tokens.shape

        # reshape 为二维 feature map: [B, C, grid_h, grid_w]
        x = patch_tokens.transpose(1, 2).reshape(B, C, self.grid_h, self.grid_w)

        # conv + upsample x2
        x = self.conv1(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        x = self.conv2(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        # 1x1 conv
        x = self.out_conv(x)

        # 最终 resize 到目标尺寸
        if x.shape[-2:] != self.out_size:
            x = F.interpolate(
                x, size=self.out_size, mode="bilinear", align_corners=False
            )

        return x  # [B, 1, Hm, Wm]
