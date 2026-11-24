"""
ViT Backbone —— 封装预训练 ViT，提取 CLS token 和 patch tokens

backbone 负责提取全局 CLS token 和局部 patch token
CLS token 用于主位姿回归，patch token 用于 coarse mask 预测
"""

import torch
import torch.nn as nn
import timm


class ViTBackbone(nn.Module):
    """
    预训练 ViT 特征提取器

    输出:
        cls_token:   [B, C]     全局分类 token，用于位姿回归
        patch_tokens: [B, N, C] 局部 patch tokens，用于 mask 预测
    """

    def __init__(self, cfg: dict):
        super().__init__()
        model_name = cfg["model"]["backbone"]
        pretrained = cfg["model"]["pretrained"]

        # 加载 timm 预训练 ViT（不带分类头）
        self.vit = timm.create_model(
            model_name, pretrained=pretrained, num_classes=0, global_pool=""
        )
        self.embed_dim = cfg["model"]["embed_dim"]

    def forward(self, x: torch.Tensor) -> tuple:
        tokens = self.vit.forward_features(x)
        return tokens[:, 0, :], tokens[:, 1:, :]
