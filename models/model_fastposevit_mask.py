"""PAID-ViT with the pose decoder and auxiliary training heads."""

import torch
from torch import nn

from models.idtd import IDTDSplitter, IllumHead
from models.mask_head import CoarseMaskHead
from models.paper_paup import PaperPoseHead
from models.pose_recovery import PoseRecovery
from models.vit_backbone import ViTBackbone
from utils.illum_targets import illum_target_dim


class FastPoseViTMask(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        model = cfg["model"]
        idtd = model["idtd"]
        if not idtd["enable"] or cfg.get("keypoint", {}).get("enable"):
            raise ValueError("PAID-ViT requires IDTD and uses a direct pose head.")
        self.backbone = ViTBackbone(cfg)
        self.pose_head = PaperPoseHead(cfg)
        self.mask_head = CoarseMaskHead(cfg)
        self.pose_recovery = PoseRecovery(cfg)
        dim = model["embed_dim"]
        self.idtd = IDTDSplitter(dim, hidden_mult=idtd["hidden_mult"], dropout=idtd["dropout"])
        self.illum_head = IllumHead(
            dim, illum_target_dim(), hidden_dim=idtd["illum_head_hidden"], use_bn=idtd["illum_head_bn"]
        )

    def forward(
        self, image: torch.Tensor, bbox: torch.Tensor, K: torch.Tensor, return_aux: bool | None = None
    ) -> dict:
        if return_aux is None:
            return_aux = self.training
        cls_token, patch_tokens = self.backbone(image)
        if return_aux:
            s_cls, l_cls = self.idtd.split_cls(cls_token)
            s_patches, l_patches = self.idtd.split_patches(patch_tokens)
            illum_pred = self.illum_head(l_cls)
            mask_logits = self.mask_head(patch_tokens)
        else:
            s_cls = self.idtd.mlp_s(cls_token)
            s_patches = self.idtd.mlp_s(patch_tokens)
        result = self.pose_head(s_cls, s_patches, return_variance=return_aux)
        pose = self.pose_recovery(result["UxUyUz"], result["r6d_rot"], bbox, K)
        result.update(R_pred=pose["R_pred"], t_pred=pose["t_pred"], pose_token_source="s")
        if return_aux:
            result.update(
                mask_logits=mask_logits, s_cls=s_cls, l_cls=l_cls, s_patches=s_patches,
                l_patches=l_patches, illum_pred=illum_pred,
            )
        return result
