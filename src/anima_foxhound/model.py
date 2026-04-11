"""Full BDTrack model assembly — Paper Sections 3.1-3.4.

Combines the single-stream ViT backbone, MBRV blur augmentation,
DEEM dynamic exit, and FCN prediction head into one nn.Module.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .backbone import BDTrackBackbone
from .deem import DEEM
from .head import PredictionHead
from .losses import BDTrackLoss
from .mbrv import MBRVLoss, MotionBlurAugmentor


@dataclass
class BDTrackOutput:
    cls_map: torch.Tensor  # (B, 1, H, W)
    offset_map: torch.Tensor  # (B, 2, H, W)
    size_map: torch.Tensor  # (B, 2, H, W)
    exit_layer: int
    sparsity_loss: torch.Tensor
    blur_loss: torch.Tensor


class BDTrack(nn.Module):
    """BDTrack: Blur-robust Dynamic ViT Tracker.

    Paper: Learning Motion Blur Robust ViTs for UAV Tracking
    ArXiv: 2407.05383

    Args:
        template_size: Template patch size (paper: 128).
        search_size: Search region size (paper: 256).
        patch_size: ViT patch size (paper: 16).
        embed_dim: Embedding dimension (DeiT-Tiny: 192).
        depth: Number of transformer layers (DeiT-Tiny: 12).
        num_heads: Attention heads (DeiT-Tiny: 3).
        epsilon: DEEM exit threshold margin (paper: 0.05).
        nenf: Never-exit-from layers (paper: 3).
        tau: DEEM confidence temperature.
        rho: Blur loss weight (paper: 1e-4).
        blur_kernel_sizes: Motion blur kernel sizes for MBRV.
    """

    def __init__(
        self,
        template_size: int = 128,
        search_size: int = 256,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        epsilon: float = 0.05,
        nenf: int = 3,
        tau: float = 0.8,
        rho: float = 1e-4,
        blur_kernel_sizes: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.template_size = template_size
        self.search_size = search_size
        self.embed_dim = embed_dim
        self.depth = depth

        self.backbone = BDTrackBackbone(
            template_size=template_size,
            search_size=search_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
        )

        self.blur_augmentor = MotionBlurAugmentor(kernel_sizes=blur_kernel_sizes or [3, 5, 7])
        self.mbrv_loss = MBRVLoss(rho=rho)

        self.deem = DEEM(
            embed_dim=embed_dim,
            depth=depth,
            epsilon=epsilon,
            nenf=nenf,
            tau=tau,
        )

        self.head = PredictionHead(
            embed_dim=embed_dim,
            search_size=search_size,
            patch_size=patch_size,
        )

    @property
    def n_template(self) -> int:
        return self.backbone.n_template

    def forward(
        self, template: torch.Tensor, search: torch.Tensor
    ) -> BDTrackOutput:
        """Full BDTrack forward pass.

        Args:
            template: (B, 3, 128, 128) clean template image
            search: (B, 3, 256, 256) search region image

        Returns:
            BDTrackOutput with predictions and auxiliary losses.
        """
        # --- MBRV: blur the template and compute robustness loss ---
        blurred_template = self.blur_augmentor(template)

        # Clean forward
        clean_tokens, clean_layer_search = self.backbone(template, search)
        clean_template_tokens = clean_tokens[:, : self.n_template, :]

        # Blurred forward (for L_br during training)
        blur_loss = torch.tensor(0.0, device=template.device)
        if self.training:
            blurred_tokens, _ = self.backbone(blurred_template, search)
            blurred_template_tokens = blurred_tokens[:, : self.n_template, :]
            blur_loss = self.mbrv_loss(clean_template_tokens, blurred_template_tokens)

        # --- DEEM: dynamic early exit ---
        selected_search_tokens, exit_layer, sparsity_loss = self.deem(clean_layer_search)

        # --- Prediction head ---
        cls_map, offset_map, size_map = self.head(selected_search_tokens)

        return BDTrackOutput(
            cls_map=cls_map,
            offset_map=offset_map,
            size_map=size_map,
            exit_layer=exit_layer,
            sparsity_loss=sparsity_loss,
            blur_loss=blur_loss,
        )

    @classmethod
    def from_config(cls, config: dict) -> "BDTrack":
        """Build model from a flat config dict."""
        return cls(
            template_size=config.get("template_size", 128),
            search_size=config.get("search_size", 256),
            patch_size=config.get("patch_size", 16),
            embed_dim=config.get("embed_dim", 192),
            depth=config.get("depth", 12),
            num_heads=config.get("num_heads", 3),
            epsilon=config.get("epsilon", 0.05),
            nenf=config.get("nenf", 3),
            tau=config.get("tau", 0.8),
            rho=config.get("rho", 1e-4),
            blur_kernel_sizes=config.get("blur_kernel_sizes", [3, 5, 7]),
        )
