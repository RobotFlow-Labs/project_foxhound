"""FCN Prediction Head — Paper Section 3.4.

The prediction head operates on search region tokens reshaped to a 2D
feature map and produces three outputs:
- cls_map: classification score map (foreground/background)
- offset_map: sub-pixel offset regression
- size_map: bounding box width/height regression

Architecture: Conv-BN-ReLU stacks as described in the paper.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class PredictionHead(nn.Module):
    """FCN prediction head producing cls, offset, and size maps.

    Args:
        embed_dim: Input token dimension from backbone.
        search_size: Spatial size of the search region.
        patch_size: Patch size used by backbone (determines feature map size).
        hidden_dim: Hidden channels in conv layers.
    """

    def __init__(
        self,
        embed_dim: int = 192,
        search_size: int = 256,
        patch_size: int = 16,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.feat_size = search_size // patch_size  # 16
        self.embed_dim = embed_dim

        # Classification branch
        self.cls_tower = nn.Sequential(
            ConvBNReLU(embed_dim, hidden_dim),
            ConvBNReLU(hidden_dim, hidden_dim),
            ConvBNReLU(hidden_dim, hidden_dim),
        )
        self.cls_head = nn.Conv2d(hidden_dim, 1, kernel_size=1)

        # Offset regression branch
        self.offset_tower = nn.Sequential(
            ConvBNReLU(embed_dim, hidden_dim),
            ConvBNReLU(hidden_dim, hidden_dim),
        )
        self.offset_head = nn.Conv2d(hidden_dim, 2, kernel_size=1)

        # Size regression branch
        self.size_tower = nn.Sequential(
            ConvBNReLU(embed_dim, hidden_dim),
            ConvBNReLU(hidden_dim, hidden_dim),
        )
        self.size_head = nn.Conv2d(hidden_dim, 2, kernel_size=1)

    def _tokens_to_map(self, tokens: torch.Tensor) -> torch.Tensor:
        """Reshape (B, N_s, D) -> (B, D, H, W)."""
        B, N, D = tokens.shape
        return tokens.transpose(1, 2).reshape(B, D, self.feat_size, self.feat_size)

    def forward(
        self, search_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict cls, offset, and size maps.

        Args:
            search_tokens: (B, N_s, D) search region tokens

        Returns:
            cls_map: (B, 1, H, W) classification logits
            offset_map: (B, 2, H, W) sub-pixel offsets
            size_map: (B, 2, H, W) width/height predictions (sigmoid-scaled)
        """
        feat = self._tokens_to_map(search_tokens)
        cls_map = self.cls_head(self.cls_tower(feat))
        offset_map = self.offset_head(self.offset_tower(feat))
        size_map = torch.sigmoid(self.size_head(self.size_tower(feat)))
        return cls_map, offset_map, size_map
