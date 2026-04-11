"""Single-stream ViT backbone for BDTrack (Paper Section 3.1).

The tracker concatenates template and search patch tokens into one sequence
and processes them through a standard ViT encoder.  Template tokens occupy
the first ``n_template`` positions; search tokens follow.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """Convert image patches to token embeddings (Section 3.1)."""

    def __init__(self, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 192) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, N, D)
        return self.proj(x).flatten(2).transpose(1, 2)


class TransformerBlock(nn.Module):
    """Standard ViT encoder block with pre-norm."""

    def __init__(self, embed_dim: int = 192, num_heads: int = 3, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        x = x + self.attn(normed, normed, normed, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class BDTrackBackbone(nn.Module):
    """Single-stream ViT backbone (DeiT-Tiny configuration by default).

    Parameters match paper Section 4.1:
    - template_size=128, search_size=256, patch_size=16
    - DeiT-Tiny: embed_dim=192, depth=12, num_heads=3
    """

    def __init__(
        self,
        template_size: int = 128,
        search_size: int = 256,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.template_size = template_size
        self.search_size = search_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth

        self.n_template = (template_size // patch_size) ** 2  # 64
        self.n_search = (search_size // patch_size) ** 2  # 256
        self.n_tokens = self.n_template + self.n_search  # 320

        self.patch_embed = PatchEmbedding(patch_size, in_channels, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_tokens, embed_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

        self._init_pos_embed()

    def _init_pos_embed(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    @property
    def search_token_range(self) -> tuple[int, int]:
        return (self.n_template, self.n_tokens)

    @property
    def template_token_range(self) -> tuple[int, int]:
        return (0, self.n_template)

    def forward(
        self, template: torch.Tensor, search: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass returning final tokens and per-layer search tokens.

        Returns:
            tokens: (B, N, D) final normalized token sequence
            layer_search_tokens: list of (B, n_search, D) tensors per layer
        """
        z = self.patch_embed(template)  # (B, n_template, D)
        x = self.patch_embed(search)  # (B, n_search, D)
        tokens = torch.cat([z, x], dim=1) + self.pos_embed

        layer_search_tokens: list[torch.Tensor] = []
        for block in self.blocks:
            tokens = block(tokens)
            # Normalize per-layer tokens for consistent DEEM confidence scoring
            layer_search_tokens.append(self.norm(tokens)[:, self.n_template :, :])

        tokens = self.norm(tokens)
        return tokens, layer_search_tokens
