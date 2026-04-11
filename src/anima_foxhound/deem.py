"""Dynamic Early Exit Module (DEEM) — Paper Section 3.3.

DEEM performs cumulative scoring over transformer layers and triggers an
early exit when the accumulated confidence exceeds ``1 - epsilon``.

The first ``nenf`` layers are never-exit-from layers (always executed).
After that, each layer's confidence score is accumulated.  When the
cumulative score exceeds the threshold, the tracker uses the current
layer's search tokens for prediction instead of running all remaining layers.

Sparsity loss L_spar (Eq. 6) encourages early exiting by penalising
the number of layers actually executed.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DEEM(nn.Module):
    """Dynamic Early Exit Module.

    Args:
        embed_dim: Token embedding dimension.
        depth: Total number of transformer layers.
        epsilon: Exit threshold margin (paper default 0.05).
        nenf: Number of never-exit-from layers (paper default 3).
        tau: Temperature for confidence scoring.
    """

    def __init__(
        self,
        embed_dim: int = 192,
        depth: int = 12,
        epsilon: float = 0.05,
        nenf: int = 3,
        tau: float = 0.8,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.epsilon = epsilon
        self.nenf = nenf
        self.tau = tau
        self.threshold = 1.0 - epsilon

        # Per-layer confidence scorer (lightweight linear head)
        self.confidence_heads = nn.ModuleList(
            [nn.Linear(embed_dim, 1) for _ in range(depth)]
        )

    def compute_layer_confidence(
        self, search_tokens: torch.Tensor, layer_idx: int
    ) -> torch.Tensor:
        """Score confidence for a given layer's search tokens.

        Args:
            search_tokens: (B, N_s, D)
            layer_idx: 0-indexed layer number

        Returns:
            confidence: (B,) scalar per sample
        """
        pooled = search_tokens.mean(dim=1)  # (B, D)
        logit = self.confidence_heads[layer_idx](pooled).squeeze(-1)  # (B,)
        return torch.sigmoid(logit / self.tau)

    def forward(
        self, layer_search_tokens: list[torch.Tensor]
    ) -> tuple[torch.Tensor, int, torch.Tensor]:
        """Determine which layer to exit from.

        Args:
            layer_search_tokens: List of (B, N_s, D) from each transformer layer.

        Returns:
            selected_tokens: (B, N_s, D) search tokens at exit layer
            exit_layer: 1-indexed layer where exit triggered (or depth if no exit)
            sparsity_loss: L_spar scalar for training
        """
        B = layer_search_tokens[0].shape[0]
        device = layer_search_tokens[0].device
        cumulative = torch.zeros(B, device=device)
        exit_layer = self.depth
        selected_tokens = layer_search_tokens[-1].clone()

        confidences: list[torch.Tensor] = []
        exited = torch.zeros(B, dtype=torch.bool, device=device)

        for i, tokens in enumerate(layer_search_tokens):
            conf = self.compute_layer_confidence(tokens, i)
            confidences.append(conf)

            if i < self.nenf:
                continue

            cumulative = cumulative + conf
            # During inference, per-sample exit with correct token selection
            if not self.training:
                newly_exited = (~exited) & (cumulative >= self.threshold)
                if newly_exited.any():
                    selected_tokens[newly_exited] = tokens[newly_exited]
                    if not exited.any():
                        exit_layer = i + 1  # report first exit layer
                    exited = exited | newly_exited
                    if exited.all():
                        break

        # Fill non-exited samples with last layer tokens
        if not self.training and not exited.all():
            selected_tokens[~exited] = layer_search_tokens[-1][~exited]

        # During training, always use last layer but compute sparsity loss
        if self.training:
            selected_tokens = layer_search_tokens[-1]
            exit_layer = self.depth

        # L_spar: penalise late exiting (Eq. 6)
        # Approximate as mean fraction of layers used
        all_confs = torch.stack(confidences, dim=1)  # (B, depth)
        sparsity_loss = (1.0 - all_confs[:, self.nenf :].mean(dim=1)).mean()

        return selected_tokens, exit_layer, sparsity_loss
