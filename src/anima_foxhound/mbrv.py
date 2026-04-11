"""Motion Blur Robust Representation (MBRV) — Paper Section 3.2.

The blur robustness loss L_br minimises the MSE between template token
features from a clean template and those from a motion-blurred variant.
This forces the backbone to produce blur-invariant representations.

Paper Eq. 3:  L_br = (1/N_z) * sum_i || f_z^i - f_z_blur^i ||^2
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MBRVLoss(nn.Module):
    """Compute blur robustness loss between clean and blurred template tokens.

    The loss is the mean squared error over template token features, scaled
    by ``rho`` (paper Eq. 7, default 1e-4).
    """

    def __init__(self, rho: float = 1e-4) -> None:
        super().__init__()
        self.rho = rho

    def forward(
        self,
        clean_template_tokens: torch.Tensor,
        blurred_template_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Compute L_br.

        Args:
            clean_template_tokens: (B, N_z, D) features from clean template
            blurred_template_tokens: (B, N_z, D) features from blurred template

        Returns:
            Scalar loss = rho * MSE(clean, blurred)
        """
        return self.rho * F.mse_loss(clean_template_tokens, blurred_template_tokens)


class MotionBlurAugmentor(nn.Module):
    """Differentiable motion blur simulation applied to template images.

    Uses a fixed set of linear motion kernels at random angles during training.
    At eval time, returns the input unchanged.
    """

    def __init__(self, kernel_sizes: list[int] | None = None) -> None:
        super().__init__()
        self.kernel_sizes = kernel_sizes or [3, 5, 7]

    def _build_kernel(self, size: int, angle_rad: float, device: torch.device) -> torch.Tensor:
        kernel = torch.zeros(size, size, device=device)
        kernel[size // 2, :] = 1.0
        angle_t = torch.tensor(angle_rad, device=device)
        cos_a, sin_a = torch.cos(angle_t), torch.sin(angle_t)
        # Build rotation via grid_sample for differentiability
        theta = torch.zeros(1, 2, 3, device=device, dtype=torch.float32)
        theta[0, 0, 0] = cos_a
        theta[0, 0, 1] = -sin_a
        theta[0, 1, 0] = sin_a
        theta[0, 1, 1] = cos_a
        grid = F.affine_grid(theta, (1, 1, size, size), align_corners=False)
        rotated = F.grid_sample(
            kernel.unsqueeze(0).unsqueeze(0), grid, align_corners=False, mode="bilinear"
        )
        rotated = rotated.squeeze()
        total = rotated.sum().clamp(min=1e-8)
        return rotated / total

    def forward(self, template: torch.Tensor) -> torch.Tensor:
        """Apply random motion blur during training.

        Args:
            template: (B, C, H, W)

        Returns:
            Blurred template (B, C, H, W) during training, unchanged at eval.
        """
        if not self.training:
            return template

        B, C, H, W = template.shape
        device = template.device
        # Random kernel size per batch
        k_idx = torch.randint(0, len(self.kernel_sizes), (1,)).item()
        k_size = self.kernel_sizes[k_idx]
        angle = torch.rand(1, device=device) * 3.14159  # 0 to pi
        kernel = self._build_kernel(k_size, angle.item(), device)

        # Apply as depthwise conv
        kernel_4d = kernel.unsqueeze(0).unsqueeze(0).expand(C, 1, k_size, k_size)
        pad = k_size // 2
        return F.conv2d(template, kernel_4d, padding=pad, groups=C)
