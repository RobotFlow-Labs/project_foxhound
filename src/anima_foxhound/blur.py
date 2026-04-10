"""Motion blur helpers used by the FOXHOUND bootstrap path."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def build_linear_motion_kernel(kernel_size: int, angle_deg: float) -> np.ndarray:
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")

    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0

    center = (kernel_size - 1) / 2.0
    rotation = cv2.getRotationMatrix2D((center, center), angle_deg, 1.0)
    rotated = cv2.warpAffine(kernel, rotation, (kernel_size, kernel_size))

    total = float(rotated.sum())
    if total <= 0.0:
        raise ValueError("motion blur kernel collapsed to zero")
    return rotated / total


def simulate_linear_motion_blur(image: np.ndarray, kernel_size: int, angle_deg: float) -> np.ndarray:
    kernel = build_linear_motion_kernel(kernel_size=kernel_size, angle_deg=angle_deg)
    return cv2.filter2D(image, ddepth=-1, kernel=kernel)


def generate_motion_blur_variants(image: np.ndarray, kernel_sizes: Iterable[int], angle_deg: float) -> list[np.ndarray]:
    return [simulate_linear_motion_blur(image, kernel_size=size, angle_deg=angle_deg) for size in kernel_sizes]
