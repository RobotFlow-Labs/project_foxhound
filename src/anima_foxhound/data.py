"""UAV tracking dataset loaders for BDTrack training.

Supports UAV123, VisDrone2018, UAVDT, and the internal MegaUAV-1.8M dataset.
Each sample is a (template, search, target_box) triplet.
"""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import FoxhoundSettings

logger = logging.getLogger(__name__)


def _crop_patch(image: np.ndarray, box: dict[str, float], output_size: int) -> np.ndarray:
    """Crop a square patch centred on the bounding box, then resize."""
    h, w = image.shape[:2]
    cx = box["x"] + box["w"] / 2.0
    cy = box["y"] + box["h"] / 2.0
    context = max(box["w"], box["h"]) * 2.0
    half = context / 2.0

    x1, y1 = int(max(cx - half, 0)), int(max(cy - half, 0))
    x2, y2 = int(min(cx + half, w)), int(min(cy + half, h))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        crop = image
    return cv2.resize(crop, (output_size, output_size))


def _normalise_box(box: dict[str, float], img_w: int, img_h: int) -> list[float]:
    """Normalise box to [0, 1] as [x1, y1, x2, y2]."""
    x1 = box["x"] / img_w
    y1 = box["y"] / img_h
    x2 = (box["x"] + box["w"]) / img_w
    y2 = (box["y"] + box["h"]) / img_h
    return [
        max(0.0, min(1.0, x1)),
        max(0.0, min(1.0, y1)),
        max(0.0, min(1.0, x2)),
        max(0.0, min(1.0, y2)),
    ]


class TrackingPairDataset(Dataset):
    """Generic tracking pair dataset.

    Expects an annotation file (JSON) with entries:
    [
      {
        "template_path": "path/to/template.jpg",
        "search_path": "path/to/search.jpg",
        "template_box": {"x": ..., "y": ..., "w": ..., "h": ...},
        "search_box": {"x": ..., "y": ..., "w": ..., "h": ...}
      },
      ...
    ]
    """

    def __init__(
        self,
        annotation_file: str | Path,
        template_size: int = 128,
        search_size: int = 256,
        augment: bool = True,
    ) -> None:
        self.template_size = template_size
        self.search_size = search_size
        self.augment = augment
        self.annotation_file = Path(annotation_file)

        if self.annotation_file.exists():
            with open(self.annotation_file) as f:
                self.samples: list[dict[str, Any]] = json.load(f)
        else:
            self.samples = []

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]

        template_img = cv2.imread(sample["template_path"])
        search_img = cv2.imread(sample["search_path"])

        if template_img is None or search_img is None:
            logger.warning(f"Failed to load images at index {idx}, using synthetic fallback")
            return self._synthetic_sample()

        template = _crop_patch(template_img, sample["template_box"], self.template_size)
        search = _crop_patch(search_img, sample["search_box"], self.search_size)

        sh, sw = search_img.shape[:2]
        search_box = dict(sample["search_box"])  # copy before mutation

        if self.augment:
            if random.random() > 0.5:
                template = np.fliplr(template).copy()
                search = np.fliplr(search).copy()
                # Flip box x-coordinate to match flipped image
                search_box["x"] = sw - search_box["x"] - search_box["w"]

        box = _normalise_box(search_box, sw, sh)

        # HWC -> CHW, uint8 -> float32
        template_t = torch.from_numpy(template).permute(2, 0, 1).float() / 255.0
        search_t = torch.from_numpy(search).permute(2, 0, 1).float() / 255.0
        box_t = torch.tensor(box, dtype=torch.float32)

        # Classification label: Gaussian on feature map
        cls_label = self._make_cls_label(box)

        return {
            "template": template_t,
            "search": search_t,
            "target_box": box_t,
            "cls_label": cls_label,
        }

    def _make_cls_label(self, box: list[float], feat_size: int = 16) -> torch.Tensor:
        """Create a Gaussian cls label centred on the target."""
        label = torch.zeros(1, feat_size, feat_size)
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        ix, iy = int(cx * feat_size), int(cy * feat_size)
        ix = max(0, min(feat_size - 1, ix))
        iy = max(0, min(feat_size - 1, iy))
        # Simple Gaussian spread
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                nx, ny = ix + dx, iy + dy
                if 0 <= nx < feat_size and 0 <= ny < feat_size:
                    dist = (dx * dx + dy * dy) / 2.0
                    label[0, ny, nx] = max(label[0, ny, nx], np.exp(-dist))
        return label

    def _synthetic_sample(self) -> dict[str, torch.Tensor]:
        """Generate a synthetic training sample for testing."""
        template = torch.randn(3, self.template_size, self.template_size)
        search = torch.randn(3, self.search_size, self.search_size)
        box = torch.tensor([0.3, 0.3, 0.7, 0.7])
        cls_label = torch.zeros(1, 16, 16)
        cls_label[0, 8, 8] = 1.0
        return {"template": template, "search": search, "target_box": box, "cls_label": cls_label}


class SyntheticTrackingDataset(Dataset):
    """Synthetic dataset for pipeline validation (no real data needed)."""

    def __init__(
        self,
        num_samples: int = 1000,
        template_size: int = 128,
        search_size: int = 256,
    ) -> None:
        self.num_samples = num_samples
        self.template_size = template_size
        self.search_size = search_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        template = torch.randn(3, self.template_size, self.template_size)
        search = torch.randn(3, self.search_size, self.search_size)
        # Random box
        cx, cy = random.uniform(0.3, 0.7), random.uniform(0.3, 0.7)
        w, h = random.uniform(0.1, 0.3), random.uniform(0.1, 0.3)
        box = torch.tensor([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

        cls_label = torch.zeros(1, 16, 16)
        ix = int(cx * 16)
        iy = int(cy * 16)
        ix = max(0, min(15, ix))
        iy = max(0, min(15, iy))
        cls_label[0, iy, ix] = 1.0

        return {"template": template, "search": search, "target_box": box, "cls_label": cls_label}


def build_split_indices(
    total: int, train_ratio: float = 0.9, val_ratio: float = 0.05, seed: int = 42
) -> dict[str, list[int]]:
    """Create reproducible train/val/test splits."""
    rng = random.Random(seed)
    indices = list(range(total))
    rng.shuffle(indices)
    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)
    return {
        "train": indices[:n_train],
        "val": indices[n_train : n_train + n_val],
        "test": indices[n_train + n_val :],
    }
