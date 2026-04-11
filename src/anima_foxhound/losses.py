"""BDTrack loss functions — Paper Section 3.4, Eq. 7.

Total loss:
    L = L_cls + eta_iou * L_iou + eta_l1 * L_l1 + rho * L_br + gamma * L_spar

Where:
- L_cls:  weighted focal loss for classification
- L_iou:  GIoU loss for box regression
- L_l1:   L1 loss for box regression
- L_br:   blur robustness loss (MBRV, handled in mbrv.py)
- L_spar: sparsity loss (DEEM, handled in deem.py)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedFocalLoss(nn.Module):
    """Focal loss with sample weighting for classification (Paper Section 3.4)."""

    def __init__(self, alpha: float = 0.25, gamma_focal: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma_focal = gamma_focal

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            pred: (B, 1, H, W) logits
            target: (B, 1, H, W) binary labels
        """
        prob = torch.sigmoid(pred)
        ce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        pt = torch.where(target == 1, prob, 1.0 - prob)
        focal_weight = self.alpha * (1.0 - pt) ** self.gamma_focal
        return (focal_weight * ce).mean()


def giou_loss(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    """Generalized IoU loss for bounding box regression.

    Args:
        pred_boxes: (B, 4) as [x1, y1, x2, y2]
        target_boxes: (B, 4) as [x1, y1, x2, y2]

    Returns:
        Scalar GIoU loss (1 - GIoU).
    """
    px1, py1, px2, py2 = pred_boxes.unbind(-1)
    tx1, ty1, tx2, ty2 = target_boxes.unbind(-1)

    inter_x1 = torch.max(px1, tx1)
    inter_y1 = torch.max(py1, ty1)
    inter_x2 = torch.min(px2, tx2)
    inter_y2 = torch.min(py2, ty2)

    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    pred_area = (px2 - px1).clamp(min=0) * (py2 - py1).clamp(min=0)
    target_area = (tx2 - tx1).clamp(min=0) * (ty2 - ty1).clamp(min=0)
    union_area = pred_area + target_area - inter_area + 1e-7

    iou = inter_area / union_area

    enclosing_x1 = torch.min(px1, tx1)
    enclosing_y1 = torch.min(py1, ty1)
    enclosing_x2 = torch.max(px2, tx2)
    enclosing_y2 = torch.max(py2, ty2)
    enclosing_area = (enclosing_x2 - enclosing_x1).clamp(min=0) * (
        enclosing_y2 - enclosing_y1
    ).clamp(min=0) + 1e-7

    giou = iou - (enclosing_area - union_area) / enclosing_area
    return (1.0 - giou).mean()


class BDTrackLoss(nn.Module):
    """Combined BDTrack loss (Eq. 7).

    L = L_cls + eta_iou * L_iou + eta_l1 * L_l1 + rho * L_br + gamma * L_spar
    """

    def __init__(
        self,
        eta_iou: float = 2.0,
        eta_l1: float = 5.0,
        rho: float = 1e-4,
        gamma: float = 1000.0,
    ) -> None:
        super().__init__()
        self.eta_iou = eta_iou
        self.eta_l1 = eta_l1
        self.rho = rho
        self.gamma = gamma
        self.focal = WeightedFocalLoss()

    def forward(
        self,
        cls_pred: torch.Tensor,
        cls_target: torch.Tensor,
        pred_boxes: torch.Tensor,
        target_boxes: torch.Tensor,
        blur_loss: torch.Tensor,
        sparsity_loss: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute total BDTrack loss.

        Returns:
            Dict with 'total', 'cls', 'iou', 'l1', 'blur', 'sparsity' keys.
        """
        l_cls = self.focal(cls_pred, cls_target)
        l_iou = giou_loss(pred_boxes, target_boxes)
        l_l1 = F.l1_loss(pred_boxes, target_boxes)

        total = (
            l_cls
            + self.eta_iou * l_iou
            + self.eta_l1 * l_l1
            + self.rho * blur_loss
            + self.gamma * sparsity_loss
        )

        return {
            "total": total,
            "cls": l_cls,
            "iou": l_iou,
            "l1": l_l1,
            "blur": blur_loss,
            "sparsity": sparsity_loss,
        }
