"""BDTrack training loop — Paper Section 4.1.

Training recipe follows Aba-ViTrack conventions with BDTrack-specific
additions (MBRV blur loss, DEEM sparsity loss).

Mandatory rules:
- All checkpoints saved to /mnt/artifacts-datai/checkpoints/project_foxhound/
- bf16 mixed precision on CUDA
- Cosine annealing with 5% linear warmup
- Early stopping patience=10
- Keep only last 2 best checkpoints
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Subset

from .config import FoxhoundSettings, load_settings
from .data import SyntheticTrackingDataset, TrackingPairDataset, build_split_indices
from .device import resolve_backend
from .losses import BDTrackLoss
from .model import BDTrack

PROJECT = "project_foxhound"
ARTIFACTS = "/mnt/artifacts-datai"
CHECKPOINT_DIR = f"{ARTIFACTS}/checkpoints/{PROJECT}"
LOG_DIR = f"{ARTIFACTS}/logs/{PROJECT}"
TB_DIR = f"{ARTIFACTS}/tensorboard/{PROJECT}"

logger = logging.getLogger(__name__)


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss: float | None = None

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


class CheckpointManager:
    """Keep only the last N best checkpoints."""

    def __init__(self, save_dir: str, keep: int = 2) -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep
        self.saved: list[tuple[float, Path]] = []

    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        val_loss: float,
        config: dict,
    ) -> Path:
        name = f"{PROJECT}_cuda_v1_epoch{epoch}_val{val_loss:.4f}.pth"
        path = self.save_dir / name
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "config": config,
            },
            path,
        )
        self.saved.append((val_loss, path))
        self.saved.sort(key=lambda x: x[0])

        # Remove old checkpoints
        while len(self.saved) > self.keep:
            _, old_path = self.saved.pop()
            if old_path.exists():
                old_path.unlink()

        return path


def build_optimizer(model: nn.Module, lr: float, weight_decay: float = 0.05) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def build_scheduler(
    optimizer: torch.optim.Optimizer, num_epochs: int, warmup_fraction: float = 0.05
) -> SequentialLR:
    warmup_epochs = max(1, int(num_epochs * warmup_fraction))
    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=num_epochs - warmup_epochs, eta_min=1e-6)
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])


def train_one_epoch(
    model: BDTrack,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: BDTrackLoss,
    device: torch.device,
    scaler: GradScaler | None = None,
    use_amp: bool = False,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        template = batch["template"].to(device)
        search = batch["search"].to(device)
        target_box = batch["target_box"].to(device)
        cls_label = batch["cls_label"].to(device)

        optimizer.zero_grad()

        with autocast(device_type="cuda", enabled=use_amp):
            out = model(template, search)
            # Convert size/offset maps to box predictions for loss
            B = template.shape[0]
            pred_boxes = _maps_to_boxes(out.cls_map, out.offset_map, out.size_map)

            losses = loss_fn(
                out.cls_map,
                cls_label,
                pred_boxes,
                target_box,
                out.blur_loss,
                out.sparsity_loss,
            )

        if scaler is not None:
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            losses["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += losses["total"].item()
        n_batches += 1

    return {"train_loss": total_loss / max(n_batches, 1)}


def _maps_to_boxes(
    cls_map: torch.Tensor, offset_map: torch.Tensor, size_map: torch.Tensor
) -> torch.Tensor:
    """Convert prediction maps to [x1, y1, x2, y2] boxes.

    Uses soft-argmax (spatial expectation) to preserve gradient flow
    through offset and size regression branches.
    """
    B, _, H, W = cls_map.shape
    device = cls_map.device

    # Soft-argmax: spatial expectation over classification logits
    flat_cls = cls_map.view(B, -1)
    weights = torch.softmax(flat_cls, dim=1)  # (B, H*W)

    # Build coordinate grids
    y_coords = torch.arange(H, device=device, dtype=torch.float32) / H
    x_coords = torch.arange(W, device=device, dtype=torch.float32) / W
    grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing="ij")
    flat_x = grid_x.reshape(-1).unsqueeze(0)  # (1, H*W)
    flat_y = grid_y.reshape(-1).unsqueeze(0)

    # Weighted spatial expectation (differentiable)
    peak_x = (weights * flat_x).sum(dim=1)  # (B,)
    peak_y = (weights * flat_y).sum(dim=1)

    # Weighted offset and size extraction
    offset = offset_map.view(B, 2, -1)  # (B, 2, H*W)
    size = size_map.view(B, 2, -1)

    ox = (weights * offset[:, 0, :]).sum(dim=1) / W
    oy = (weights * offset[:, 1, :]).sum(dim=1) / H
    sw = (weights * size[:, 0, :]).sum(dim=1)
    sh = (weights * size[:, 1, :]).sum(dim=1)

    cx = peak_x + ox
    cy = peak_y + oy
    x1 = cx - sw / 2
    y1 = cy - sh / 2
    x2 = cx + sw / 2
    y2 = cy + sh / 2

    return torch.stack([x1, y1, x2, y2], dim=1)


@torch.no_grad()
def validate(
    model: BDTrack, loader: DataLoader, loss_fn: BDTrackLoss, device: torch.device
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        template = batch["template"].to(device)
        search = batch["search"].to(device)
        target_box = batch["target_box"].to(device)
        cls_label = batch["cls_label"].to(device)

        out = model(template, search)
        pred_boxes = _maps_to_boxes(out.cls_map, out.offset_map, out.size_map)
        losses = loss_fn(
            out.cls_map,
            cls_label,
            pred_boxes,
            target_box,
            out.blur_loss,
            out.sparsity_loss,
        )
        total_loss += losses["total"].item()
        n_batches += 1

    return {"val_loss": total_loss / max(n_batches, 1)}


def train(
    config_path: str | None = None,
    max_epochs: int | None = None,
    max_steps: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    resume: str | None = None,
    synthetic: bool = False,
    gpu_id: int = 0,
) -> None:
    """Main training entry point."""
    settings = load_settings(config_path)
    backend = resolve_backend(settings.compute.backend)
    device = torch.device(f"cuda:{gpu_id}" if backend == "cuda" else "cpu")
    use_amp = backend == "cuda"

    # Defaults from Aba-ViTrack recipe
    _lr = lr or 4e-5
    _batch_size = batch_size or (settings.compute.batch_size_cuda if backend == "cuda" else 4)
    _epochs = max_epochs or 300

    logger.info(f"Backend: {backend}, Device: {device}, AMP: {use_amp}")
    logger.info(f"LR: {_lr}, Batch: {_batch_size}, Epochs: {_epochs}")

    # --- Model ---
    model = BDTrack(
        template_size=settings.tracking.template_size,
        search_size=settings.tracking.search_size,
        patch_size=settings.tracking.patch_size,
        epsilon=settings.deem.epsilon,
        nenf=settings.deem.nenf,
        tau=settings.deem.tau,
        rho=settings.losses.rho,
    ).to(device)

    # --- Data ---
    if synthetic:
        full_dataset = SyntheticTrackingDataset(
            num_samples=1000,
            template_size=settings.tracking.template_size,
            search_size=settings.tracking.search_size,
        )
    else:
        ann_path = Path("data/annotations/train.json")
        full_dataset = TrackingPairDataset(
            annotation_file=ann_path,
            template_size=settings.tracking.template_size,
            search_size=settings.tracking.search_size,
        )

    splits = build_split_indices(len(full_dataset))
    train_ds = Subset(full_dataset, splits["train"])
    val_ds = Subset(full_dataset, splits["val"])

    train_loader = DataLoader(train_ds, batch_size=_batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=_batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # --- Optimizer + Scheduler ---
    optimizer = build_optimizer(model, _lr)
    scheduler = build_scheduler(optimizer, _epochs)
    loss_fn = BDTrackLoss(
        eta_iou=settings.losses.eta_iou,
        eta_l1=settings.losses.eta_l1,
        rho=settings.losses.rho,
        gamma=settings.deem.lambda_weight * 1000.0,
    )
    scaler = GradScaler() if use_amp else None

    # --- Resume ---
    start_epoch = 0
    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        logger.info(f"Resumed from epoch {start_epoch}")

    # --- Dirs ---
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(TB_DIR, exist_ok=True)

    ckpt_mgr = CheckpointManager(CHECKPOINT_DIR, keep=2)
    early_stop = EarlyStopping(patience=10, min_delta=1e-4)
    history: list[dict[str, float]] = []

    # --- Training Loop ---
    for epoch in range(start_epoch, _epochs):
        t0 = time.time()
        train_metrics = train_one_epoch(model, train_loader, optimizer, loss_fn, device, scaler, use_amp)
        val_metrics = validate(model, val_loader, loss_fn, device)
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        record = {
            "epoch": epoch,
            **train_metrics,
            **val_metrics,
            "lr": current_lr,
            "elapsed_s": elapsed,
        }
        history.append(record)
        logger.info(
            f"[Epoch {epoch + 1}/{_epochs}] "
            f"train_loss={train_metrics['train_loss']:.4f} "
            f"val_loss={val_metrics['val_loss']:.4f} "
            f"lr={current_lr:.2e} ({elapsed:.1f}s)"
        )

        # Save checkpoint
        ckpt_mgr.save(model, optimizer, epoch, val_metrics["val_loss"], settings.model_dump())

        # Early stopping
        if early_stop(val_metrics["val_loss"]):
            logger.info(f"Early stopping at epoch {epoch + 1}")
            break

        if max_steps is not None and (epoch + 1) >= max_steps:
            logger.info(f"Reached max_steps={max_steps}")
            break

    # Save training history
    history_path = Path(LOG_DIR) / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Training history saved to {history_path}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="BDTrack Training")
    parser.add_argument("--config", default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data for pipeline validation")
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()

    train(
        config_path=args.config,
        max_epochs=args.max_epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        resume=args.resume,
        synthetic=args.synthetic,
        gpu_id=args.gpu_id,
    )


if __name__ == "__main__":
    main()
