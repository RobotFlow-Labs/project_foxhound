"""Tests for data loading pipeline."""

import torch

from anima_foxhound.data import SyntheticTrackingDataset, build_split_indices


def test_synthetic_dataset_shapes() -> None:
    ds = SyntheticTrackingDataset(num_samples=10)
    sample = ds[0]
    assert sample["template"].shape == (3, 128, 128)
    assert sample["search"].shape == (3, 256, 256)
    assert sample["target_box"].shape == (4,)
    assert sample["cls_label"].shape == (1, 16, 16)


def test_synthetic_dataset_length() -> None:
    ds = SyntheticTrackingDataset(num_samples=50)
    assert len(ds) == 50


def test_split_indices_coverage() -> None:
    splits = build_split_indices(100, train_ratio=0.9, val_ratio=0.05, seed=42)
    all_indices = splits["train"] + splits["val"] + splits["test"]
    assert len(all_indices) == 100
    assert len(set(all_indices)) == 100  # No duplicates


def test_split_indices_reproducible() -> None:
    s1 = build_split_indices(100, seed=42)
    s2 = build_split_indices(100, seed=42)
    assert s1["train"] == s2["train"]


def test_dataloader_batch() -> None:
    ds = SyntheticTrackingDataset(num_samples=8)
    loader = torch.utils.data.DataLoader(ds, batch_size=4)
    batch = next(iter(loader))
    assert batch["template"].shape == (4, 3, 128, 128)
    assert batch["search"].shape == (4, 3, 256, 256)
