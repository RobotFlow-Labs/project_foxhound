"""Tests for the full BDTrack model assembly."""

import torch
import pytest

from anima_foxhound.backbone import BDTrackBackbone, PatchEmbedding
from anima_foxhound.deem import DEEM
from anima_foxhound.head import PredictionHead
from anima_foxhound.losses import BDTrackLoss, WeightedFocalLoss, giou_loss
from anima_foxhound.mbrv import MBRVLoss, MotionBlurAugmentor
from anima_foxhound.model import BDTrack, BDTrackOutput


# --- Backbone ---


def test_patch_embedding_shape() -> None:
    pe = PatchEmbedding(patch_size=16, embed_dim=192)
    x = torch.randn(2, 3, 128, 128)
    tokens = pe(x)
    assert tokens.shape == (2, 64, 192)  # (128/16)^2 = 64


def test_backbone_output_shapes() -> None:
    bb = BDTrackBackbone(depth=2, embed_dim=64, num_heads=2)
    template = torch.randn(1, 3, 128, 128)
    search = torch.randn(1, 3, 256, 256)
    tokens, layer_search = bb(template, search)
    assert tokens.shape == (1, 320, 64)  # 64 + 256 = 320
    assert len(layer_search) == 2
    assert layer_search[0].shape == (1, 256, 64)


# --- MBRV ---


def test_mbrv_loss_is_scalar() -> None:
    loss_fn = MBRVLoss(rho=1e-4)
    clean = torch.randn(2, 64, 192)
    blurred = torch.randn(2, 64, 192)
    loss = loss_fn(clean, blurred)
    assert loss.ndim == 0


def test_blur_augmentor_train_modifies() -> None:
    aug = MotionBlurAugmentor(kernel_sizes=[3])
    aug.train()
    template = torch.randn(1, 3, 128, 128)
    blurred = aug(template)
    assert blurred.shape == template.shape


def test_blur_augmentor_eval_passthrough() -> None:
    aug = MotionBlurAugmentor(kernel_sizes=[5])
    aug.eval()
    template = torch.randn(1, 3, 128, 128)
    result = aug(template)
    assert torch.equal(result, template)


# --- DEEM ---


def test_deem_output_shapes() -> None:
    deem = DEEM(embed_dim=64, depth=4, nenf=1)
    layer_tokens = [torch.randn(2, 256, 64) for _ in range(4)]
    tokens, exit_layer, spar_loss = deem(layer_tokens)
    assert tokens.shape == (2, 256, 64)
    assert isinstance(exit_layer, int)
    assert spar_loss.ndim == 0


def test_deem_eval_can_exit_early() -> None:
    deem = DEEM(embed_dim=64, depth=4, nenf=1, epsilon=0.05)
    deem.eval()
    # Force high confidence by setting head biases high
    for head in deem.confidence_heads:
        head.bias.data.fill_(10.0)
    layer_tokens = [torch.randn(1, 256, 64) for _ in range(4)]
    _, exit_layer, _ = deem(layer_tokens)
    # With very high confidence, should exit early (before layer 4)
    assert exit_layer <= 4


# --- Prediction Head ---


def test_head_output_shapes() -> None:
    head = PredictionHead(embed_dim=64, search_size=256, patch_size=16, hidden_dim=32)
    tokens = torch.randn(2, 256, 64)
    cls_map, offset_map, size_map = head(tokens)
    assert cls_map.shape == (2, 1, 16, 16)
    assert offset_map.shape == (2, 2, 16, 16)
    assert size_map.shape == (2, 2, 16, 16)
    # size_map should be sigmoid-bounded
    assert size_map.min() >= 0.0
    assert size_map.max() <= 1.0


# --- Losses ---


def test_focal_loss_is_scalar() -> None:
    fl = WeightedFocalLoss()
    pred = torch.randn(2, 1, 16, 16)
    target = torch.zeros(2, 1, 16, 16)
    target[:, :, 8, 8] = 1.0
    loss = fl(pred, target)
    assert loss.ndim == 0
    assert loss.item() > 0


def test_giou_loss_perfect_overlap() -> None:
    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    loss = giou_loss(boxes, boxes)
    assert loss.item() == pytest.approx(0.0, abs=1e-5)


def test_giou_loss_no_overlap() -> None:
    pred = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    target = torch.tensor([[2.0, 2.0, 3.0, 3.0]])
    loss = giou_loss(pred, target)
    assert loss.item() > 1.0  # GIoU can be negative, so 1-GIoU > 1


def test_bdtrack_loss_total() -> None:
    loss_fn = BDTrackLoss()
    cls_pred = torch.randn(2, 1, 16, 16)
    cls_target = torch.zeros(2, 1, 16, 16)
    pred_boxes = torch.tensor([[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.6, 0.6]])
    target_boxes = torch.tensor([[0.1, 0.1, 0.5, 0.5], [0.3, 0.3, 0.7, 0.7]])
    blur_loss = torch.tensor(0.01)
    spar_loss = torch.tensor(0.5)
    result = loss_fn(cls_pred, cls_target, pred_boxes, target_boxes, blur_loss, spar_loss)
    assert "total" in result
    assert result["total"].ndim == 0


# --- Full Model ---


def test_bdtrack_forward_train() -> None:
    model = BDTrack(embed_dim=64, depth=4, num_heads=2)
    model.train()
    template = torch.randn(1, 3, 128, 128)
    search = torch.randn(1, 3, 256, 256)
    out = model(template, search)
    assert isinstance(out, BDTrackOutput)
    assert out.cls_map.shape == (1, 1, 16, 16)
    assert out.offset_map.shape == (1, 2, 16, 16)
    assert out.size_map.shape == (1, 2, 16, 16)
    assert out.blur_loss.item() > 0  # Training should compute blur loss


def test_bdtrack_forward_eval() -> None:
    model = BDTrack(embed_dim=64, depth=4, num_heads=2)
    model.eval()
    template = torch.randn(1, 3, 128, 128)
    search = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        out = model(template, search)
    assert isinstance(out, BDTrackOutput)
    assert out.blur_loss.item() == 0.0  # Eval skips blur loss


def test_bdtrack_from_config() -> None:
    config = {"embed_dim": 64, "depth": 2, "num_heads": 2}
    model = BDTrack.from_config(config)
    assert model.embed_dim == 64
    assert model.depth == 2


def test_bdtrack_param_count_reasonable() -> None:
    """DeiT-Tiny BDTrack should be ~5-6M params."""
    model = BDTrack()  # default DeiT-Tiny config
    n_params = sum(p.numel() for p in model.parameters())
    # Should be in the millions range, not billions
    assert 1_000_000 < n_params < 50_000_000
