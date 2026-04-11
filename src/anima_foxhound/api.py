"""FastAPI serving layer for FOXHOUND BDTrack — PRD-05.

Endpoints:
- GET  /health  — backend and asset readiness
- GET  /ready   — model loaded check
- POST /predict — run tracker on template+search pair
"""

from __future__ import annotations

import io
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from .config import load_settings
from .device import get_backend_summary, resolve_backend
from .model import BDTrack

logger = logging.getLogger(__name__)

_state: dict[str, Any] = {}


class HealthResponse(BaseModel):
    status: str
    backend: str
    model_loaded: bool
    device: str


class ReadyResponse(BaseModel):
    ready: bool
    model_params: int
    backend: str


class PredictResponse(BaseModel):
    cls_score: float
    bbox: list[float]  # [x1, y1, x2, y2]
    exit_layer: int
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    config_path = os.environ.get("FOXHOUND_CONFIG", None)
    checkpoint = os.environ.get("FOXHOUND_CHECKPOINT", None)
    settings = load_settings(config_path)
    backend = resolve_backend(settings.compute.backend)
    device = torch.device("cuda" if backend == "cuda" else "cpu")

    model = BDTrack(
        template_size=settings.tracking.template_size,
        search_size=settings.tracking.search_size,
        patch_size=settings.tracking.patch_size,
    )

    if checkpoint and os.path.exists(checkpoint):
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info(f"Loaded checkpoint: {checkpoint}")

    model.to(device).eval()

    _state["model"] = model
    _state["device"] = device
    _state["backend"] = backend
    _state["settings"] = settings
    logger.info(f"FOXHOUND serving on {backend} ({device})")
    yield
    _state.clear()


app = FastAPI(
    title="FOXHOUND BDTrack Tracker",
    description="UAV tracking with blur-robust dynamic ViT",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok" if "model" in _state else "not_ready",
        backend=_state.get("backend", "unknown"),
        model_loaded="model" in _state,
        device=str(_state.get("device", "unknown")),
    )


@app.get("/ready", response_model=ReadyResponse)
async def ready():
    model = _state.get("model")
    if model is None:
        return ReadyResponse(ready=False, model_params=0, backend="unknown")
    n_params = sum(p.numel() for p in model.parameters())
    return ReadyResponse(
        ready=True,
        model_params=n_params,
        backend=_state.get("backend", "unknown"),
    )


def _load_image_tensor(data: bytes, size: int) -> torch.Tensor:
    """Decode an uploaded image to a normalised tensor."""
    import cv2
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    img = cv2.resize(img, (size, size))
    tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    return tensor.unsqueeze(0)


@app.post("/predict", response_model=PredictResponse)
async def predict(
    template: UploadFile = File(...),
    search: UploadFile = File(...),
):
    model: BDTrack | None = _state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    device = _state["device"]
    settings = _state["settings"]

    template_data = await template.read()
    search_data = await search.read()

    template_t = _load_image_tensor(template_data, settings.tracking.template_size).to(device)
    search_t = _load_image_tensor(search_data, settings.tracking.search_size).to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(template_t, search_t)
    latency = (time.perf_counter() - t0) * 1000

    # Extract prediction from maps
    cls_score = torch.sigmoid(out.cls_map).max().item()
    B, _, H, W = out.cls_map.shape
    flat = out.cls_map.view(B, -1)
    peak = flat.argmax(dim=1)
    py, px = (peak // W).float() / H, (peak % W).float() / W

    sw = out.size_map[0, 0].view(-1)[peak].item()
    sh = out.size_map[0, 1].view(-1)[peak].item()
    cx, cy = px.item(), py.item()
    bbox = [cx - sw / 2, cy - sh / 2, cx + sw / 2, cy + sh / 2]

    return PredictResponse(
        cls_score=cls_score,
        bbox=bbox,
        exit_layer=out.exit_layer,
        latency_ms=round(latency, 2),
    )
