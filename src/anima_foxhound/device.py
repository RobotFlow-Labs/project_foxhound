"""Backend detection helpers for MLX, CUDA, and CPU."""

from __future__ import annotations

import importlib.util
import os
from typing import Any

BACKEND_ENV_VAR = "ANIMA_BACKEND"
VALID_BACKENDS = {"auto", "mlx", "cuda", "cpu"}


def _module_exists(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def mlx_available() -> bool:
    return _module_exists("mlx.core")


def cuda_available() -> bool:
    if not _module_exists("torch"):
        return False
    import torch

    return bool(torch.cuda.is_available())


def resolve_backend(requested: str | None = None) -> str:
    backend = (requested or os.environ.get(BACKEND_ENV_VAR, "auto")).lower()
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend '{backend}'. Expected one of {sorted(VALID_BACKENDS)}")

    if backend == "auto":
        if mlx_available():
            return "mlx"
        if cuda_available():
            return "cuda"
        return "cpu"

    if backend == "mlx" and not mlx_available():
        return "cpu"
    if backend == "cuda" and not cuda_available():
        return "cpu"
    return backend


def get_backend(requested: str | None = None) -> str:
    return resolve_backend(requested=requested)


def get_device(requested: str | None = None) -> Any:
    backend = resolve_backend(requested=requested)
    if backend == "mlx":
        return "mlx"

    import torch

    return torch.device("cuda" if backend == "cuda" else "cpu")


def get_backend_summary(requested: str | None = None) -> dict[str, Any]:
    chosen = (requested or os.environ.get(BACKEND_ENV_VAR, "auto")).lower()
    resolved = resolve_backend(chosen)
    warnings: list[str] = []
    if chosen in {"mlx", "cuda"} and chosen != resolved:
        warnings.append(f"Requested backend '{chosen}' is unavailable; falling back to '{resolved}'.")

    return {
        "requested": chosen,
        "resolved": resolved,
        "available": {
            "mlx": mlx_available(),
            "cuda": cuda_available(),
            "cpu": True,
        },
        "warnings": warnings,
    }
