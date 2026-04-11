"""Model export pipeline — PRD-07.

Export chain: pth -> safetensors -> ONNX -> TensorRT FP16 -> TensorRT FP32

All exports go to /mnt/artifacts-datai/exports/project_foxhound/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import torch
import torch.nn as nn

from .model import BDTrack

PROJECT = "project_foxhound"
EXPORT_DIR = f"/mnt/artifacts-datai/exports/{PROJECT}"

logger = logging.getLogger(__name__)


def export_safetensors(model: nn.Module, output_dir: Path) -> Path:
    """Export model weights as safetensors."""
    try:
        from safetensors.torch import save_file
    except ImportError:
        logger.warning("safetensors not installed, skipping safetensors export")
        return output_dir / "model.safetensors"

    path = output_dir / "model.safetensors"
    save_file(model.state_dict(), str(path))
    logger.info(f"Saved safetensors: {path}")
    return path


def export_onnx(
    model: nn.Module,
    output_dir: Path,
    template_size: int = 128,
    search_size: int = 256,
    opset: int = 17,
) -> Path:
    """Export model to ONNX format."""
    path = output_dir / "model.onnx"
    model.eval()

    template = torch.randn(1, 3, template_size, template_size)
    search = torch.randn(1, 3, search_size, search_size)

    # Wrap to return only tensors (ONNX doesn't support dataclasses)
    class OnnxWrapper(nn.Module):
        def __init__(self, tracker: BDTrack) -> None:
            super().__init__()
            self.tracker = tracker

        def forward(self, template: torch.Tensor, search: torch.Tensor) -> tuple:
            out = self.tracker(template, search)
            return out.cls_map, out.offset_map, out.size_map

    wrapper = OnnxWrapper(model)
    wrapper.eval()

    torch.onnx.export(
        wrapper,
        (template, search),
        str(path),
        opset_version=opset,
        input_names=["template", "search"],
        output_names=["cls_map", "offset_map", "size_map"],
        dynamic_axes={
            "template": {0: "batch"},
            "search": {0: "batch"},
            "cls_map": {0: "batch"},
            "offset_map": {0: "batch"},
            "size_map": {0: "batch"},
        },
    )
    logger.info(f"Saved ONNX: {path}")
    return path


def export_tensorrt(onnx_path: Path, output_dir: Path, fp16: bool = True) -> Path | None:
    """Export ONNX to TensorRT engine."""
    try:
        import tensorrt as trt
    except ImportError:
        suffix = "fp16" if fp16 else "fp32"
        logger.warning(f"TensorRT not installed, skipping TRT {suffix} export")
        return None

    suffix = "fp16" if fp16 else "fp32"
    engine_path = output_dir / f"model_{suffix}.engine"

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, trt_logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error(f"TRT parse error: {parser.get_error(i)}")
            return None

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    engine = builder.build_serialized_network(network, config)
    if engine:
        with open(engine_path, "wb") as f:
            f.write(engine)
        logger.info(f"Saved TensorRT {suffix}: {engine_path}")
        return engine_path
    return None


def export_all(
    checkpoint_path: str | None = None,
    dry_run: bool = False,
    template_size: int = 128,
    search_size: int = 256,
) -> dict[str, str | None]:
    """Run full export chain: pth -> safetensors -> ONNX -> TRT FP16 -> TRT FP32."""
    output_dir = Path(EXPORT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model = BDTrack(template_size=template_size, search_size=search_size)
    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info(f"Loaded checkpoint: {checkpoint_path}")
    elif not dry_run:
        logger.warning("No checkpoint specified, exporting random weights")

    model.eval()
    results: dict[str, str | None] = {}

    # pth
    pth_path = output_dir / "model.pth"
    torch.save({"model_state_dict": model.state_dict()}, pth_path)
    results["pth"] = str(pth_path)
    logger.info(f"Saved pth: {pth_path}")

    # safetensors
    sf_path = export_safetensors(model, output_dir)
    results["safetensors"] = str(sf_path)

    # ONNX
    onnx_path = export_onnx(model, output_dir, template_size, search_size)
    results["onnx"] = str(onnx_path)

    # TensorRT
    if onnx_path.exists():
        trt_fp16 = export_tensorrt(onnx_path, output_dir, fp16=True)
        trt_fp32 = export_tensorrt(onnx_path, output_dir, fp16=False)
        results["trt_fp16"] = str(trt_fp16) if trt_fp16 else None
        results["trt_fp32"] = str(trt_fp32) if trt_fp32 else None
    else:
        results["trt_fp16"] = None
        results["trt_fp32"] = None

    # Manifest
    manifest = output_dir / "export_manifest.json"
    with open(manifest, "w") as f:
        json.dump(results, f, indent=2)

    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="FOXHOUND Model Export")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    results = export_all(checkpoint_path=args.checkpoint, dry_run=args.dry_run)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
