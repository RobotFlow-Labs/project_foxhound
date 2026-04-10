"""Validated FOXHOUND configuration loading."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.toml"


def _merge_nested(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_nested(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


class ProjectConfig(BaseModel):
    name: str
    codename: str
    wave: int
    theme: str


class PaperConfig(BaseModel):
    title: str
    arxiv_id: str
    github: str


class ComputeConfig(BaseModel):
    backend: str = "auto"
    batch_size_mlx: int = 4
    batch_size_cuda: int = 16
    batch_size_cpu: int = 1


class TrackingConfig(BaseModel):
    backbone: str
    alternate_backbones: list[str] = Field(default_factory=list)
    template_size: int
    search_size: int
    patch_size: int
    prediction_head: str
    proposal_source: str


class BlurConfig(BaseModel):
    enabled: bool = True
    simulate_on_template_only: bool = True
    kernel_sizes: list[int] = Field(default_factory=lambda: [3, 5, 7])
    loss_weight: float = 1e-4


class DeemConfig(BaseModel):
    enabled: bool = True
    epsilon: float = 0.05
    exit_threshold: float = 0.95
    nenf: int = 3
    lambda_weight: float = 1.0
    tau: float = 0.8


class Yolo26Config(BaseModel):
    enabled: bool = True
    role: str = "proposal_and_reacquisition"
    model: str
    finetuned: str
    imgsz: int


class TrainingConfig(BaseModel):
    recipe_source: str = "Aba-ViTrack"
    optimizer: str = "paper_inherits_from_abavitrack"
    epochs: int = 0
    lr: float = 0.0


class LossesConfig(BaseModel):
    classification: str = "weighted_focal"
    box: str = "l1_giou"
    eta_iou: float = 2.0
    eta_l1: float = 5.0
    rho: float = 1e-4
    gamma: float = 1000.0


class BenchmarksConfig(BaseModel):
    paper: list[str] = Field(default_factory=list)
    adaptation: list[str] = Field(default_factory=list)


class PathsConfig(BaseModel):
    dataset_volume: str
    papers: str


class FoxhoundSettings(BaseModel):
    project: ProjectConfig
    paper: PaperConfig
    compute: ComputeConfig
    tracking: TrackingConfig
    blur: BlurConfig
    deem: DeemConfig
    yolo26: Yolo26Config
    training: TrainingConfig
    losses: LossesConfig
    benchmarks: BenchmarksConfig
    paths: PathsConfig

    @classmethod
    def from_files(cls, paths: Iterable[str | Path]) -> "FoxhoundSettings":
        merged: dict[str, Any] = {}
        for raw_path in paths:
            path = Path(raw_path)
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            merged = _merge_nested(merged, _read_toml(path))
        return cls.model_validate(merged)


def load_settings(config_path: str | Path | None = None, extra_paths: Iterable[str | Path] | None = None) -> FoxhoundSettings:
    paths: list[str | Path] = [config_path or DEFAULT_CONFIG_PATH]
    if extra_paths:
        paths.extend(extra_paths)
    return FoxhoundSettings.from_files(paths)
