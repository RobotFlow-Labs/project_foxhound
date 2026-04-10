"""FOXHOUND runtime summary and environment audit."""

from __future__ import annotations

from .bootstrap_model import FoxhoundBootstrapModel
from .config import FoxhoundSettings
from .device import get_backend_summary
from .paper import REPRODUCIBILITY_FLAGS, build_paper_summary


class FoxhoundRuntime:
    def __init__(self, settings: FoxhoundSettings, requested_backend: str | None = None) -> None:
        self.settings = settings
        self.requested_backend = requested_backend or settings.compute.backend
        self.bootstrap_model = FoxhoundBootstrapModel(settings)

    def describe(self) -> dict[str, object]:
        return {
            "project": self.settings.project.model_dump(),
            "paper": build_paper_summary(),
            "backend": get_backend_summary(self.requested_backend),
            "tracking": self.settings.tracking.model_dump(),
            "yolo26": self.settings.yolo26.model_dump(),
            "forward_path": list(self.bootstrap_model.forward_path),
            "reproducibility_flags": REPRODUCIBILITY_FLAGS,
        }
