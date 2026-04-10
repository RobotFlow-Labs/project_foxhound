"""Paper-grounded FOXHOUND bootstrap model orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .blur import generate_motion_blur_variants
from .config import FoxhoundSettings
from .exit_policy import ExitDecision, ExitPolicySettings, select_exit_layer
from .yolo26_adapter import Yolo26Adapter, Yolo26Proposal


@dataclass(frozen=True)
class BootstrapStepSummary:
    exit_layer: int
    exit_triggered: bool
    cumulative_score: float
    selected_target: dict[str, object] | None
    blur_kernel_sizes: tuple[int, ...]
    forward_path: tuple[str, ...]


class FoxhoundBootstrapModel:
    """Bootstrap-only orchestration for BDTrack concepts.

    This class intentionally models the paper's control flow and deployment
    hooks without claiming full training reproducibility yet.
    """

    def __init__(self, settings: FoxhoundSettings) -> None:
        self.settings = settings
        self.exit_settings = ExitPolicySettings(
            epsilon=settings.deem.epsilon,
            nenf=settings.deem.nenf,
            lambda_weight=settings.deem.lambda_weight,
        )
        self.yolo26 = Yolo26Adapter()

    @property
    def forward_path(self) -> tuple[str, ...]:
        return (
            "patch_embedding",
            "single_stream_vit_backbone",
            "mbrv_template_consistency",
            "deem_cumulative_exit",
            "prediction_head",
        )

    def prepare_blur_variants(self, template: np.ndarray, angle_deg: float = 0.0) -> list[np.ndarray]:
        if not self.settings.blur.enabled:
            return [template]
        return generate_motion_blur_variants(template, self.settings.blur.kernel_sizes, angle_deg=angle_deg)

    def plan_step(self, exit_scores: Sequence[float], proposals: Iterable[Yolo26Proposal]) -> BootstrapStepSummary:
        decision: ExitDecision = select_exit_layer(exit_scores=exit_scores, settings=self.exit_settings)
        selected_target = None
        if self.settings.yolo26.enabled:
            target = self.yolo26.select_primary_target(proposals)
            selected_target = target.as_dict() if target else None

        return BootstrapStepSummary(
            exit_layer=decision.exit_layer,
            exit_triggered=decision.triggered,
            cumulative_score=decision.cumulative_score,
            selected_target=selected_target,
            blur_kernel_sizes=tuple(self.settings.blur.kernel_sizes),
            forward_path=self.forward_path,
        )
