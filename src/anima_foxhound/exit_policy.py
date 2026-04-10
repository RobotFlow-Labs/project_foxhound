"""Dynamic early exit policy derived from the BDTrack paper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ExitPolicySettings:
    epsilon: float = 0.05
    nenf: int = 3
    lambda_weight: float = 1.0

    @property
    def threshold(self) -> float:
        return 1.0 - self.epsilon


@dataclass(frozen=True)
class ExitDecision:
    exit_layer: int
    cumulative_score: float
    triggered: bool


def accumulate_exit_scores(exit_scores: Iterable[float], settings: ExitPolicySettings) -> list[float]:
    cumulative = 0.0
    outputs: list[float] = []
    for layer_index, score in enumerate(exit_scores, start=1):
        if layer_index > settings.nenf:
            cumulative += float(score) * settings.lambda_weight
        outputs.append(cumulative)
    return outputs


def select_exit_layer(exit_scores: Iterable[float], settings: ExitPolicySettings) -> ExitDecision:
    scores = list(exit_scores)
    cumulative_scores = accumulate_exit_scores(scores, settings)

    for layer_index, cumulative in enumerate(cumulative_scores, start=1):
        if layer_index <= settings.nenf:
            continue
        if cumulative >= settings.threshold:
            return ExitDecision(
                exit_layer=layer_index,
                cumulative_score=cumulative,
                triggered=True,
            )

    final_layer = max(len(scores), settings.nenf)
    final_score = cumulative_scores[-1] if cumulative_scores else 0.0
    return ExitDecision(exit_layer=final_layer, cumulative_score=final_score, triggered=False)
