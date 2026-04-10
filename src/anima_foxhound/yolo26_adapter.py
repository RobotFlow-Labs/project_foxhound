"""YOLO26 proposal hooks for FOXHOUND deployment adaptation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .types import BoundingBoxXYWH


@dataclass(frozen=True)
class Yolo26Proposal:
    class_name: str
    confidence: float
    box: BoundingBoxXYWH

    def as_dict(self) -> dict[str, object]:
        return {
            "class_name": self.class_name,
            "confidence": self.confidence,
            "box": self.box.as_dict(),
        }


class Yolo26Adapter:
    def __init__(self, allowed_classes: Sequence[str] | None = None, min_confidence: float = 0.25) -> None:
        self.allowed_classes = tuple(allowed_classes or ("uav", "drone", "aircraft"))
        self.min_confidence = min_confidence

    def rank_proposals(self, proposals: Iterable[Yolo26Proposal]) -> list[Yolo26Proposal]:
        filtered = [
            proposal
            for proposal in proposals
            if proposal.confidence >= self.min_confidence and proposal.class_name.lower() in self.allowed_classes
        ]
        return sorted(filtered, key=lambda proposal: proposal.confidence, reverse=True)

    def select_primary_target(self, proposals: Iterable[Yolo26Proposal]) -> Yolo26Proposal | None:
        ranked = self.rank_proposals(proposals)
        return ranked[0] if ranked else None
