"""Shared FOXHOUND runtime types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BoundingBoxXYWH:
    x: float
    y: float
    w: float
    h: float

    def as_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}


@dataclass(frozen=True)
class TrackingTarget:
    label: str
    confidence: float
    box: BoundingBoxXYWH

    def as_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "box": self.box.as_dict(),
        }
