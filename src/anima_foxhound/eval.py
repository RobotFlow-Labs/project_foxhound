"""Benchmark evaluation harness — Paper Section 4, Tables 1-3.

Evaluates BDTrack on UAV tracking benchmarks using precision and success
metrics, and reports gap analysis vs. paper-reported values.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .config import load_settings
from .device import resolve_backend
from .model import BDTrack
from .paper import REPORTED_METRICS

logger = logging.getLogger(__name__)

PROJECT = "project_foxhound"
REPORTS_DIR = f"/mnt/artifacts-datai/reports/{PROJECT}"


@dataclass
class TrackingResult:
    """Single sequence tracking result."""

    sequence_name: str
    pred_boxes: list[list[float]]  # [[x1,y1,x2,y2], ...]
    gt_boxes: list[list[float]]
    fps: float = 0.0


@dataclass
class BenchmarkResult:
    """Aggregated benchmark result."""

    dataset_name: str
    precision: float = 0.0
    success: float = 0.0
    fps: float = 0.0
    num_sequences: int = 0
    paper_precision: float = 0.0
    paper_success: float = 0.0
    delta_precision: float = 0.0
    delta_success: float = 0.0


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_center_distance(box_a: list[float], box_b: list[float]) -> float:
    """Compute centre distance between two [x1,y1,x2,y2] boxes."""
    cx_a = (box_a[0] + box_a[2]) / 2
    cy_a = (box_a[1] + box_a[3]) / 2
    cx_b = (box_b[0] + box_b[2]) / 2
    cy_b = (box_b[1] + box_b[3]) / 2
    return ((cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2) ** 0.5


def precision_at_threshold(distances: list[float], threshold: float = 20.0) -> float:
    """Fraction of frames with centre distance < threshold."""
    if not distances:
        return 0.0
    return sum(1 for d in distances if d < threshold) / len(distances)


def success_at_thresholds(ious: list[float], thresholds: int = 21) -> float:
    """Area under success curve (AUC) over IoU thresholds [0, 1]."""
    if not ious:
        return 0.0
    curve = []
    for t in np.linspace(0, 1, thresholds):
        curve.append(sum(1 for iou in ious if iou >= t) / len(ious))
    return float(np.mean(curve))


def evaluate_sequence(result: TrackingResult) -> dict[str, float]:
    """Evaluate a single sequence."""
    n = min(len(result.pred_boxes), len(result.gt_boxes))
    ious = [compute_iou(result.pred_boxes[i], result.gt_boxes[i]) for i in range(n)]
    distances = [compute_center_distance(result.pred_boxes[i], result.gt_boxes[i]) for i in range(n)]
    return {
        "precision": precision_at_threshold(distances),
        "success": success_at_thresholds(ious),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
    }


def evaluate_benchmark(
    results: list[TrackingResult], dataset_name: str
) -> BenchmarkResult:
    """Aggregate sequence results into benchmark metrics."""
    all_prec, all_succ, all_fps = [], [], []
    for r in results:
        seq_metrics = evaluate_sequence(r)
        all_prec.append(seq_metrics["precision"])
        all_succ.append(seq_metrics["success"])
        all_fps.append(r.fps)

    avg_prec = float(np.mean(all_prec)) * 100 if all_prec else 0.0
    avg_succ = float(np.mean(all_succ)) * 100 if all_succ else 0.0
    avg_fps = float(np.mean(all_fps)) if all_fps else 0.0

    # Paper comparison
    key_map = {
        "UAVDT": ("uavdt_precision", "uavdt_success"),
        "VisDrone2018": ("visdrone_precision", "visdrone_success"),
        "UAV123": ("avg_precision", "avg_success"),  # approximate
    }
    pkey, skey = key_map.get(dataset_name, ("avg_precision", "avg_success"))
    paper_prec = REPORTED_METRICS.get(pkey, 0.0)
    paper_succ = REPORTED_METRICS.get(skey, 0.0)

    return BenchmarkResult(
        dataset_name=dataset_name,
        precision=avg_prec,
        success=avg_succ,
        fps=avg_fps,
        num_sequences=len(results),
        paper_precision=paper_prec,
        paper_success=paper_succ,
        delta_precision=avg_prec - paper_prec,
        delta_success=avg_succ - paper_succ,
    )


def generate_report(benchmarks: list[BenchmarkResult], output_path: str | Path) -> str:
    """Generate markdown evaluation report."""
    lines = [
        "# FOXHOUND Evaluation Report",
        f"",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Benchmark Results",
        "",
        "| Dataset | Precision | Success | FPS | Paper Prec | Paper Succ | Delta P | Delta S |",
        "|---------|-----------|---------|-----|------------|------------|---------|---------|",
    ]
    for b in benchmarks:
        lines.append(
            f"| {b.dataset_name} | {b.precision:.1f} | {b.success:.1f} | {b.fps:.1f} "
            f"| {b.paper_precision:.1f} | {b.paper_success:.1f} "
            f"| {b.delta_precision:+.1f} | {b.delta_success:+.1f} |"
        )
    lines.extend(["", "## Notes", "", "- Evaluation uses standard OPE (one-pass evaluation)"])
    lines.extend(["- Precision threshold: 20px", "- Success: AUC over IoU [0,1]"])

    report = "\n".join(lines) + "\n"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(report)
    return report


def run_dry_eval(dataset_name: str = "UAVDT") -> None:
    """Dry run evaluation with synthetic tracking results."""
    logger.info(f"Dry-run evaluation on {dataset_name}")
    # Simulate 10 sequences with random predictions
    results = []
    for i in range(10):
        n_frames = 100
        gt = [[0.3 + j * 0.001, 0.3, 0.7, 0.7] for j in range(n_frames)]
        pred = [[0.3 + j * 0.001 + np.random.normal(0, 0.02), 0.3, 0.7, 0.7] for j in range(n_frames)]
        results.append(TrackingResult(
            sequence_name=f"seq_{i:03d}",
            pred_boxes=pred,
            gt_boxes=gt,
            fps=250.0 + np.random.normal(0, 10),
        ))

    benchmark = evaluate_benchmark(results, dataset_name)
    output = Path(REPORTS_DIR) / "dry_eval_report.md"
    report = generate_report([benchmark], output)
    logger.info(f"Report saved to {output}")
    print(report)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="FOXHOUND Evaluation")
    parser.add_argument("--dataset", default="UAVDT")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    if args.dry_run:
        run_dry_eval(args.dataset)
    else:
        logger.info("Full evaluation requires trained checkpoint and benchmark datasets.")
        logger.info("Use --dry-run for pipeline validation.")


if __name__ == "__main__":
    main()
