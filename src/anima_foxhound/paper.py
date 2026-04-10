"""Paper facts and reproducibility notes for FOXHOUND."""

from __future__ import annotations


PAPER_TITLE = "Learning Motion Blur Robust Vision Transformers for Real-Time UAV Tracking"
ARXIV_ID = "2407.05383"
ARXIV_URL = "https://arxiv.org/abs/2407.05383"
REFERENCE_REPO = "https://github.com/wuyou3474/BDTrack"

PRIMARY_BENCHMARKS = ["UAV123", "UAV123@10fps", "VisDrone2018", "UAVDT"]

REPORTED_METRICS = {
    "avg_precision": 84.4,
    "avg_success": 64.5,
    "gpu_fps": 283.4,
    "uavdt_precision": 84.1,
    "uavdt_success": 61.0,
    "visdrone_precision": 85.2,
    "visdrone_success": 64.3,
}

REPRODUCIBILITY_FLAGS = [
    "Public GitHub repo exists but does not currently expose executable source code.",
    "Implementation details inherit training data and hyperparameters from Aba-ViTrack instead of restating them.",
    "Initial web audit found no independent reproduction evidence.",
]


def build_paper_summary() -> dict[str, object]:
    return {
        "title": PAPER_TITLE,
        "arxiv_id": ARXIV_ID,
        "arxiv_url": ARXIV_URL,
        "reference_repo": REFERENCE_REPO,
        "benchmarks": PRIMARY_BENCHMARKS,
        "reported_metrics": REPORTED_METRICS,
    }
