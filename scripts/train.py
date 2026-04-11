#!/usr/bin/env python3
"""Training entry point for FOXHOUND BDTrack.

Usage:
    # Synthetic pipeline validation
    CUDA_VISIBLE_DEVICES=0 python scripts/train.py --synthetic --max-steps 5

    # Full training
    CUDA_VISIBLE_DEVICES=0 python scripts/train.py --config configs/paper.toml --max-epochs 300

    # Resume from checkpoint
    CUDA_VISIBLE_DEVICES=0 python scripts/train.py --resume /mnt/artifacts-datai/checkpoints/project_foxhound/best.pth
"""

import sys
from pathlib import Path

# Ensure the package is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anima_foxhound.train import main

if __name__ == "__main__":
    main()
