"""CLI entrypoint for FOXHOUND bootstrap flows."""

from __future__ import annotations

import argparse
import json
import os

from .config import load_settings
from .runtime import FoxhoundRuntime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FOXHOUND bootstrap runtime")
    parser.add_argument("--backend", choices=("auto", "mlx", "cuda", "cpu"), default=None)
    parser.add_argument("--config", default=None, help="Path to a TOML config file")
    parser.add_argument("--describe-paper", action="store_true", help="Print the paper summary only")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.backend:
        os.environ["ANIMA_BACKEND"] = args.backend

    settings = load_settings(config_path=args.config)
    runtime = FoxhoundRuntime(settings=settings, requested_backend=args.backend)
    payload = runtime.describe()

    if args.describe_paper:
        payload = {
            "paper": payload["paper"],
            "reproducibility_flags": payload["reproducibility_flags"],
        }

    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
