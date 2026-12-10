#!/usr/bin/env python3
"""Run five-fold closed-set binary/multiclass benchmarks and imbalance ablations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unsw_loafo.closed_set import run_closed_set_benchmarks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/experiment.json")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--folds", type=int, help="Override the configured stratified CV fold count")
    parser.add_argument(
        "--skip-imbalance",
        action="store_true",
        help="Skip the focused class-weight and resampling ablations; standard class-weighted benchmarks still run",
    )
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    if args.train:
        config["train_csv"] = str(args.train)
    if args.test:
        config["test_csv"] = str(args.test)
    if args.folds is not None:
        if args.folds < 2:
            parser.error("--folds must be at least 2")
        config["closed_set_folds"] = args.folds
    if args.skip_imbalance:
        config["run_imbalance_ablation"] = False
    run_closed_set_benchmarks(config, root=ROOT)


if __name__ == "__main__":
    main()
