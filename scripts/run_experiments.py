#!/usr/bin/env python3
"""Run leakage-aware LOAFO supervised and novelty-detection experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unsw_loafo.pipeline import run_experiments  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/experiment.json")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Override the configured report folder")
    parser.add_argument("--min-holdout-test-examples", type=int)
    parser.add_argument("--target-validation-fpr", type=float)
    parser.add_argument("--holdout", action="append", help="Run only this eligible family; repeat as needed")
    parser.add_argument("--max-holdout-families", type=int, help="Pilot run on the first N eligible families")
    parser.add_argument("--skip-pca", action="store_true", help="Skip PCA runs for a faster pilot")
    parser.add_argument("--skip-shap", action="store_true", help="Skip SHAP ranking and feature ablations")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    if args.train:
        config["train_csv"] = str(args.train)
    if args.test:
        config["test_csv"] = str(args.test)
    if args.output_dir:
        config["output_dir"] = str(args.output_dir)
    if args.min_holdout_test_examples is not None:
        config["min_holdout_test_examples"] = args.min_holdout_test_examples
    if args.target_validation_fpr is not None:
        config["target_validation_fpr"] = args.target_validation_fpr
    if args.holdout:
        config["only_holdouts"] = args.holdout
    if args.max_holdout_families is not None:
        if args.max_holdout_families < 1:
            parser.error("--max-holdout-families must be at least 1")
        config["max_holdout_families"] = args.max_holdout_families
    if args.skip_pca:
        config["run_pca"] = False
    if args.skip_shap:
        config["run_shap_ablation"] = False

    run_experiments(config, root=ROOT)


if __name__ == "__main__":
    main()
