#!/usr/bin/env python3
"""Run the leakage-aware closed-set RO + SFE + PCA paper reproduction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unsw_loafo.reference_replication import run_reference_replication  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/experiment.json")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--folds", type=int, help="Override the reference reproduction fold count")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["DecisionTree", "RandomForest", "ExtraTrees", "XGBoost"],
        help="Override the paper-model list, for example a one-model HPC smoke run",
    )
    parser.add_argument("--clusters", type=int, help="Override the SFE cluster count")
    parser.add_argument("--cluster-fit-cap", type=int, help="Override the resampled-row cluster fit cap")
    parser.add_argument("--pca-components", type=int, help="Override the post-SFE PCA component count")
    parser.add_argument("--output-dir", type=Path, help="Override the configured report output folder")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    if args.train:
        config["train_csv"] = str(args.train)
    if args.test:
        config["test_csv"] = str(args.test)
    if args.output_dir:
        config["output_dir"] = str(args.output_dir)
    if args.folds is not None:
        if args.folds < 2:
            parser.error("--folds must be at least 2")
        config["reference_sfe_folds"] = args.folds
    if args.models:
        config["reference_sfe_models"] = args.models
    if args.clusters is not None:
        if args.clusters < 2:
            parser.error("--clusters must be at least 2")
        config["reference_sfe_clusters"] = args.clusters
    if args.cluster_fit_cap is not None:
        if args.cluster_fit_cap < 2:
            parser.error("--cluster-fit-cap must be at least 2")
        config["reference_cluster_fit_cap"] = args.cluster_fit_cap
    if args.pca_components is not None:
        if args.pca_components < 1:
            parser.error("--pca-components must be at least 1")
        config["reference_pca_components"] = args.pca_components
    run_reference_replication(config, root=ROOT)


if __name__ == "__main__":
    main()
