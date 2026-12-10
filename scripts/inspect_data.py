#!/usr/bin/env python3
"""Inspect the official UNSW-NB15 train/test CSVs without fitting models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unsw_loafo.data import inspect_dataset, inspect_quality, load_partitions  # noqa: E402
# from data import inspect_dataset, inspect_quality, load_partitions  # noqa: E402

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/experiment.json")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--test", type=Path)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    train_path = args.train or ROOT / config["train_csv"]
    test_path = args.test or ROOT / config["test_csv"]
    train, test, schema = load_partitions(train_path, test_path, config)
    tables = inspect_dataset(train, test, config)
    quality = inspect_quality(train, test, config)
    output_dir = Path(config["output_dir"])
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    (output_dir / "tables").mkdir(parents=True, exist_ok=True)
    tables["counts"].to_csv(output_dir / "tables/dataset_counts.csv", index=False)
    tables["eligibility"].to_csv(output_dir / "tables/holdout_eligibility.csv", index=False)
    quality.to_csv(output_dir / "tables/data_quality.csv", index=False)

    print(f"Training rows: {len(train):,}; test rows: {len(test):,}")
    print(f"Columns in each partition: {len(schema['all_columns'])}")
    print(f"Excluded columns present: {', '.join(schema['excluded_columns']) or '(none)'}")
    print("Attack-family counts:")
    print(tables["counts"].to_string(index=False))
    print("\nData-quality summary:")
    print(quality.loc[quality["check"].str.startswith("duplicate") | quality["scope"].eq("train_test")].to_string(index=False))
    print(f"\nWrote count and eligibility tables under {output_dir / 'tables'}")


if __name__ == "__main__":
    main()
