"""Loading, validation, and class-count reporting for UNSW-NB15 CSVs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _read_partition(path: Path, target_column: str, family_column: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}\n"
            "Download the official UNSW_NB15_training-set.csv and "
            "UNSW_NB15_testing-set.csv into data/raw/ or pass --train/--test."
        )
    frame = pd.read_csv(path, low_memory=False)
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if len(set(frame.columns)) != len(frame.columns):
        raise ValueError(f"Duplicate columns after trimming/lowercasing in {path}")
    missing = {target_column.lower(), family_column.lower()} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    labels = pd.to_numeric(frame[target_column.lower()], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError(f"{path}: {target_column} must contain only non-null 0/1 values")
    labels = labels.astype("int8")

    family = frame[family_column.lower()].astype("string").str.strip()
    family = family.mask(family.str.casefold().eq("normal"), "Normal")
    family = family.mask(labels.eq(0), "Normal")
    bad_attack_family = labels.eq(1) & (family.isna() | family.eq(""))
    if bad_attack_family.any():
        raise ValueError(
            f"{path}: {int(bad_attack_family.sum())} attack rows have an empty "
            f"{family_column}; inspect the source labels before modeling."
        )
    if (labels.eq(1) & family.eq("Normal")).any():
        raise ValueError(f"{path}: attack rows are labeled as Normal in {family_column}")

    frame[target_column.lower()] = labels
    frame[family_column.lower()] = family.astype(str)
    # Avoid non-finite numeric values being passed to imputers or estimators.
    numeric_columns = frame.select_dtypes(include=[np.number]).columns
    frame[numeric_columns] = frame[numeric_columns].replace([np.inf, -np.inf], np.nan)
    return frame


def load_partitions(
    train_path: Path, test_path: Path, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    target_column = config["target_column"].lower()
    family_column = config["family_column"].lower()
    train = _read_partition(Path(train_path), target_column, family_column)
    test = _read_partition(Path(test_path), target_column, family_column)
    if set(train.columns) != set(test.columns):
        only_train = sorted(set(train.columns) - set(test.columns))
        only_test = sorted(set(test.columns) - set(train.columns))
        raise ValueError(
            "Training/test schema mismatch. "
            f"Only in training: {only_train}; only in test: {only_test}"
        )
    # Keep the training order to make transformed feature order reproducible.
    test = test.loc[:, train.columns]
    excluded = {target_column, family_column}
    excluded.update(str(column).strip().lower() for column in config.get("drop_columns", []))
    excluded_present = [column for column in train.columns if column in excluded]
    feature_columns = [column for column in train.columns if column not in excluded]
    if not feature_columns:
        raise ValueError("No feature columns remain after excluding targets and identifiers")
    schema = {
        "all_columns": list(train.columns),
        "feature_columns": feature_columns,
        "excluded_columns": excluded_present,
        "train_only_columns": [],
        "test_only_columns": [],
    }
    return train, test, schema


def inspect_dataset(
    train: pd.DataFrame, test: pd.DataFrame, config: dict[str, Any]
) -> dict[str, pd.DataFrame]:
    family_column = config["family_column"].lower()
    warning_below = int(config.get("low_support_warning_below", 30))
    count_rows: list[dict[str, Any]] = []
    counts_by_split: dict[str, dict[str, int]] = {}
    for split_name, frame in (("train", train), ("test", test)):
        counts = frame[family_column].value_counts().to_dict()
        counts_by_split[split_name] = {str(k): int(v) for k, v in counts.items()}
        total = len(frame)
        for family, count in sorted(counts_by_split[split_name].items()):
            count_rows.append(
                {
                    "split": split_name,
                    "attack_family": family,
                    "records": count,
                    "fraction_of_partition": count / total if total else np.nan,
                    "low_test_support_warning": split_name == "test" and count < warning_below,
                }
            )
    counts_table = pd.DataFrame(count_rows)

    train_families = {name for name in counts_by_split["train"] if name != "Normal"}
    test_families = {name for name in counts_by_split["test"] if name != "Normal"}
    minimum = config.get("min_holdout_test_examples")
    eligibility_rows: list[dict[str, Any]] = []
    for family in sorted(train_families | test_families):
        train_n = counts_by_split["train"].get(family, 0)
        test_n = counts_by_split["test"].get(family, 0)
        reason = "eligible"
        eligible = True
        if train_n == 0:
            eligible, reason = False, "no training examples to withhold"
        elif test_n == 0:
            eligible, reason = False, "no official test examples"
        elif minimum is not None and test_n < int(minimum):
            eligible, reason = False, f"test support below configured minimum ({minimum})"
        eligibility_rows.append(
            {
                "attack_family": family,
                "train_attack_records": train_n,
                "test_attack_records": test_n,
                "eligible": eligible,
                "reason": reason,
                "low_test_support_warning": test_n < warning_below,
            }
        )
    return {
        "counts": counts_table,
        "eligibility": pd.DataFrame(eligibility_rows),
    }


def inspect_quality(
    train: pd.DataFrame, test: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    """Report missingness and exact duplicate-feature overlap without dropping rows."""
    target = config["target_column"].lower()
    family = config["family_column"].lower()
    excluded = {target, family}
    excluded.update(str(column).strip().lower() for column in config.get("drop_columns", []))
    feature_columns = [column for column in train.columns if column not in excluded]
    train_features = train.loc[:, feature_columns]
    test_features = test.loc[:, feature_columns]
    train_hashes = pd.util.hash_pandas_object(train_features, index=False)
    test_hashes = pd.util.hash_pandas_object(test_features, index=False)
    train_hash_set = set(train_hashes.to_numpy(dtype=np.uint64))
    test_hash_set = set(test_hashes.to_numpy(dtype=np.uint64))
    shared_hashes = train_hash_set & test_hash_set

    train_label_by_hash = pd.DataFrame(
        {
            "feature_hash": train_hashes.to_numpy(dtype=np.uint64),
            "label": train[target].to_numpy(),
            "family": train[family].astype(str).to_numpy(),
        }
    )
    conflicting_duplicate_groups = int(
        (train_label_by_hash.groupby("feature_hash")["label"].nunique() > 1).sum()
    )
    train_conflicting_family_groups = int(
        (train_label_by_hash.groupby("feature_hash")["family"].nunique() > 1).sum()
    )
    test_label_by_hash = pd.DataFrame(
        {
            "feature_hash": test_hashes.to_numpy(dtype=np.uint64),
            "label": test[target].to_numpy(),
            "family": test[family].astype(str).to_numpy(),
        }
    )
    test_conflicting_label_groups = int(
        (test_label_by_hash.groupby("feature_hash")["label"].nunique() > 1).sum()
    )
    test_conflicting_family_groups = int(
        (test_label_by_hash.groupby("feature_hash")["family"].nunique() > 1).sum()
    )
    train_label_summary = train_label_by_hash.groupby("feature_hash").agg(
        train_label_count=("label", "nunique"),
        train_family_count=("family", "nunique"),
    )
    test_label_summary = test_label_by_hash.groupby("feature_hash").agg(
        test_label_count=("label", "nunique"),
        test_family_count=("family", "nunique"),
    )
    shared_label_summary = train_label_summary.join(
        test_label_summary, how="inner"
    )
    cross_partition_conflicting_labels = int(
        (
            shared_label_summary["train_label_count"].gt(1)
            | shared_label_summary["test_label_count"].gt(1)
            | train_label_by_hash.groupby("feature_hash")["label"].first()
            .reindex(shared_label_summary.index)
            .ne(test_label_by_hash.groupby("feature_hash")["label"].first()
                .reindex(shared_label_summary.index))
        ).sum()
    )
    cross_partition_conflicting_families = int(
        (
            shared_label_summary["train_family_count"].gt(1)
            | shared_label_summary["test_family_count"].gt(1)
            | train_label_by_hash.groupby("feature_hash")["family"].first()
            .reindex(shared_label_summary.index)
            .ne(test_label_by_hash.groupby("feature_hash")["family"].first()
                .reindex(shared_label_summary.index))
        ).sum()
    )

    rows: list[dict[str, Any]] = [
        {"scope": "train", "check": "duplicate_feature_rows", "value": int(train_features.duplicated().sum())},
        {"scope": "test", "check": "duplicate_feature_rows", "value": int(test_features.duplicated().sum())},
        {"scope": "train_test", "check": "shared_exact_feature_rows", "value": int(len(shared_hashes))},
        {
            "scope": "train",
            "check": "duplicate_feature_groups_with_conflicting_binary_label",
            "value": conflicting_duplicate_groups,
        },
        {
            "scope": "train",
            "check": "duplicate_feature_groups_with_conflicting_attack_family",
            "value": train_conflicting_family_groups,
        },
        {
            "scope": "test",
            "check": "duplicate_feature_groups_with_conflicting_binary_label",
            "value": test_conflicting_label_groups,
        },
        {
            "scope": "test",
            "check": "duplicate_feature_groups_with_conflicting_attack_family",
            "value": test_conflicting_family_groups,
        },
        {
            "scope": "train_test",
            "check": "shared_feature_groups_with_conflicting_binary_label",
            "value": cross_partition_conflicting_labels,
        },
        {
            "scope": "train_test",
            "check": "shared_feature_groups_with_conflicting_attack_family",
            "value": cross_partition_conflicting_families,
        },
    ]
    for split_name, frame in (("train", train), ("test", test)):
        for column in feature_columns:
            rows.append(
                {
                    "scope": split_name,
                    "check": f"missing_feature_values:{column}",
                    "value": int(frame[column].isna().sum()),
                }
            )
    return pd.DataFrame(rows)
