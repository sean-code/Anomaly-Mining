"""Training-defined feature-distribution shift summaries for held-out families."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


def _psi(reference_counts: np.ndarray, target_counts: np.ndarray, smoothing: float) -> float:
    reference = np.asarray(reference_counts, dtype=float)
    target = np.asarray(target_counts, dtype=float)
    reference = (reference + smoothing) / (reference.sum() + smoothing * len(reference))
    target = (target + smoothing) / (target.sum() + smoothing * len(target))
    return float(np.sum((target - reference) * np.log(target / reference)))


def feature_shift(
    reference: pd.DataFrame,
    target: pd.DataFrame,
    *,
    heldout_family: str,
    numeric_bins: int = 10,
    smoothing: float = 0.5,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute feature-wise PSI using only reference-defined bins/categories.

    The reference should be the known-family fitting subset. The target is the
    held-out family's official-test rows. No target values determine bin edges.
    This is descriptive covariate-shift analysis and must not tune model choices.
    """
    if not reference.columns.equals(target.columns):
        target = target.loc[:, reference.columns]
    if reference.empty or target.empty:
        raise ValueError("Feature-shift analysis requires non-empty reference and target rows")
    if numeric_bins < 2:
        raise ValueError("numeric_bins must be at least 2")
    if smoothing <= 0:
        raise ValueError("smoothing must be positive")

    feature_rows: list[dict[str, Any]] = []
    for column in reference.columns:
        reference_series = reference[column]
        target_series = target[column]
        if is_numeric_dtype(reference_series.dtype):
            ref_numeric = pd.to_numeric(reference_series, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            target_numeric = pd.to_numeric(target_series, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            ref_values = ref_numeric.dropna().to_numpy(dtype=float)
            target_values = target_numeric.dropna().to_numpy(dtype=float)
            if ref_values.size == 0:
                edges = np.asarray([-np.inf, np.inf])
            else:
                quantiles = np.quantile(
                    ref_values, np.linspace(0.0, 1.0, numeric_bins + 1)
                )
                interior = np.unique(quantiles[1:-1])
                edges = np.concatenate(([-np.inf], interior, [np.inf]))
                if len(edges) < 2:
                    edges = np.asarray([-np.inf, np.inf])
            ref_counts = np.histogram(ref_values, bins=edges)[0]
            target_counts = np.histogram(target_values, bins=edges)[0]
            ref_counts = np.append(ref_counts, int(ref_numeric.isna().sum()))
            target_counts = np.append(target_counts, int(target_numeric.isna().sum()))
            bin_count = len(edges)  # histogram intervals plus the missing-value bin
            psi = _psi(ref_counts, target_counts, smoothing)
            feature_type = "numeric"
        else:
            ref_values = reference_series.astype("string").fillna("__MISSING__")
            target_values = target_series.astype("string").fillna("__MISSING__")
            categories = sorted(set(ref_values.astype(str)))
            category_index = {value: index for index, value in enumerate(categories)}
            unseen_index = len(categories)
            ref_counts = np.zeros(unseen_index + 1, dtype=np.int64)
            target_counts = np.zeros(unseen_index + 1, dtype=np.int64)
            for value, count in ref_values.astype(str).value_counts().items():
                ref_counts[category_index[value]] = int(count)
            for value, count in target_values.astype(str).value_counts().items():
                target_counts[category_index.get(value, unseen_index)] += int(count)
            psi = _psi(ref_counts, target_counts, smoothing)
            bin_count = len(ref_counts)
            feature_type = "categorical"

        feature_rows.append(
            {
                "heldout_family": heldout_family,
                "feature": str(column),
                "feature_type": feature_type,
                "psi": psi,
                "reference_records": int(len(reference)),
                "target_records": int(len(target)),
                "reference_defined_bins": int(bin_count),
            }
        )

    values = np.asarray([row["psi"] for row in feature_rows], dtype=float)
    ranked = sorted(feature_rows, key=lambda row: (-float(row["psi"]), str(row["feature"])))
    summary = {
        "heldout_family": heldout_family,
        "reference_records": int(len(reference)),
        "target_records": int(len(target)),
        "feature_count": int(len(feature_rows)),
        "mean_feature_psi": float(np.mean(values)),
        "median_feature_psi": float(np.median(values)),
        "p90_feature_psi": float(np.quantile(values, 0.9)),
        "largest_shift_feature": str(ranked[0]["feature"]) if ranked else "",
        "largest_feature_psi": float(ranked[0]["psi"]) if ranked else np.nan,
        "numeric_bins": int(numeric_bins),
        "smoothing": float(smoothing),
    }
    return summary, feature_rows
