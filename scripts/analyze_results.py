#!/usr/bin/env python3
"""Add family-level confidence intervals and paired tests to LOAFO outputs."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _bootstrap_interval(values: np.ndarray, replicates: int, seed: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan
    if values.size == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(replicates, values.size))
    means = values[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def _wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return np.nan, np.nan
    proportion = successes / total
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    radius = z * np.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    return max(0.0, float(center - radius)), min(1.0, float(center + radius))


def _paired_sign_flip_pvalue(differences: np.ndarray) -> float:
    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]
    if differences.size == 0:
        return np.nan
    observed = abs(float(differences.mean()))
    extreme = 0
    total = 2 ** differences.size
    for signs in itertools.product((-1.0, 1.0), repeat=differences.size):
        permuted = abs(float(np.mean(differences * np.asarray(signs))))
        if permuted >= observed - 1e-12:
            extreme += 1
    return extreme / total


def _bootstrap_spearman_interval(
    x: np.ndarray, y: np.ndarray, replicates: int, seed: int
) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 4 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for sample_indices in rng.integers(0, len(x), size=(replicates, len(x))):
        sample_x = x[sample_indices]
        sample_y = y[sample_indices]
        if np.unique(sample_x).size < 2 or np.unique(sample_y).size < 2:
            continue
        estimates.append(float(spearmanr(sample_x, sample_y).statistic))
    if not estimates:
        return np.nan, np.nan
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return float(lower), float(upper)


def _bootstrap_abs_spearman_difference(
    unweighted: np.ndarray,
    weighted: np.ndarray,
    recall: np.ndarray,
    replicates: int,
    seed: int,
) -> tuple[float, float, float]:
    """Paired family bootstrap for |rho(weighted)| - |rho(unweighted)|."""
    unweighted = np.asarray(unweighted, dtype=float)
    weighted = np.asarray(weighted, dtype=float)
    recall = np.asarray(recall, dtype=float)
    valid = np.isfinite(unweighted) & np.isfinite(weighted) & np.isfinite(recall)
    unweighted, weighted, recall = unweighted[valid], weighted[valid], recall[valid]
    if (
        len(recall) < 4
        or np.unique(unweighted).size < 2
        or np.unique(weighted).size < 2
        or np.unique(recall).size < 2
    ):
        return np.nan, np.nan, np.nan
    rho_unweighted = float(spearmanr(unweighted, recall).statistic)
    rho_weighted = float(spearmanr(weighted, recall).statistic)
    observed = abs(rho_weighted) - abs(rho_unweighted)
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for indices in rng.integers(0, len(recall), size=(replicates, len(recall))):
        sample_unweighted = unweighted[indices]
        sample_weighted = weighted[indices]
        sample_recall = recall[indices]
        if (
            np.unique(sample_unweighted).size < 2
            or np.unique(sample_weighted).size < 2
            or np.unique(sample_recall).size < 2
        ):
            continue
        rho_u = float(spearmanr(sample_unweighted, sample_recall).statistic)
        rho_w = float(spearmanr(sample_weighted, sample_recall).statistic)
        estimates.append(abs(rho_w) - abs(rho_u))
    if not estimates:
        return observed, np.nan, np.nan
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return observed, float(lower), float(upper)


def _holm_adjust(p_values: list[float]) -> list[float]:
    valid = [(index, value) for index, value in enumerate(p_values) if np.isfinite(value)]
    ordered = sorted(valid, key=lambda item: item[1])
    adjusted = [np.nan] * len(p_values)
    running_max = 0.0
    count = len(ordered)
    for rank, (index, value) in enumerate(ordered):
        running_max = max(running_max, min(1.0, (count - rank) * value))
        adjusted[index] = running_max
    return adjusted


def _analyze_importance_weighted_shift(
    metrics: pd.DataFrame,
    feature_shift_detail_path: Path | None,
    shap_importance_path: Path | None,
    output_dir: Path,
    replicates: int,
    seed: int,
) -> None:
    """Relate held-out shift in RF-important features to RF recall, descriptively."""
    if (
        feature_shift_detail_path is None
        or shap_importance_path is None
        or not feature_shift_detail_path.exists()
        or not shap_importance_path.exists()
    ):
        return

    feature_shift = pd.read_csv(feature_shift_detail_path)
    importance = pd.read_csv(shap_importance_path)
    shift_required = {"heldout_family", "feature", "psi"}
    importance_required = {"heldout_family", "model", "feature", "mean_abs_shap"}
    if not shift_required.issubset(feature_shift.columns):
        raise ValueError(
            "Per-feature shift table must contain heldout_family, feature, and psi"
        )
    if not importance_required.issubset(importance.columns):
        raise ValueError(
            "SHAP table must contain heldout_family, model, feature, and mean_abs_shap"
        )

    rf_metrics = metrics[(metrics["pca"] == False) & (metrics["model"] == "RandomForest")]
    rows: list[dict[str, object]] = []
    contribution_rows: list[dict[str, object]] = []
    for heldout in sorted(set(rf_metrics["heldout_family"].astype(str))):
        shifts = feature_shift[
            feature_shift["heldout_family"].astype(str) == heldout
        ][["feature", "psi"]].copy()
        shap = importance[
            (importance["heldout_family"].astype(str) == heldout)
            & (importance["model"].astype(str) == "RandomForest")
        ][["feature", "mean_abs_shap"]].copy()
        matched = shifts.merge(shap, on="feature", how="inner", validate="one_to_one")
        matched["psi"] = pd.to_numeric(matched["psi"], errors="coerce")
        matched["mean_abs_shap"] = pd.to_numeric(
            matched["mean_abs_shap"], errors="coerce"
        ).clip(lower=0)
        matched = matched.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["psi", "mean_abs_shap"]
        )
        weights = matched["mean_abs_shap"].to_numpy(dtype=float)
        weight_sum = float(weights.sum())
        if matched.empty or weight_sum <= 0:
            continue
        recall_rows = rf_metrics[
            rf_metrics["heldout_family"].astype(str) == heldout
        ]["heldout_attack_recall"]
        if recall_rows.empty:
            continue
        matched["shap_weight"] = weights / weight_sum
        matched["weighted_psi_contribution"] = matched["psi"] * matched["shap_weight"]
        matched.insert(0, "heldout_family", heldout)
        contribution_rows.extend(matched.to_dict(orient="records"))
        rows.append(
            {
                "heldout_family": heldout,
                "random_forest_heldout_recall": float(recall_rows.iloc[0]),
                "unweighted_mean_feature_psi": float(shifts["psi"].mean()),
                "shap_weighted_mean_feature_psi": float(
                    matched["weighted_psi_contribution"].sum()
                ),
                "matched_feature_count": int(len(matched)),
                "shap_importance_sum": weight_sum,
            }
        )

    family_frame = pd.DataFrame(rows)
    pd.DataFrame(contribution_rows).to_csv(
        output_dir / "feature_shift_shap_weighted_by_feature.csv", index=False
    )
    family_frame.to_csv(
        output_dir / "feature_shift_shap_weighted_by_family.csv", index=False
    )
    association_rows: list[dict[str, object]] = []
    for metric_name, description in (
        ("unweighted_mean_feature_psi", "unweighted_mean_psi"),
        ("shap_weighted_mean_feature_psi", "shap_importance_weighted_psi"),
    ):
        x = family_frame[metric_name].to_numpy(dtype=float) if not family_frame.empty else np.array([])
        y = (
            family_frame["random_forest_heldout_recall"].to_numpy(dtype=float)
            if not family_frame.empty
            else np.array([])
        )
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        if len(x) >= 4 and np.unique(x).size > 1 and np.unique(y).size > 1:
            rho = float(spearmanr(x, y).statistic)
        else:
            rho = np.nan
        lower, upper = _bootstrap_spearman_interval(
            x, y, replicates, seed + len(association_rows)
        )
        association_rows.append(
            {
                "shift_measure": description,
                "recall_model": "RandomForest",
                "n_attack_family_holdouts": int(len(x)),
                "spearman_shift_recall_rho": rho,
                "bootstrap_ci95_lower": lower,
                "bootstrap_ci95_upper": upper,
                "interpretation": "exploratory_descriptive_only",
            }
        )
    pd.DataFrame(association_rows).to_csv(
        output_dir / "feature_shift_shap_weighted_association.csv", index=False
    )
    if not family_frame.empty:
        difference, lower, upper = _bootstrap_abs_spearman_difference(
            family_frame["unweighted_mean_feature_psi"].to_numpy(dtype=float),
            family_frame["shap_weighted_mean_feature_psi"].to_numpy(dtype=float),
            family_frame["random_forest_heldout_recall"].to_numpy(dtype=float),
            replicates,
            seed + 2,
        )
        pd.DataFrame(
            [
                {
                    "n_attack_family_holdouts": int(len(family_frame)),
                    "abs_spearman_rho_difference_weighted_minus_unweighted": difference,
                    "paired_bootstrap_ci95_lower": lower,
                    "paired_bootstrap_ci95_upper": upper,
                    "interpretation": "exploratory_descriptive_only; positive favors weighted PSI",
                }
            ]
        ).to_csv(output_dir / "feature_shift_shap_weighted_comparison.csv", index=False)

    if len(family_frame) >= 1:
        figure_dir = output_dir.parent / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for axis, column, xlabel in (
            (axes[0], "unweighted_mean_feature_psi", "Unweighted mean feature PSI"),
            (
                axes[1],
                "shap_weighted_mean_feature_psi",
                "SHAP-importance-weighted PSI",
            ),
        ):
            axis.scatter(
                family_frame[column],
                family_frame["random_forest_heldout_recall"],
                alpha=0.85,
            )
            for row in family_frame.itertuples(index=False):
                axis.annotate(
                    row.heldout_family,
                    (getattr(row, column), row.random_forest_heldout_recall),
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=8,
                )
            axis.set_xlabel(xlabel)
            axis.set_ylabel("Random Forest held-out-family recall")
            axis.set_ylim(0, 1)
            axis.grid(alpha=0.25)
        fig.suptitle("Exploratory feature shift and Random Forest recall")
        fig.tight_layout()
        fig.savefig(figure_dir / "feature_shift_shap_weighted_vs_recall.png", dpi=180)
        plt.close(fig)


def analyze_results(
    metrics_path: Path,
    per_attack_path: Path,
    output_dir: Path,
    config_path: Path | None = None,
    feature_shift_path: Path | None = None,
    feature_shift_detail_path: Path | None = None,
    shap_importance_path: Path | None = None,
) -> None:
    metrics = pd.read_csv(metrics_path)
    per_attack = pd.read_csv(per_attack_path)
    if metrics.empty:
        raise ValueError(f"No LOAFO metrics found in {metrics_path}")
    metrics["pca"] = metrics["pca"].astype(str).str.casefold().map({"true": True, "false": False})
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {}
    if config_path and config_path.exists():
        import json

        config = json.loads(config_path.read_text())
    replicates = int(config.get("bootstrap_replicates", 10000))
    seed = int(config.get("seed", 586))

    metric_names = [
        "heldout_attack_recall",
        "test_normal_fpr",
        "familiar_attack_recall",
        "average_precision_heldout_vs_normal",
        "inference_ms_per_1000_records",
        "training_seconds",
        "training_peak_rss_gb",
        "inference_peak_rss_gb",
    ]
    summary_rows: list[dict[str, object]] = []
    for (model, pca), group in metrics.groupby(["model", "pca"], dropna=False):
        for metric_name in metric_names:
            if metric_name not in group:
                continue
            values = group[metric_name].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            lower, upper = _bootstrap_interval(values, replicates, seed)
            summary_rows.append(
                {
                    "model": model,
                    "pca": bool(pca),
                    "metric": metric_name,
                    "n_attack_family_holdouts": int(values.size),
                    "mean": float(values.mean()) if values.size else np.nan,
                    "std": float(values.std(ddof=1)) if values.size > 1 else np.nan,
                    "ci95_lower": lower,
                    "ci95_upper": upper,
                }
            )
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(output_dir / "summary_confidence_intervals.csv", index=False)
    figure_dir = output_dir.parent / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    primary_models = [
        "RandomForest",
        "XGBoost",
        "IsolationForest",
        "OneClassSVM",
        "LocalOutlierFactor",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, metric_name, title in (
        (axes[0], "heldout_attack_recall", "Held-out family recall"),
        (axes[1], "test_normal_fpr", "Official-test normal FPR"),
    ):
        view = summary_frame[
            (summary_frame["metric"] == metric_name)
            & (~summary_frame["pca"].astype(bool))
            & summary_frame["model"].isin(primary_models)
        ].set_index("model")
        labels = [model for model in primary_models if model in view.index]
        if labels:
            means = view.loc[labels, "mean"].to_numpy(dtype=float)
            lows = view.loc[labels, "ci95_lower"].to_numpy(dtype=float)
            highs = view.loc[labels, "ci95_upper"].to_numpy(dtype=float)
            x = np.arange(len(labels))
            axis.errorbar(
                x,
                means,
                yerr=np.vstack([means - lows, highs - means]),
                fmt="o",
                capsize=4,
            )
            axis.set_xticks(x, labels, rotation=35, ha="right")
        axis.set_title(title)
        axis.set_ylim(0, 1 if metric_name == "heldout_attack_recall" else max(
            0.06, float(metrics["test_normal_fpr"].max()) * 1.1
        ))
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("LOAFO family-level means and bootstrap intervals (no PCA)")
    fig.tight_layout()
    fig.savefig(figure_dir / "family_level_uncertainty.png", dpi=180)
    plt.close(fig)

    per_attack["pca"] = per_attack["pca"].astype(str).str.casefold().map({"true": True, "false": False})
    if "is_heldout" in per_attack:
        heldout_rows = per_attack[
            per_attack["is_heldout"].astype(str).str.casefold().isin({"true", "1"})
        ].copy()
    else:
        heldout_rows = per_attack.iloc[0:0].copy()
    recall_ci_rows: list[dict[str, object]] = []
    for row in heldout_rows.itertuples(index=False):
        successes = int(round(float(row.recall) * int(row.support)))
        lower, upper = _wilson_interval(successes, int(row.support))
        recall_ci_rows.append(
            {
                "heldout_family": row.heldout_family,
                "model": row.model,
                "pca": bool(row.pca),
                "support": int(row.support),
                "recall": float(row.recall),
                "ci95_lower": lower,
                "ci95_upper": upper,
            }
        )
    pd.DataFrame(recall_ci_rows).to_csv(output_dir / "per_attack_recall_confidence_intervals.csv", index=False)

    comparison_pairs = [
        ("RandomForest", "IsolationForest"),
        ("IsolationForest", "OneClassSVM"),
        ("IsolationForest", "LocalOutlierFactor"),
        ("RandomForest", "XGBoost"),
    ]
    # The same official-test normal rows are scored in every LOAFO run, so paired
    # inference is restricted to per-family held-out-attack recall.
    test_metrics = ["heldout_attack_recall"]
    paired_rows: list[dict[str, object]] = []
    for metric_name in test_metrics:
        raw_test_rows: list[dict[str, object]] = []
        base = metrics[metrics["pca"] == False]
        for model_a, model_b in comparison_pairs:
            pivot = base[base["model"].isin([model_a, model_b])].pivot(
                index="heldout_family", columns="model", values=metric_name
            )
            if model_a not in pivot or model_b not in pivot:
                continue
            paired = pivot[[model_a, model_b]].dropna()
            differences = (paired[model_a] - paired[model_b]).to_numpy(dtype=float)
            raw_test_rows.append(
                {
                    "metric": metric_name,
                    "model_a": model_a,
                    "model_b": model_b,
                    "n_paired_families": int(len(differences)),
                    "mean_difference_a_minus_b": float(np.mean(differences)) if len(differences) else np.nan,
                    "median_difference_a_minus_b": float(np.median(differences)) if len(differences) else np.nan,
                    "exact_p_value": _paired_sign_flip_pvalue(differences),
                }
            )
        adjusted = _holm_adjust([float(row["exact_p_value"]) for row in raw_test_rows])
        for row, adjusted_p in zip(raw_test_rows, adjusted):
            row["holm_adjusted_p_value"] = adjusted_p
            paired_rows.append(row)
    pd.DataFrame(paired_rows).to_csv(output_dir / "paired_family_comparisons.csv", index=False)

    if feature_shift_path is not None and feature_shift_path.exists():
        shift = pd.read_csv(feature_shift_path)
        required_shift_columns = {"heldout_family", "mean_feature_psi"}
        if required_shift_columns.issubset(shift.columns):
            primary = metrics[(metrics["pca"] == False) & metrics["model"].isin(primary_models)]
            joined = primary.merge(shift, on="heldout_family", how="inner")
            association_rows: list[dict[str, object]] = []
            for model in primary_models:
                subset = joined[joined["model"] == model]
                x = subset["mean_feature_psi"].to_numpy(dtype=float)
                y = subset["heldout_attack_recall"].to_numpy(dtype=float)
                valid = np.isfinite(x) & np.isfinite(y)
                x, y = x[valid], y[valid]
                if len(x) >= 4 and np.unique(x).size > 1 and np.unique(y).size > 1:
                    rho = float(spearmanr(x, y).statistic)
                else:
                    rho = np.nan
                lower, upper = _bootstrap_spearman_interval(
                    x,
                    y,
                    replicates,
                    seed + primary_models.index(model),
                )
                association_rows.append(
                    {
                        "model": model,
                        "n_attack_family_holdouts": int(len(x)),
                        "spearman_shift_recall_rho": rho,
                        "bootstrap_ci95_lower": lower,
                        "bootstrap_ci95_upper": upper,
                        "interpretation": "exploratory_descriptive_only",
                    }
                )
            associations = pd.DataFrame(association_rows)
            associations.to_csv(
                output_dir / "feature_shift_recall_association.csv", index=False
            )

            fig, ax = plt.subplots(figsize=(8, 6))
            for model in primary_models:
                subset = joined[joined["model"] == model]
                if not subset.empty:
                    ax.scatter(
                        subset["mean_feature_psi"],
                        subset["heldout_attack_recall"],
                        label=model,
                        alpha=0.8,
                    )
            ax.set_xlabel("Mean per-feature PSI (training-defined bins)")
            ax.set_ylabel("Held-out-family recall")
            ax.set_title("Exploratory feature shift and held-out recall (no PCA)")
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.25)
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(figure_dir / "feature_shift_vs_heldout_recall.png", dpi=180)
            plt.close(fig)
        else:
            raise ValueError(
                "Feature-shift table must contain heldout_family and mean_feature_psi"
            )
    if bool(config.get("run_shap_ablation", False)):
        _analyze_importance_weighted_shift(
            metrics,
            feature_shift_detail_path,
            shap_importance_path,
            output_dir,
            replicates,
            seed,
        )
    print(f"Wrote family-level intervals and paired tests under {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("reports/tables/metrics.csv"))
    parser.add_argument("--per-attack", type=Path, default=Path("reports/tables/per_attack_recall.csv"))
    parser.add_argument("--config", type=Path, default=Path("reports/run_config.json"))
    parser.add_argument(
        "--feature-shift",
        type=Path,
        default=Path("reports/tables/feature_shift_summary.csv"),
        help="Optional training-defined PSI summary created by run_experiments.py",
    )
    parser.add_argument(
        "--feature-shift-by-feature",
        type=Path,
        default=Path("reports/tables/feature_shift_by_feature.csv"),
        help="Optional per-feature PSI table for the SHAP-weighted shift analysis",
    )
    parser.add_argument(
        "--shap-feature-importance",
        type=Path,
        default=Path("reports/tables/shap_feature_importance.csv"),
        help="Optional fitting-only Random Forest TreeSHAP feature ranking",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/tables"))
    args = parser.parse_args()
    analyze_results(
        args.metrics,
        args.per_attack,
        args.output_dir,
        args.config,
        args.feature_shift,
        args.feature_shift_by_feature,
        args.shap_feature_importance,
    )


if __name__ == "__main__":
    main()
