"""Leakage-aware leave-one-attack-family-out experiment runner."""

from __future__ import annotations

import json
import hashlib
import importlib.metadata
import math
import os
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp
import sklearn
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from .data import inspect_dataset, inspect_quality, load_partitions
from .runtime import effective_n_jobs, limit_threadpools, parallelism_metadata
from .shift import feature_shift


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _feature_frame(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    target = config["target_column"].lower()
    family = config["family_column"].lower()
    drop = {str(column).strip().lower() for column in config.get("drop_columns", [])}
    columns = [column for column in frame.columns if column not in ({target, family} | drop)]
    return frame.loc[:, columns]


def _make_preprocessor(X_fit: pd.DataFrame, pca_arm: bool) -> ColumnTransformer:
    numeric = [column for column in X_fit.columns if is_numeric_dtype(X_fit[column].dtype)]
    categorical = [column for column in X_fit.columns if column not in numeric]
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        # Scaling helps distance-based novelty methods and logistic regression.
        # Tree models are effectively invariant to this monotone transform.
        numeric_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical))
    if not transformers:
        raise ValueError("No usable feature columns remain after exclusions")
    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.3)


def _dense_for_pca(matrix: Any, max_gb: float, label: str) -> np.ndarray:
    if sp.issparse(matrix):
        required_gb = matrix.shape[0] * matrix.shape[1] * np.dtype(np.float64).itemsize / (1024**3)
        if required_gb > max_gb:
            raise MemoryError(
                f"PCA arm needs about {required_gb:.2f} GiB to densify {label}, above "
                f"max_pca_dense_gb={max_gb}. Raise that limit only if the machine has room."
            )
        return matrix.toarray()
    array = np.asarray(matrix)
    required_gb = array.size * array.dtype.itemsize / (1024**3)
    if required_gb > max_gb:
        raise MemoryError(
            f"PCA arm {label} is about {required_gb:.2f} GiB, above "
            f"max_pca_dense_gb={max_gb}. Raise that limit only if the machine has room."
        )
    return array


def _score(model: Any, model_name: str, matrix: Any) -> np.ndarray:
    if model_name in {"DecisionTree", "ExtraTrees", "XGBoost", "LogisticRegression"} or model_name.startswith(
        "RandomForest"
    ):
        positive_index = int(np.flatnonzero(model.classes_ == 1)[0])
        return model.predict_proba(matrix)[:, positive_index]
    if model_name in {"IsolationForest", "LocalOutlierFactor"}:
        # Both estimators return smaller scores for more anomalous rows.
        return -model.score_samples(matrix)
    if model_name == "OneClassSVM":
        # A positive decision value means inlier; reverse it so high means anomalous.
        return -model.decision_function(matrix)
    raise ValueError(f"Unknown model score convention: {model_name}")


class _PeakRSSSampler:
    """Sample process RSS during a fit/score operation; report peak and increase."""

    def __init__(self, interval_seconds: float = 0.05) -> None:
        self.interval_seconds = interval_seconds
        self.process = psutil.Process()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.baseline_bytes = 0
        self.peak_bytes = 0

    def _sample(self) -> None:
        while not self.stop_event.wait(self.interval_seconds):
            try:
                self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
            except psutil.Error:
                return

    def __enter__(self) -> "_PeakRSSSampler":
        self.baseline_bytes = self.process.memory_info().rss
        self.peak_bytes = self.baseline_bytes
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        try:
            self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
        except psutil.Error:
            pass

    @property
    def peak_gb(self) -> float:
        return self.peak_bytes / (1024**3)

    @property
    def increase_gb(self) -> float:
        return max(0, self.peak_bytes - self.baseline_bytes) / (1024**3)


def _supervised_models(config: dict[str, Any]) -> list[tuple[str, Any]]:
    seed = int(config["seed"])
    n_jobs = effective_n_jobs(config)
    trees = int(config.get("random_forest_trees", 300))
    models: list[tuple[str, Any]] = [
        (
            "DecisionTree",
            DecisionTreeClassifier(
                class_weight="balanced",
                min_samples_leaf=int(config.get("decision_tree_min_samples_leaf", 2)),
                random_state=seed,
            ),
        ),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=trees,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=n_jobs,
                random_state=seed,
            ),
        ),
        (
            "ExtraTrees",
            ExtraTreesClassifier(
                n_estimators=trees,
                max_features="sqrt",
                class_weight="balanced",
                n_jobs=n_jobs,
                random_state=seed,
            ),
        ),
        (
            "LogisticRegression",
            LogisticRegression(
                class_weight="balanced",
                max_iter=int(config.get("logistic_regression_max_iter", 1000)),
                solver="lbfgs",
                n_jobs=n_jobs,
                random_state=seed,
            ),
        ),
    ]
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise ImportError(
            "XGBoost is part of the configured model suite. Install project dependencies "
            "with `python -m pip install -r requirements.txt`."
        ) from error
    models.append(
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=int(config.get("xgboost_trees", 300)),
                max_depth=int(config.get("xgboost_max_depth", 6)),
                learning_rate=float(config.get("xgboost_learning_rate", 0.1)),
                subsample=float(config.get("xgboost_subsample", 0.8)),
                colsample_bytree=float(config.get("xgboost_colsample_bytree", 0.8)),
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=n_jobs,
                random_state=seed,
                verbosity=0,
            ),
        )
    )
    return models


def _random_forest(config: dict[str, Any]) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=int(config.get("random_forest_trees", 300)),
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=effective_n_jobs(config),
        random_state=int(config["seed"]),
    )


def _shap_feature_ranking(
    model: RandomForestClassifier,
    transformed_fit: Any,
    raw_feature_names: list[str],
    expanded_feature_names: list[str],
    config: dict[str, Any],
) -> list[tuple[str, float]]:
    """Rank original columns by grouped mean absolute TreeSHAP value."""
    try:
        import shap
    except Exception as error:
        raise ImportError(
            "SHAP is enabled but could not be imported "
            f"({type(error).__name__}: {error}). Install project dependencies with "
            "`python -m pip install -r requirements.txt` and verify the configured "
            "NumPy/Numba versions are compatible."
        ) from error

    rng = np.random.default_rng(int(config["seed"]))
    sample_count = min(int(config.get("shap_sample_rows", 500)), transformed_fit.shape[0])
    sample_indices = np.sort(rng.choice(transformed_fit.shape[0], sample_count, replace=False))
    sample = transformed_fit[sample_indices]
    if sp.issparse(sample):
        sample = sample.toarray()
    sample = np.asarray(sample, dtype=np.float32)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(sample, check_additivity=False)
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1] if values.shape[-1] > 1 else values[:, :, 0]
    if values.ndim != 2 or values.shape[1] != len(model.feature_importances_):
        raise ValueError(f"Unexpected SHAP array shape: {values.shape}")

    group_for_column: list[str] = []
    for expanded in expanded_feature_names:
        feature = str(expanded).split("__", 1)[-1]
        matches = [name for name in raw_feature_names if feature == name or feature.startswith(name + "_")]
        group_for_column.append(max(matches, key=len) if matches else feature)
    grouped: dict[str, float] = {name: 0.0 for name in raw_feature_names}
    grouped_indices: dict[str, list[int]] = {}
    for index, group in enumerate(group_for_column):
        grouped_indices.setdefault(group, []).append(index)
    for group, columns in grouped_indices.items():
        grouped[group] = float(np.abs(values[:, columns]).sum(axis=1).mean())
    return sorted(grouped.items(), key=lambda item: (-item[1], item[0]))


def _threshold_for_fpr(normal_scores: np.ndarray, target_fpr: float) -> float:
    """Choose the lowest threshold whose empirical normal FPR does not exceed target."""
    values = np.asarray(normal_scores, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Cannot calibrate the alert threshold without normal validation rows")
    if not 0 < target_fpr < 1:
        raise ValueError("target_validation_fpr must be strictly between 0 and 1")
    # A strict empirical cap is more defensible than a quantile that can overshoot
    # when several validation scores are tied.
    allowed_false_alarms = int(math.floor(target_fpr * values.size))
    descending = np.sort(values)[::-1]
    if allowed_false_alarms == 0:
        return float(np.nextafter(descending[0], np.inf))
    cutoff = descending[allowed_false_alarms]
    return float(np.nextafter(cutoff, np.inf))


def _split_fit_validation(
    candidate: pd.DataFrame, family_column: str, target_column: str, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    validation_size = float(config.get("validation_size", 0.2))
    if not 0 < validation_size < 0.5:
        raise ValueError("validation_size must be greater than 0 and less than 0.5")
    indices = np.arange(len(candidate))
    family_strata = candidate[family_column].astype(str)
    family_counts = family_strata.value_counts()
    fold_count = int(round(1.0 / validation_size))
    if fold_count >= 2 and math.isclose(1.0 / fold_count, validation_size, abs_tol=0.02):
        feature_rows = _feature_frame(candidate, config)
        groups = pd.util.hash_pandas_object(feature_rows, index=False).to_numpy(dtype=np.uint64)
        splitter = StratifiedGroupKFold(
            n_splits=fold_count, shuffle=True, random_state=int(config["seed"])
        )
        try:
            fit_indices, validation_indices = next(
                splitter.split(indices, family_strata.to_numpy(), groups=groups)
            )
            strategy = f"stratified_group_{fold_count}_fold"
        except ValueError:
            fit_indices = validation_indices = None
    else:
        fit_indices = validation_indices = None

    if fit_indices is None or validation_indices is None:
        validation_count = int(math.ceil(len(candidate) * validation_size))
        fit_count = len(candidate) - validation_count
        if (
            len(family_counts) > 1
            and int(family_counts.min()) >= 2
            and validation_count >= len(family_counts)
            and fit_count >= len(family_counts)
        ):
            stratify: pd.Series | None = family_strata
            strategy = "attack_family_train_test_fallback"
        else:
            binary = candidate[target_column].astype(int)
            binary_counts = binary.value_counts()
            if (
                len(binary_counts) > 1
                and int(binary_counts.min()) >= 2
                and validation_count >= len(binary_counts)
                and fit_count >= len(binary_counts)
            ):
                stratify = binary
                strategy = "binary_label_train_test_fallback"
            else:
                stratify = None
                strategy = "unstratified_rare_class_fallback"
        fit_indices, validation_indices = train_test_split(
            indices,
            test_size=validation_size,
            random_state=int(config["seed"]),
            stratify=stratify,
        )
    fit = candidate.iloc[fit_indices].reset_index(drop=True)
    validation = candidate.iloc[validation_indices].reset_index(drop=True)
    if not (validation[family_column] == "Normal").any():
        raise ValueError("Validation split contains no normal traffic for FPR calibration")
    if not (fit[target_column] == 0).any():
        raise ValueError("Fitting split contains no normal traffic for Isolation Forest")
    if not (fit[target_column] == 1).any():
        raise ValueError("Fitting split contains no known attacks for Random Forest")
    return fit, validation, strategy


def _metric_rows(
    *,
    heldout: str,
    model_name: str,
    pca_enabled: bool,
    threshold: float,
    val_scores: np.ndarray,
    val_families: pd.Series,
    test_scores: np.ndarray,
    test: pd.DataFrame,
    family_column: str,
    target_column: str,
    target_fpr: float,
    inference_seconds: float,
    scoring_seconds: float,
    training_seconds: float,
    preprocessing_fit_seconds: float,
    validation_strategy: str,
    input_dimension: int,
    model_dimension: int,
    pca_components: int | None,
    pca_variance_retained: float | None,
    fit_record_count: int,
    validation_record_count: int,
    novelty_fit_normal_records: int | None,
    training_peak_rss_gb: float,
    training_peak_rss_increase_gb: float,
    inference_peak_rss_gb: float,
    inference_peak_rss_increase_gb: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    val_normals = val_families.eq("Normal").to_numpy()
    validation_fpr = float(np.mean(val_scores[val_normals] >= threshold))
    test_families = test[family_column].astype(str).to_numpy()
    y_true = test[target_column].astype(int).to_numpy()
    y_pred = (test_scores >= threshold).astype(int)
    normal_mask = test_families == "Normal"
    heldout_mask = test_families == heldout
    familiar_mask = (test_families != "Normal") & ~heldout_mask
    holdout_normal_mask = normal_mask | heldout_mask
    metric = {
        "heldout_family": heldout,
        "model": model_name,
        "pca": pca_enabled,
        "threshold": threshold,
        "target_validation_fpr": target_fpr,
        "validation_normal_fpr": validation_fpr,
        "test_normal_fpr": float(np.mean(y_pred[normal_mask] == 1)) if normal_mask.any() else np.nan,
        "heldout_attack_recall": float(np.mean(y_pred[heldout_mask] == 1)) if heldout_mask.any() else np.nan,
        "heldout_attack_support": int(heldout_mask.sum()),
        "familiar_attack_recall": float(np.mean(y_pred[familiar_mask] == 1)) if familiar_mask.any() else np.nan,
        "familiar_attack_support": int(familiar_mask.sum()),
        "attack_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "average_precision_all_attacks": float(average_precision_score(y_true, test_scores)),
        "average_precision_heldout_vs_normal": float(
            average_precision_score(y_true[holdout_normal_mask], test_scores[holdout_normal_mask])
        ),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "test_records": int(len(test)),
        "fit_records": fit_record_count,
        "validation_records": validation_record_count,
        "novelty_fit_normal_records": novelty_fit_normal_records,
        # Retain this legacy column so the first pilot output remains easy to compare.
        "isolation_forest_fit_normal_records": novelty_fit_normal_records,
        "normal_test_support": int(normal_mask.sum()),
        "validation_normal_support": int(val_normals.sum()),
        "validation_split_strategy": validation_strategy,
        "input_feature_count": int(input_dimension),
        "model_feature_count": int(model_dimension),
        "pca_components": pca_components,
        "pca_variance_retained": pca_variance_retained,
        "training_seconds": training_seconds,
        "preprocessing_fit_seconds": preprocessing_fit_seconds,
        "inference_seconds_including_transform": inference_seconds,
        "inference_ms_per_1000_records": inference_seconds / max(len(test), 1) * 1_000_000,
        "estimator_scoring_seconds": scoring_seconds,
        "training_peak_rss_gb": training_peak_rss_gb,
        "training_peak_rss_increase_gb": training_peak_rss_increase_gb,
        "inference_peak_rss_gb": inference_peak_rss_gb,
        "inference_peak_rss_increase_gb": inference_peak_rss_increase_gb,
        "memory_sampling_scope": (
            "50ms sampled process RSS during estimator fit/score; transformed matrices resident"
        ),
    }
    family_rows: list[dict[str, Any]] = []
    for family in sorted(set(test_families) - {"Normal"}):
        mask = test_families == family
        family_rows.append(
            {
                "heldout_family": heldout,
                "model": model_name,
                "pca": pca_enabled,
                "attack_family": family,
                "is_heldout": family == heldout,
                "support": int(mask.sum()),
                "recall": float(np.mean(y_pred[mask] == 1)),
            }
        )
    return metric, family_rows


def _run_variant(
    fit: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    heldout: str,
    validation_strategy: str,
    config: dict[str, Any],
    variant_pca: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    target = config["target_column"].lower()
    family = config["family_column"].lower()
    X_fit_df = _feature_frame(fit, config)
    X_val_df = _feature_frame(validation, config)
    X_test_df = _feature_frame(test, config)
    y_fit = fit[target].astype(int).to_numpy()
    normal_fit_indices = np.flatnonzero(y_fit == 0)
    anomaly_cap = int(config.get("anomaly_training_cap", 5000))
    if anomaly_cap < 2:
        raise ValueError("anomaly_training_cap must be at least 2")
    if len(normal_fit_indices) > anomaly_cap:
        rng = np.random.default_rng(int(config["seed"]))
        normal_fit_indices = np.sort(
            rng.choice(normal_fit_indices, size=anomaly_cap, replace=False)
        )

    preprocessor = _make_preprocessor(X_fit_df, variant_pca)
    preprocessing_started = time.perf_counter()
    X_fit = preprocessor.fit_transform(X_fit_df)
    preprocessing_fit_seconds = time.perf_counter() - preprocessing_started
    X_val = preprocessor.transform(X_val_df)
    pca: PCA | None = None
    pca_fit_seconds = 0.0
    if variant_pca:
        max_dense = float(config.get("max_pca_dense_gb", 4.0))
        X_fit = _dense_for_pca(X_fit, max_dense, "fitting matrix")
        X_val = _dense_for_pca(X_val, max_dense, "validation matrix")
        pca = PCA(n_components=float(config.get("pca_variance", 0.95)), svd_solver="full")
        started = time.perf_counter()
        X_fit = pca.fit_transform(X_fit)
        pca_fit_seconds = time.perf_counter() - started
        X_val = pca.transform(X_val)

    model_dimensions = int(X_fit.shape[1])
    pca_components = int(pca.n_components_) if pca is not None else None
    variance_retained = float(np.sum(pca.explained_variance_ratio_)) if pca is not None else None
    target_fpr = float(config["target_validation_fpr"])
    val_families = validation[family].astype(str).reset_index(drop=True)
    val_normal_mask = val_families.eq("Normal").to_numpy()

    # Include feature transformation, optional PCA projection, and estimator scoring
    # in the reported one-pass inference time.
    transform_started = time.perf_counter()
    X_test = preprocessor.transform(X_test_df)
    if pca is not None:
        X_test = pca.transform(_dense_for_pca(X_test, float(config.get("max_pca_dense_gb", 4.0)), "test matrix"))
    transform_seconds = time.perf_counter() - transform_started

    metric_rows: list[dict[str, Any]] = []
    family_rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []
    input_dimension = int(X_fit_df.shape[1])

    def evaluate_model(
        model_name: str,
        model: Any,
        model_fit_matrix: Any,
        model_validation_matrix: Any,
        model_test_matrix: Any,
        fit_targets: np.ndarray | None,
        novelty_fit_count: int | None,
        model_input_dimensions: int,
        model_transform_seconds: float,
        model_preprocessing_fit_seconds: float,
        model_pca_fit_seconds: float,
        model_pca_components: int | None,
        model_pca_variance_retained: float | None,
    ) -> Any:
        fit_memory = _PeakRSSSampler()
        with fit_memory:
            started = time.perf_counter()
            if fit_targets is None:
                model.fit(model_fit_matrix)
            elif model_name == "XGBoost":
                model.fit(
                    model_fit_matrix,
                    fit_targets,
                    sample_weight=compute_sample_weight("balanced", fit_targets),
                )
            else:
                model.fit(model_fit_matrix, fit_targets)
            model_fit_seconds = time.perf_counter() - started
        val_scores = _score(model, model_name, model_validation_matrix)
        threshold = _threshold_for_fpr(val_scores[val_normal_mask], target_fpr)
        inference_memory = _PeakRSSSampler()
        with inference_memory:
            scoring_started = time.perf_counter()
            test_scores = _score(model, model_name, model_test_matrix)
            scoring_seconds = time.perf_counter() - scoring_started
        metric, per_attack = _metric_rows(
            heldout=heldout,
            model_name=model_name,
            pca_enabled=variant_pca,
            threshold=threshold,
            val_scores=val_scores,
            val_families=val_families,
            test_scores=test_scores,
            test=test,
            family_column=family,
            target_column=target,
            target_fpr=target_fpr,
            inference_seconds=model_transform_seconds + scoring_seconds,
            scoring_seconds=scoring_seconds,
            training_seconds=(
                model_fit_seconds
                + model_preprocessing_fit_seconds
                + model_pca_fit_seconds
            ),
            preprocessing_fit_seconds=model_preprocessing_fit_seconds,
            validation_strategy=validation_strategy,
            input_dimension=model_input_dimensions,
            model_dimension=int(model_fit_matrix.shape[1]),
            pca_components=model_pca_components,
            pca_variance_retained=model_pca_variance_retained,
            fit_record_count=int(model_fit_matrix.shape[0]),
            validation_record_count=len(validation),
            novelty_fit_normal_records=novelty_fit_count,
            training_peak_rss_gb=fit_memory.peak_gb,
            training_peak_rss_increase_gb=fit_memory.increase_gb,
            inference_peak_rss_gb=inference_memory.peak_gb,
            inference_peak_rss_increase_gb=inference_memory.increase_gb,
        )
        metric["estimator_fit_status"] = int(getattr(model, "fit_status_", 0))
        metric_rows.append(metric)
        family_rows.extend(per_attack)
        return model

    def run_shap_ablation(rf_model: RandomForestClassifier) -> None:
        expanded_features = [str(name) for name in preprocessor.get_feature_names_out()]
        ranking = _shap_feature_ranking(
            rf_model,
            X_fit,
            list(X_fit_df.columns),
            expanded_features,
            config,
        )
        for rank_index, (feature_name, mean_abs_shap) in enumerate(ranking, start=1):
            importance_rows.append(
                {
                    "heldout_family": heldout,
                    "model": "RandomForest",
                    "feature": feature_name,
                    "mean_abs_shap": mean_abs_shap,
                    "rank": rank_index,
                    "shap_sample_rows": min(
                        int(config.get("shap_sample_rows", 500)), len(X_fit_df)
                    ),
                }
            )

        top_k = min(int(config.get("shap_top_k_features", 20)), len(ranking))
        bottom_k = min(int(config.get("shap_drop_bottom_k_features", 10)), len(ranking) - 1)
        top_features = {feature for feature, _ in ranking[:top_k]}
        kept_after_dropping_bottom = (
            {feature for feature, _ in ranking[:-bottom_k]}
            if bottom_k
            else {feature for feature, _ in ranking}
        )
        expanded_groups: list[str] = []
        raw_columns = list(X_fit_df.columns)
        for expanded in expanded_features:
            feature = expanded.split("__", 1)[-1]
            matches = [name for name in raw_columns if feature == name or feature.startswith(name + "_")]
            expanded_groups.append(max(matches, key=len) if matches else feature)

        for ablation_name, keep_features in (
            ("RandomForest_SHAP_TopK", top_features),
            ("RandomForest_SHAP_DropBottomK", kept_after_dropping_bottom),
        ):
            selected_indices = np.asarray(
                [index for index, group in enumerate(expanded_groups) if group in keep_features],
                dtype=int,
            )
            if selected_indices.size == 0:
                continue
            ablation_model = _random_forest(config)
            evaluate_model(
                ablation_name,
                ablation_model,
                X_fit[:, selected_indices],
                X_val[:, selected_indices],
                X_test[:, selected_indices],
                y_fit,
                None,
                len(keep_features),
                transform_seconds,
                preprocessing_fit_seconds,
                0.0,
                None,
                None,
            )

    supervised_models = _supervised_models(config)
    while supervised_models:
        model_name, model = supervised_models.pop(0)
        model = evaluate_model(
            model_name,
            model,
            X_fit,
            X_val,
            X_test,
            y_fit,
            None,
            input_dimension,
            transform_seconds,
            preprocessing_fit_seconds,
            pca_fit_seconds,
            pca_components,
            variance_retained,
        )
        if model_name == "RandomForest" and not variant_pca and bool(
            config.get("run_shap_ablation", True)
        ):
            run_shap_ablation(model)
        del model

    # A normal-only novelty detector must not inherit scaling, category vocabularies,
    # or PCA components learned from known attacks. Fit a separate representation
    # using exactly the same capped normal rows given to each detector.
    X_normal_fit_df = X_fit_df.iloc[normal_fit_indices].reset_index(drop=True)
    novelty_preprocessor = _make_preprocessor(X_normal_fit_df, variant_pca)
    novelty_preprocessing_started = time.perf_counter()
    X_normal_prepared = novelty_preprocessor.fit_transform(X_normal_fit_df)
    novelty_preprocessing_fit_seconds = time.perf_counter() - novelty_preprocessing_started
    X_val_novelty = novelty_preprocessor.transform(X_val_df)
    novelty_pca: PCA | None = None
    novelty_pca_fit_seconds = 0.0
    if variant_pca:
        max_dense = float(config.get("max_pca_dense_gb", 4.0))
        X_normal_prepared = _dense_for_pca(
            X_normal_prepared, max_dense, "normal-only fitting matrix"
        )
        X_val_novelty = _dense_for_pca(
            X_val_novelty, max_dense, "normal-only validation matrix"
        )
        novelty_pca = PCA(
            n_components=float(config.get("pca_variance", 0.95)), svd_solver="full"
        )
        started = time.perf_counter()
        X_normal_prepared = novelty_pca.fit_transform(X_normal_prepared)
        novelty_pca_fit_seconds = time.perf_counter() - started
        X_val_novelty = novelty_pca.transform(X_val_novelty)
        novelty_pca_components = int(novelty_pca.n_components_)
        novelty_variance_retained = float(np.sum(novelty_pca.explained_variance_ratio_))
    else:
        novelty_pca_components = None
        novelty_variance_retained = None
    novelty_test_transform_started = time.perf_counter()
    X_test_novelty = novelty_preprocessor.transform(X_test_df)
    if novelty_pca is not None:
        X_test_novelty = novelty_pca.transform(
            _dense_for_pca(
                X_test_novelty,
                float(config.get("max_pca_dense_gb", 4.0)),
                "normal-only test matrix",
            )
        )
    novelty_transform_seconds = time.perf_counter() - novelty_test_transform_started

    novelty_models: list[tuple[str, Any]] = [
        (
            "IsolationForest",
            IsolationForest(
                n_estimators=int(config.get("isolation_forest_trees", 300)),
                contamination="auto",
                max_samples="auto",
                n_jobs=effective_n_jobs(config),
                random_state=int(config["seed"]),
            ),
        ),
        (
            "OneClassSVM",
            OneClassSVM(
                kernel="rbf",
                gamma="scale",
                nu=float(config.get("one_class_svm_nu", 0.01)),
                cache_size=float(config.get("one_class_svm_cache_mb", 512)),
                max_iter=int(config.get("one_class_svm_max_iter", 2000)),
            ),
        ),
        (
            "LocalOutlierFactor",
            LocalOutlierFactor(
                n_neighbors=min(int(config.get("lof_neighbors", 35)), len(normal_fit_indices) - 1),
                novelty=True,
                contamination="auto",
                n_jobs=effective_n_jobs(config),
            ),
        ),
    ]
    while novelty_models:
        model_name, model = novelty_models.pop(0)
        evaluate_model(
            model_name,
            model,
            X_normal_prepared,
            X_val_novelty,
            X_test_novelty,
            None,
            int(len(normal_fit_indices)),
            input_dimension,
            novelty_transform_seconds,
            novelty_preprocessing_fit_seconds,
            novelty_pca_fit_seconds,
            novelty_pca_components,
            novelty_variance_retained,
        )
        del model

    return metric_rows, family_rows, importance_rows


def _save_plots(metrics: pd.DataFrame, output_dir: Path) -> None:
    if metrics.empty:
        return
    metrics = metrics.copy()
    core_models = [
        "DecisionTree",
        "RandomForest",
        "ExtraTrees",
        "XGBoost",
        "LogisticRegression",
        "IsolationForest",
        "OneClassSVM",
        "LocalOutlierFactor",
    ]
    metrics = metrics[metrics["model"].isin(core_models) & ~metrics["pca"].astype(bool)]
    if metrics.empty:
        return
    metrics["series"] = metrics["model"]
    families = metrics["heldout_family"].tolist()
    unique_families = list(dict.fromkeys(families))
    series = list(dict.fromkeys(metrics["series"].tolist()))
    width = 0.8 / max(len(series), 1)
    positions = np.arange(len(unique_families))

    for value, title, filename, ylabel in (
        ("heldout_attack_recall", "Held-out attack recall", "heldout_recall.png", "Recall"),
        ("test_normal_fpr", "False-positive rate on official test normals", "test_fpr.png", "FPR"),
    ):
        fig_width = max(10, len(unique_families) * 1.05)
        fig, ax = plt.subplots(figsize=(fig_width, 5.5))
        for index, label in enumerate(series):
            subset = metrics[metrics["series"] == label].set_index("heldout_family").reindex(unique_families)
            offset = (index - (len(series) - 1) / 2) * width
            ax.bar(positions + offset, subset[value].to_numpy(dtype=float), width, label=label)
        ax.set_xticks(positions, unique_families, rotation=35, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if value == "test_normal_fpr":
            upper = max(0.06, float(metrics[value].max()) * 1.1)
            ax.set_ylim(0, min(1.0, upper))
        else:
            ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(ncol=min(4, len(series)), frameon=False)
        fig.tight_layout()
        fig.savefig(output_dir / "figures" / filename, dpi=180)
        plt.close(fig)


def _save_pca_effect_plot(metrics: pd.DataFrame, output_dir: Path) -> None:
    if metrics.empty or not metrics["pca"].astype(bool).any():
        return
    core_models = ["RandomForest", "XGBoost", "IsolationForest", "OneClassSVM", "LocalOutlierFactor"]
    primary = metrics[metrics["model"].isin(core_models)]
    if primary.empty:
        return
    summary = (
        primary.groupby(["model", "pca"], as_index=False)[
            [
                "heldout_attack_recall",
                "test_normal_fpr",
                "training_seconds",
                "inference_ms_per_1000_records",
                "training_peak_rss_gb",
                "inference_peak_rss_gb",
            ]
        ]
        .mean()
    )
    model_order = [model for model in core_models if model in set(summary["model"])]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    positions = np.arange(len(model_order))
    width = 0.36
    panels = [
        ("heldout_attack_recall", "Mean held-out recall", "Rate"),
        ("test_normal_fpr", "Mean test-normal FPR", "Rate"),
        ("training_seconds", "Mean end-to-end training time", "Seconds"),
        ("inference_ms_per_1000_records", "Inference time per 1,000 records", "Milliseconds"),
        ("training_peak_rss_gb", "Peak process memory during training", "GiB"),
        ("inference_peak_rss_gb", "Peak process memory during inference", "GiB"),
    ]
    for axis, (metric_name, title, ylabel) in zip(axes.flat, panels):
        for condition_index, pca_enabled in enumerate((False, True)):
            subset = summary[summary["pca"].astype(bool) == pca_enabled].set_index("model")
            values = subset.reindex(model_order)[metric_name].to_numpy(dtype=float)
            axis.bar(
                positions + (condition_index - 0.5) * width,
                values,
                width,
                label="With PCA" if pca_enabled else "Without PCA",
            )
        axis.set_xticks(positions, model_order, rotation=35, ha="right")
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        if metric_name in {"heldout_attack_recall", "test_normal_fpr"}:
            axis.set_ylim(0, 1 if metric_name == "heldout_attack_recall" else max(
                0.06, float(summary[metric_name].max()) * 1.1
            ))
        else:
            axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Effect of PCA across the LOAFO model suite")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_dir / "figures" / "pca_effects.png", dpi=180)
    plt.close(fig)


def _run_experiments_impl(config: dict[str, Any], root: Path) -> None:
    root = Path(root)
    train_path = Path(config["train_csv"])
    test_path = Path(config["test_csv"])
    if not train_path.is_absolute():
        train_path = root / train_path
    if not test_path.is_absolute():
        test_path = root / test_path
    output_dir = Path(config.get("output_dir", "reports"))
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    (output_dir / "tables").mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)

    train, test, schema = load_partitions(train_path, test_path, config)
    tables = inspect_dataset(train, test, config)
    tables["counts"].to_csv(output_dir / "tables/dataset_counts.csv", index=False)
    tables["eligibility"].to_csv(output_dir / "tables/holdout_eligibility.csv", index=False)
    inspect_quality(train, test, config).to_csv(
        output_dir / "tables/data_quality.csv", index=False
    )
    eligibility = tables["eligibility"]
    eligible_families = eligibility.loc[eligibility["eligible"], "attack_family"].tolist()
    requested_holdouts = config.get("only_holdouts")
    if requested_holdouts:
        missing_holdouts = sorted(set(requested_holdouts) - set(eligible_families))
        if missing_holdouts:
            raise ValueError(f"Requested holdouts are not eligible in the data: {missing_holdouts}")
        eligible_families = [family_name for family_name in eligible_families if family_name in requested_holdouts]
    max_holdouts = config.get("max_holdout_families")
    if max_holdouts is not None:
        eligible_families = eligible_families[: int(max_holdouts)]
    if not eligible_families:
        raise ValueError("No eligible attack-family holdouts; inspect the partition counts and schema")

    portable_config = dict(config)
    portable_config["train_csv"] = train_path.name
    portable_config["test_csv"] = test_path.name
    (output_dir / "run_config.json").write_text(json.dumps(portable_config, indent=2) + "\n")
    metadata = {
        "run_status": "running",
        "python_version": sys.version,
        "software_versions": {
            package: importlib.metadata.version(package)
            for package in (
                "pandas",
                "numpy",
                "scikit-learn",
                "scipy",
                "imbalanced-learn",
                "xgboost",
                "shap",
                "psutil",
            )
        },
        "compute_environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "logical_cpu_count": os.cpu_count(),
            "scheduler_allocation": {
                name: os.environ[name]
                for name in (
                    "SLURM_CPUS_PER_TASK",
                    "SLURM_CPUS_ON_NODE",
                    "SLURM_JOB_CPUS_PER_NODE",
                    "SLURM_MEM_PER_CPU",
                    "SLURM_MEM_PER_NODE",
                    "SLURM_JOB_PARTITION",
                    "PBS_NCPUS",
                    "PBS_MEM",
                    "PBS_VMEM",
                    "LSB_DJOB_NUMPROC",
                    "LSB_DJOB_MEMLIMIT",
                )
                if name in os.environ
            },
            "thread_settings": {
                name: os.environ[name]
                for name in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
                if name in os.environ
            },
            "parallelism": parallelism_metadata(config),
        },
        "training_rows": len(train),
        "test_rows": len(test),
        "training_csv_sha256": _sha256(train_path),
        "test_csv_sha256": _sha256(test_path),
        "training_csv_name": train_path.name,
        "test_csv_name": test_path.name,
        "feature_columns": schema["feature_columns"],
        "excluded_columns_present": schema["excluded_columns"],
        "eligible_holdout_families": eligible_families,
        "seed": int(config["seed"]),
        "feature_shift_analysis": "training-defined-bin PSI; exploratory only",
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    target = config["target_column"].lower()
    family = config["family_column"].lower()
    metric_rows: list[dict[str, Any]] = []
    per_attack_rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []
    feature_shift_rows: list[dict[str, Any]] = []
    feature_shift_detail_rows: list[dict[str, Any]] = []
    for holdout_index, heldout in enumerate(eligible_families, start=1):
        candidate = train.loc[train[family] != heldout].reset_index(drop=True)
        fit, validation, split_strategy = _split_fit_validation(candidate, family, target, config)
        print(
            f"[{holdout_index}/{len(eligible_families)}] {heldout}: "
            f"fit={len(fit):,}, validation={len(validation):,}, test={len(test):,}; "
            f"split={split_strategy}"
        )
        variants = [False, True] if bool(config.get("run_pca", True)) else [False]
        for pca_enabled in variants:
            rows, attack_rows, shap_rows = _run_variant(
                fit,
                validation,
                test,
                heldout,
                split_strategy,
                config,
                pca_enabled,
            )
            metric_rows.extend(rows)
            per_attack_rows.extend(attack_rows)
            importance_rows.extend(shap_rows)
        # Compute the descriptive shift index only after predictions for this
        # holdout are complete. Bin edges/categories come exclusively from fit.
        heldout_test = test.loc[test[family].astype(str).eq(heldout)]
        shift_summary, shift_details = feature_shift(
            _feature_frame(fit, config),
            _feature_frame(heldout_test, config),
            heldout_family=heldout,
            numeric_bins=int(config.get("shift_numeric_bins", 10)),
            smoothing=float(config.get("shift_smoothing", 0.5)),
        )
        feature_shift_rows.append(shift_summary)
        feature_shift_detail_rows.extend(shift_details)
        pd.DataFrame(metric_rows).to_csv(output_dir / "tables/metrics.csv", index=False)
        pd.DataFrame(per_attack_rows).to_csv(output_dir / "tables/per_attack_recall.csv", index=False)
        if importance_rows:
            pd.DataFrame(importance_rows).to_csv(
                output_dir / "tables/shap_feature_importance.csv", index=False
            )
        pd.DataFrame(feature_shift_rows).to_csv(
            output_dir / "tables/feature_shift_summary.csv", index=False
        )
        pd.DataFrame(feature_shift_detail_rows).to_csv(
            output_dir / "tables/feature_shift_by_feature.csv", index=False
        )

    metrics = pd.DataFrame(metric_rows)
    summary_metrics = [
        "heldout_attack_recall",
        "test_normal_fpr",
        "familiar_attack_recall",
        "attack_precision",
        "average_precision_all_attacks",
        "average_precision_heldout_vs_normal",
        "macro_f1",
        "balanced_accuracy",
        "inference_ms_per_1000_records",
        "training_seconds",
        "preprocessing_fit_seconds",
        "training_peak_rss_gb",
        "training_peak_rss_increase_gb",
        "inference_peak_rss_gb",
        "inference_peak_rss_increase_gb",
    ]
    summary_rows: list[dict[str, Any]] = []
    for (model_name, pca_enabled), group in metrics.groupby(["model", "pca"], sort=True):
        row: dict[str, Any] = {
            "model": model_name,
            "pca": bool(pca_enabled),
            "holdout_runs": int(len(group)),
        }
        for column in summary_metrics:
            row[f"{column}_mean"] = float(group[column].mean())
            row[f"{column}_std"] = float(group[column].std(ddof=1)) if len(group) > 1 else np.nan
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(output_dir / "tables/summary_metrics.csv", index=False)
    _save_plots(metrics, output_dir)
    _save_pca_effect_plot(metrics, output_dir)
    metadata["run_status"] = "complete"
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Completed {len(eligible_families)} holdout families; reports saved under {output_dir}")


def run_experiments(config: dict[str, Any], root: Path) -> None:
    """Run LOAFO experiments with scheduler-aware CPU limits."""
    with limit_threadpools(config):
        _run_experiments_impl(config, root)
