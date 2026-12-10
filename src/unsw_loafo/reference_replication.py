"""Leakage-aware reproduction of Talukder et al.'s RO + SFE + PCA method.

The paper describes random oversampling, K-Means and Gaussian-mixture cluster
features, and PCA to ten components, but does not fully specify the cluster
count or how cluster outputs are encoded. This module records those choices as
an explicit, configurable adaptation rather than implying an exact reproduction.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from imblearn.over_sampling import RandomOverSampler

from .closed_set import _classifier, _confusion_rows, _metrics, _per_class_rows
from .data import load_partitions
from .runtime import limit_threadpools, parallelism_metadata


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _make_reference_preprocessor(X_fit: pd.DataFrame) -> Pipeline:
    """Mirror the paper's label encoding and standardization using fit rows only."""
    numeric = [column for column in X_fit.columns if pd.api.types.is_numeric_dtype(X_fit[column])]
    categorical = [column for column in X_fit.columns if column not in numeric]
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        transformers.append(
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median"))]), numeric)
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                                dtype=np.float64,
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )
    if not transformers:
        raise ValueError("The reference reproduction has no usable feature columns")
    columns = ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )
    return Pipeline([("columns", columns), ("standardize", StandardScaler())])


def _fit_sfe_pca(
    X_fit_raw: pd.DataFrame,
    y_fit: np.ndarray,
    X_eval_raw: pd.DataFrame,
    *,
    config: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], float, float]:
    """Fit RO, clustering meta-features and PCA on one training fold only."""
    started = time.perf_counter()
    preprocessor = _make_reference_preprocessor(X_fit_raw)
    X_fit = preprocessor.fit_transform(X_fit_raw)

    oversampler = RandomOverSampler(random_state=seed)
    X_balanced, y_balanced = oversampler.fit_resample(X_fit, y_fit)
    X_balanced = np.asarray(X_balanced, dtype=np.float64)

    cluster_cap = int(config.get("reference_cluster_fit_cap", 20000))
    configured_clusters = int(config.get("reference_sfe_clusters", 10))
    if cluster_cap < 2 or configured_clusters < 2:
        raise ValueError("reference_cluster_fit_cap and reference_sfe_clusters must be at least 2")
    rng = np.random.default_rng(seed)
    cluster_rows = min(cluster_cap, len(X_balanced))
    sample_indices = (
        np.sort(rng.choice(len(X_balanced), size=cluster_rows, replace=False))
        if cluster_rows < len(X_balanced)
        else np.arange(len(X_balanced))
    )
    cluster_fit = X_balanced[sample_indices]
    n_clusters = min(configured_clusters, len(cluster_fit))

    # The paper names K-Means and Gaussian Mixture clustering but does not
    # specify how their outputs become columns. Use one-hot hard assignments
    # for K-Means and component probabilities for the Gaussian mixture.
    kmeans = KMeans(
        n_clusters=n_clusters,
        n_init=int(config.get("reference_kmeans_n_init", 10)),
        max_iter=int(config.get("reference_kmeans_max_iter", 100)),
        random_state=seed,
    ).fit(cluster_fit)
    mixture = GaussianMixture(
        n_components=n_clusters,
        covariance_type=str(config.get("reference_gmm_covariance_type", "diag")),
        n_init=int(config.get("reference_gmm_n_init", 1)),
        max_iter=int(config.get("reference_gmm_max_iter", 100)),
        random_state=seed,
        reg_covar=float(config.get("reference_gmm_reg_covar", 1e-6)),
    ).fit(cluster_fit)

    def augment(matrix: np.ndarray) -> np.ndarray:
        assignments = kmeans.predict(matrix)
        hard_features = np.eye(n_clusters, dtype=np.float64)[assignments]
        soft_features = mixture.predict_proba(matrix)
        return np.column_stack((matrix, hard_features, soft_features))

    X_sfe_fit = augment(X_balanced)
    requested_components = int(config.get("reference_pca_components", 10))
    n_components = min(requested_components, X_sfe_fit.shape[1], X_sfe_fit.shape[0])
    if n_components < 1:
        raise ValueError("PCA has no valid components for the resampled fitting matrix")
    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=seed,
    )
    X_projected_fit = pca.fit_transform(X_sfe_fit)
    fit_representation_seconds = time.perf_counter() - started

    eval_transform_started = time.perf_counter()
    X_eval = np.asarray(preprocessor.transform(X_eval_raw), dtype=np.float64)
    X_sfe_eval = augment(X_eval)
    X_projected_eval = pca.transform(X_sfe_eval)
    eval_transform_seconds = time.perf_counter() - eval_transform_started
    details = {
        "fit_rows_before_oversampling": int(len(y_fit)),
        "fit_rows_after_oversampling": int(len(y_balanced)),
        "cluster_fit_rows": int(cluster_rows),
        "cluster_count": int(n_clusters),
        "sfe_added_features": int(2 * n_clusters),
        "pca_components": int(n_components),
        "pca_variance_retained": float(np.sum(pca.explained_variance_ratio_)),
    }
    return (
        X_projected_fit,
        X_projected_eval,
        np.asarray(y_balanced),
        details,
        fit_representation_seconds,
        eval_transform_seconds,
    )


def _run_reference_replication_impl(config: dict[str, Any], root: Path) -> None:
    """Run the paper-style closed-set RO + SFE + ten-component PCA benchmark."""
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
    output_dir = output_dir / "reference_replication"
    output_dir.mkdir(parents=True, exist_ok=True)

    train, test, schema = load_partitions(train_path, test_path, config)
    target = config["target_column"].lower()
    family = config["family_column"].lower()
    excluded = {str(column).strip().lower() for column in config.get("drop_columns", [])}
    excluded.update({target, family})
    feature_columns = [column for column in train.columns if column not in excluded]
    X_train = train.loc[:, feature_columns]
    X_test = test.loc[:, feature_columns]
    groups = pd.util.hash_pandas_object(X_train, index=False).to_numpy(dtype=np.uint64)

    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder().fit(train[family].astype(str))
    unknown_test_families = set(test[family].astype(str)) - set(label_encoder.classes_)
    if unknown_test_families:
        raise ValueError(
            "The closed-set reference track requires test families represented in training: "
            f"{sorted(unknown_test_families)}"
        )
    y_values = {
        "binary": train[target].astype(int).to_numpy(),
        "multiclass": label_encoder.transform(train[family].astype(str)),
    }
    y_test_values = {
        "binary": test[target].astype(int).to_numpy(),
        "multiclass": label_encoder.transform(test[family].astype(str)),
    }
    class_names = {
        "binary": ["Normal", "Attack"],
        "multiclass": list(label_encoder.classes_),
    }
    model_names = list(
        config.get(
            "reference_sfe_models",
            ["DecisionTree", "RandomForest", "ExtraTrees", "XGBoost"],
        )
    )
    fold_count = int(config.get("reference_sfe_folds", 5))
    if fold_count < 2:
        raise ValueError("reference_sfe_folds must be at least 2")

    resolved_config = dict(config)
    resolved_config["train_csv"] = train_path.name
    resolved_config["test_csv"] = test_path.name
    (output_dir / "run_config.json").write_text(json.dumps(resolved_config, indent=2) + "\n")
    metadata = {
        "run_status": "running",
        "python_version": sys.version,
        "platform": platform.platform(),
        "compute_environment": {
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
        "training_csv_sha256": _sha256(train_path),
        "test_csv_sha256": _sha256(test_path),
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "feature_columns": feature_columns,
        "excluded_columns_present": schema["excluded_columns"],
        "fold_count": fold_count,
        "models": model_names,
        "adaptations": {
            "categorical_encoding": "fit-fold ordinal encoding followed by standardization",
            "random_oversampling": "inside each fit fold, before clustering and PCA",
            "data_cleaning": "preserve official train/test partitions and all attack-family labels; audit duplicates but do not drop or merge rows",
            "leakage_control": "fit encoders, clusterers, and PCA on fit rows only; paper's described order places preprocessing before splitting, so this implementation moves learned steps inside each fold",
            "cluster_methods": "KMeans one-hot assignments and diagonal-GMM posterior probabilities",
            "cluster_count": int(config.get("reference_sfe_clusters", 10)),
            "cluster_fit_cap": int(config.get("reference_cluster_fit_cap", 20000)),
            "pca_components": int(config.get("reference_pca_components", 10)),
            "folds": f"stratified group {fold_count}-fold CV; exact repeated feature rows stay in one fold; paper reports ten folds",
            "official_test": "used once after full-training refit; no threshold or model tuning",
        },
        "software_versions": {
            package: importlib.metadata.version(package)
            for package in ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost")
        },
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    cv_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    for task in ("binary", "multiclass"):
        y = y_values[task]
        y_test = y_test_values[task]
        classes = class_names[task]
        splitter = StratifiedGroupKFold(
            n_splits=fold_count,
            shuffle=True,
            random_state=int(config["seed"]),
        )
        for fold, (fit_indices, validation_indices) in enumerate(
            splitter.split(X_train, y, groups=groups), start=1
        ):
            seed = int(config["seed"]) + fold
            fit_matrix, validation_matrix, y_balanced, details, representation_seconds, transform_seconds = _fit_sfe_pca(
                X_train.iloc[fit_indices],
                y[fit_indices],
                X_train.iloc[validation_indices],
                config=config,
                seed=seed,
            )
            for model_name in model_names:
                model = _classifier(
                    model_name,
                    task,
                    len(classes),
                    config,
                    balanced=False,
                )
                started = time.perf_counter()
                model.fit(fit_matrix, y_balanced)
                model_fit_seconds = time.perf_counter() - started
                inference_started = time.perf_counter()
                probabilities = model.predict_proba(validation_matrix)
                predictions = model.classes_[np.argmax(probabilities, axis=1)]
                inference_seconds = transform_seconds + time.perf_counter() - inference_started
                cv_rows.append(
                    {
                        "task": task,
                        "model": model_name,
                        "fold": fold,
                        "fit_rows": len(fit_indices),
                        "validation_rows": len(validation_indices),
                        "representation_seconds": representation_seconds,
                        "model_fit_seconds": model_fit_seconds,
                        "training_seconds": representation_seconds + model_fit_seconds,
                        "inference_seconds": inference_seconds,
                        "method": "RandomOverSampler + KMeans/GMM SFE + PCA",
                        **details,
                        **_metrics(task, y[validation_indices], predictions, probabilities),
                    }
                )
            pd.DataFrame(cv_rows).to_csv(
                output_dir / "reference_sfe_pca_cv_metrics.csv", index=False
            )
        # Final refit on the full official training partition, then score the
        # untouched official test partition once for this task/model suite.
        seed = int(config["seed"])
        X_projected, X_projected_test, y_balanced, final_details, representation_seconds, test_transform_seconds = _fit_sfe_pca(
            X_train,
            y,
            X_test,
            config=config,
            seed=seed,
        )
        for model_name in model_names:
            model = _classifier(
                model_name,
                task,
                len(classes),
                config,
                balanced=False,
            )
            started = time.perf_counter()
            model.fit(X_projected, y_balanced)
            training_seconds = time.perf_counter() - started + representation_seconds
            inference_started = time.perf_counter()
            probabilities = model.predict_proba(X_projected_test)
            predictions = model.classes_[np.argmax(probabilities, axis=1)]
            inference_seconds = test_transform_seconds + time.perf_counter() - inference_started
            test_rows.append(
                {
                    "task": task,
                    "model": model_name,
                    "method": "RandomOverSampler + KMeans/GMM SFE + PCA",
                    "train_rows": len(train),
                    "test_rows": len(test),
                    "training_seconds": training_seconds,
                    "inference_seconds": inference_seconds,
                    **final_details,
                    **_metrics(task, y_test, predictions, probabilities),
                }
            )
            confusion_rows.extend(
                _confusion_rows(
                    task,
                    model_name,
                    "random_over_sfe_pca",
                    y_test,
                    predictions,
                    classes,
                    "sfe_pca_10",
                )
            )
            per_class_rows.extend(
                _per_class_rows(
                    task,
                    model_name,
                    "random_over_sfe_pca",
                    y_test,
                    predictions,
                    classes,
                    "sfe_pca_10",
                )
            )
            pd.DataFrame(test_rows).to_csv(
                output_dir / "reference_sfe_pca_test_metrics.csv", index=False
            )
            pd.DataFrame(confusion_rows).to_csv(
                output_dir / "reference_sfe_pca_confusion_matrices.csv", index=False
            )
            pd.DataFrame(per_class_rows).to_csv(
                output_dir / "reference_sfe_pca_per_class_recall.csv", index=False
            )

    cv_frame = pd.DataFrame(cv_rows)
    cv_frame.to_csv(output_dir / "reference_sfe_pca_cv_metrics.csv", index=False)
    summary_metrics = [
        column
        for column in cv_frame.select_dtypes(include=[np.number]).columns
        if column not in {"fold", "fit_rows", "validation_rows"}
    ]
    summary = cv_frame.groupby(["task", "model"])[summary_metrics].agg(["mean", "std"]).reset_index()
    summary.columns = [
        f"{column[0]}_{column[1]}" if isinstance(column, tuple) and column[1]
        else str(column[0]) if isinstance(column, tuple) else str(column)
        for column in summary.columns
    ]
    summary.to_csv(output_dir / "reference_sfe_pca_cv_summary.csv", index=False)
    pd.DataFrame(test_rows).to_csv(output_dir / "reference_sfe_pca_test_metrics.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(
        output_dir / "reference_sfe_pca_confusion_matrices.csv", index=False
    )
    pd.DataFrame(per_class_rows).to_csv(
        output_dir / "reference_sfe_pca_per_class_recall.csv", index=False
    )
    metadata["run_status"] = "complete"
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        f"Completed RO + SFE + PCA reference reproduction across {fold_count} folds; "
        f"reports saved under {output_dir}"
    )


def run_reference_replication(config: dict[str, Any], root: Path) -> None:
    """Run the reproduction arm and persist Python warnings for review."""
    root = Path(root)
    output_dir = Path(config.get("output_dir", "reports"))
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir = output_dir / "reference_replication"
    output_dir.mkdir(parents=True, exist_ok=True)
    warning_rows: list[dict[str, Any]] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with limit_threadpools(config):
                    _run_reference_replication_impl(config, root)
            finally:
                warning_rows.extend(
                    {
                        "category": item.category.__name__,
                        "message": str(item.message),
                        "filename": item.filename,
                        "line": int(item.lineno),
                    }
                    for item in caught
                )
    finally:
        pd.DataFrame(
            warning_rows,
            columns=["category", "message", "filename", "line"],
        ).to_csv(output_dir / "run_warnings.csv", index=False)
        metadata_path = output_dir / "run_metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            metadata["warning_count"] = int(len(warning_rows))
            metadata["warnings_file"] = "run_warnings.csv"
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
