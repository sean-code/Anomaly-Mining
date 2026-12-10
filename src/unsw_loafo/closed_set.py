"""Closed-set binary/multiclass benchmarks and focused imbalance ablations."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from .data import load_partitions
from .pipeline import _make_preprocessor, _supervised_models
from .runtime import effective_n_jobs, limit_threadpools, parallelism_metadata


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SamplerNoSamplesError(ValueError):
    """A valid sampler condition where the algorithm cannot create examples."""


def _classifier(
    name: str,
    task: str,
    class_count: int,
    config: dict[str, Any],
    balanced: bool,
) -> Any:
    """Build one supervised estimator with a task-appropriate XGBoost objective."""
    if name != "XGBoost":
        candidates = dict(_supervised_models(config))
        model = candidates[name]
        if not balanced:
            if hasattr(model, "class_weight"):
                model.set_params(class_weight=None)
        return model

    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise ImportError(
            "XGBoost is required by the closed-set benchmark. Install the project "
            "dependencies with `python -m pip install -r requirements.txt`."
        ) from error
    xgb_options = {
        "n_estimators": int(config.get("xgboost_trees", 300)),
        "max_depth": int(config.get("xgboost_max_depth", 6)),
        "learning_rate": float(config.get("xgboost_learning_rate", 0.1)),
        "subsample": float(config.get("xgboost_subsample", 0.8)),
        "colsample_bytree": float(config.get("xgboost_colsample_bytree", 0.8)),
        "objective": "binary:logistic" if task == "binary" else "multi:softprob",
        "eval_metric": "logloss" if task == "binary" else "mlogloss",
        "tree_method": "hist",
        "n_jobs": effective_n_jobs(config),
        "random_state": int(config["seed"]),
        "verbosity": 0,
    }
    if task == "multiclass":
        xgb_options["num_class"] = class_count
    return XGBClassifier(**xgb_options)


def _imputation_values(frame: pd.DataFrame) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for column in frame.columns:
        series = frame[column]
        if is_numeric_dtype(series.dtype):
            median = series.median()
            values[column] = 0.0 if pd.isna(median) else float(median)
        else:
            mode = series.dropna().mode()
            values[column] = str(mode.iloc[0]) if not mode.empty else "__missing__"
    return values


def _apply_imputation(frame: pd.DataFrame, values: dict[str, Any]) -> pd.DataFrame:
    result = frame.copy()
    for column, value in values.items():
        result[column] = result[column].replace([np.inf, -np.inf], np.nan).fillna(value)
    return result


def _resample_training(
    X: pd.DataFrame,
    y: np.ndarray,
    strategy: str,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    if strategy in {"none", "class_weight"}:
        return X, y
    try:
        from imblearn.over_sampling import (
            ADASYN,
            BorderlineSMOTE,
            RandomOverSampler,
            SMOTE,
            SMOTENC,
        )
    except ImportError as error:
        raise ImportError(
            "Imbalanced-learn is required for resampling. Install project dependencies "
            "with `python -m pip install -r requirements.txt`."
        ) from error
    if strategy == "random_over":
        X_resampled, y_resampled = RandomOverSampler(random_state=seed).fit_resample(X, y)
        return pd.DataFrame(X_resampled, columns=X.columns), np.asarray(y_resampled)
    if strategy in {"smote", "borderline_smote", "adasyn"}:
        if not all(is_numeric_dtype(X[column].dtype) for column in X.columns):
            raise ValueError(
                f"{strategy} requires numeric continuous features; use "
                "feature_mode='numeric_continuous_no_ports'"
            )
        class_counts = pd.Series(y).value_counts()
        smallest_class = int(class_counts.min())
        if smallest_class < 2:
            raise ValueError(f"{strategy} requires at least two fitting rows in every class")
        neighbors = min(5, smallest_class - 1)
        # Synthetic-neighbor distances are scale-sensitive. Fit scaling on this
        # training fold only, synthesize in scaled space, then invert the scale.
        sampler_scaler = StandardScaler()
        scaled = sampler_scaler.fit_transform(X)
        if strategy == "smote":
            sampler = SMOTE(random_state=seed, k_neighbors=neighbors)
        elif strategy == "borderline_smote":
            sampler = BorderlineSMOTE(
                random_state=seed,
                k_neighbors=neighbors,
                m_neighbors=min(10, len(X) - 1),
            )
        else:
            sampler = ADASYN(random_state=seed, n_neighbors=neighbors)
        try:
            X_resampled_scaled, y_resampled = sampler.fit_resample(scaled, y)
        except ValueError as error:
            if strategy == "adasyn" and "No samples will be generated" in str(error):
                raise SamplerNoSamplesError(str(error)) from error
            raise
        X_resampled = sampler_scaler.inverse_transform(X_resampled_scaled)
        return pd.DataFrame(X_resampled, columns=X.columns), np.asarray(y_resampled)
    if strategy != "smotenc":
        raise ValueError(f"Unknown imbalance strategy: {strategy}")

    categorical = [column for column in X.columns if not is_numeric_dtype(X[column].dtype)]
    numeric = [column for column in X.columns if column not in categorical]
    if not categorical or not numeric:
        raise ValueError("SMOTENC requires at least one numeric and one categorical feature")
    class_counts = pd.Series(y).value_counts()
    smallest_class = int(class_counts.min())
    if smallest_class < 2:
        raise ValueError("SMOTENC requires at least two fitting rows in every class")
    sampler = SMOTENC(
        categorical_features=categorical,
        random_state=seed,
        k_neighbors=min(5, smallest_class - 1),
    )
    X_resampled, y_resampled = sampler.fit_resample(X, y)
    return pd.DataFrame(X_resampled, columns=X.columns), np.asarray(y_resampled)


def _select_imbalance_features(
    X: pd.DataFrame, feature_mode: str, config: dict[str, Any]
) -> pd.DataFrame:
    """Build sampler-specific representations without interpolating category codes."""
    categorical_numeric = {
        str(column).strip().lower()
        for column in config.get(
            "imbalance_categorical_numeric_columns",
            ["sport", "dsport", "is_ftp_login", "is_sm_ips_ports"],
        )
    }
    if feature_mode in {"mixed_no_ports", "numeric_continuous_no_ports"}:
        columns = [
            column for column in X.columns if str(column).lower() not in {"sport", "dsport"}
        ]
        result = X.loc[:, columns].copy()
        if feature_mode == "mixed_no_ports":
            for column in categorical_numeric & set(result.columns):
                result[column] = result[column].astype("string")
            return result
    elif feature_mode == "mixed":
        return X.copy()
    else:
        raise ValueError(f"Unknown imbalance feature mode: {feature_mode}")

    if feature_mode == "numeric_continuous_no_ports":
        columns = [
            column
            for column in result.columns
            if is_numeric_dtype(result[column].dtype)
            and str(column).lower() not in categorical_numeric
        ]
        if not columns:
            raise ValueError(
                "numeric_continuous_no_ports found no numeric continuous feature columns"
            )
        return result.loc[:, columns].copy()
    raise ValueError(f"Unknown imbalance feature mode: {feature_mode}")


def _fit_predict(
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    X_eval: pd.DataFrame,
    model_name: str,
    task: str,
    class_count: int,
    config: dict[str, Any],
    class_weight: bool,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    training_started = time.perf_counter()
    imputation = _imputation_values(X_fit)
    X_fit = _apply_imputation(X_fit, imputation)
    X_eval = _apply_imputation(X_eval, imputation)
    strategy = "class_weight" if class_weight else "none"
    X_fit, y_fit = _resample_training(X_fit, y_fit, strategy, int(config["seed"]))
    preprocessor = _make_preprocessor(X_fit, pca_arm=False)
    X_fit_matrix = preprocessor.fit_transform(X_fit)
    model = _classifier(model_name, task, class_count, config, balanced=class_weight)
    if model_name == "XGBoost" and class_weight:
        model.fit(X_fit_matrix, y_fit, sample_weight=compute_sample_weight("balanced", y_fit))
    else:
        model.fit(X_fit_matrix, y_fit)
    fit_seconds = time.perf_counter() - training_started
    predict_started = time.perf_counter()
    X_eval_matrix = preprocessor.transform(X_eval)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_eval_matrix)
        predictions = model.classes_[np.argmax(scores, axis=1)]
    else:
        scores = model.decision_function(X_eval_matrix)
        predictions = model.predict(X_eval_matrix)
    prediction_seconds = time.perf_counter() - predict_started
    return np.asarray(predictions), np.asarray(scores), fit_seconds, prediction_seconds


def _fit_imbalance_variant(
    X_fit_raw: pd.DataFrame,
    y_fit_raw: np.ndarray,
    X_eval_raw: pd.DataFrame,
    model_name: str,
    strategy: str,
    feature_mode: str,
    class_count: int,
    config: dict[str, Any],
    sampler_seed: int,
) -> tuple[np.ndarray | None, np.ndarray | None, float, float, int, int, str]:
    """Fit one resampling variant with all learned steps confined to its fit rows."""
    training_started = time.perf_counter()
    X_fit = _select_imbalance_features(X_fit_raw, feature_mode, config)
    X_eval = _select_imbalance_features(X_eval_raw, feature_mode, config)
    imputation = _imputation_values(X_fit)
    X_fit = _apply_imputation(X_fit, imputation)
    X_eval = _apply_imputation(X_eval, imputation)
    class_weight = strategy == "class_weight"

    try:
        X_resampled, y_resampled = _resample_training(
            X_fit, y_fit_raw, strategy, sampler_seed
        )
    except SamplerNoSamplesError:
        return (
            None,
            None,
            np.nan,
            np.nan,
            len(y_fit_raw),
            int(X_fit.shape[1]),
            "no_samples_generated",
        )
    preprocessor = _make_preprocessor(X_resampled, pca_arm=False)
    X_fit_matrix = preprocessor.fit_transform(X_resampled)
    model = _classifier(
        model_name,
        "multiclass",
        class_count,
        config,
        balanced=class_weight,
    )
    if model_name == "XGBoost" and class_weight:
        model.fit(
            X_fit_matrix,
            y_resampled,
            sample_weight=compute_sample_weight("balanced", y_resampled),
        )
    else:
        model.fit(X_fit_matrix, y_resampled)
    training_seconds = time.perf_counter() - training_started

    prediction_started = time.perf_counter()
    X_eval_matrix = preprocessor.transform(X_eval)
    probabilities = model.predict_proba(X_eval_matrix)
    predictions = model.classes_[np.argmax(probabilities, axis=1)]
    inference_seconds = time.perf_counter() - prediction_started
    return (
        np.asarray(predictions),
        np.asarray(probabilities),
        training_seconds,
        inference_seconds,
        len(y_resampled),
        int(X_fit_matrix.shape[1]),
        "ok" if len(y_resampled) > len(y_fit_raw) or strategy in {"none", "class_weight"} else "no_new_samples_generated",
    )


def _metrics(task: str, y_true: np.ndarray, pred: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    result = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
    }
    if task == "binary":
        positive_score = scores[:, 1] if scores.ndim == 2 else scores
        result.update(
            {
                "precision": float(precision_score(y_true, pred, zero_division=0)),
                "recall": float(recall_score(y_true, pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_true, positive_score)),
                "pr_auc": float(average_precision_score(y_true, positive_score)),
            }
        )
    return result


def _confusion_rows(
    task: str,
    model: str,
    strategy: str,
    true_values: np.ndarray,
    predictions: np.ndarray,
    classes: list[str],
    feature_mode: str = "mixed",
) -> list[dict[str, Any]]:
    labels = list(range(len(classes)))
    matrix = confusion_matrix(true_values, predictions, labels=labels)
    return [
        {
            "task": task,
            "model": model,
            "imbalance_strategy": strategy,
            "feature_mode": feature_mode,
            "actual_class": classes[actual],
            "predicted_class": classes[predicted],
            "records": int(matrix[actual, predicted]),
        }
        for actual in range(len(classes))
        for predicted in range(len(classes))
    ]


def _per_class_rows(
    task: str,
    model: str,
    strategy: str,
    true_values: np.ndarray,
    predictions: np.ndarray,
    classes: list[str],
    feature_mode: str = "mixed",
) -> list[dict[str, Any]]:
    matrix = confusion_matrix(true_values, predictions, labels=list(range(len(classes))))
    rows: list[dict[str, Any]] = []
    for class_index, class_name in enumerate(classes):
        support = int(matrix[class_index, :].sum())
        rows.append(
            {
                "task": task,
                "model": model,
                "imbalance_strategy": strategy,
                "feature_mode": feature_mode,
                "class": class_name,
                "support": support,
                "recall": float(matrix[class_index, class_index] / support) if support else np.nan,
            }
        )
    return rows


def _run_closed_set_benchmarks_impl(config: dict[str, Any], root: Path) -> None:
    """Run supervised five-fold CV, final official-test benchmark, and focused resampling."""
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
    table_dir = output_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    train, test, _ = load_partitions(train_path, test_path, config)
    target_column = config["target_column"].lower()
    family_column = config["family_column"].lower()
    drop = {str(c).strip().lower() for c in config.get("drop_columns", [])}
    drop.update({target_column, family_column})
    feature_columns = [column for column in train.columns if column not in drop]
    X_train = train[feature_columns]
    X_test = test[feature_columns]
    groups = pd.util.hash_pandas_object(X_train, index=False).to_numpy(dtype=np.uint64)

    label_encoder = LabelEncoder().fit(train[family_column].astype(str))
    known_test_families = set(test[family_column].astype(str)) - set(label_encoder.classes_)
    if known_test_families:
        raise ValueError(f"Test partition contains families absent from training: {sorted(known_test_families)}")
    train_labels = {
        "binary": train[target_column].astype(int).to_numpy(),
        "multiclass": label_encoder.transform(train[family_column].astype(str)),
    }
    test_labels = {
        "binary": test[target_column].astype(int).to_numpy(),
        "multiclass": label_encoder.transform(test[family_column].astype(str)),
    }
    label_names = {"binary": ["Normal", "Attack"], "multiclass": list(label_encoder.classes_)}
    fold_count = int(config.get("closed_set_folds", 5))
    if fold_count < 2:
        raise ValueError("closed_set_folds must be at least 2")

    cv_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    model_names = [name for name, _ in _supervised_models(config)]
    resolved_config = dict(config)
    resolved_config["train_csv"] = train_path.name
    resolved_config["test_csv"] = test_path.name
    (output_dir / "closed_set_run_config.json").write_text(
        json.dumps(resolved_config, indent=2) + "\n"
    )
    metadata = {
        "run_status": "running",
        "python_version": sys.version,
        "software_versions": {
            package: importlib.metadata.version(package)
            for package in (
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "imbalanced-learn",
                "xgboost",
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
        "training_csv_sha256": _sha256(train_path),
        "test_csv_sha256": _sha256(test_path),
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "feature_columns": feature_columns,
        "excluded_columns_present": [column for column in train.columns if column in drop],
        "tasks": ["binary", "multiclass"],
        "fold_count": fold_count,
        "models": model_names,
        "imbalance_ablation_enabled": bool(config.get("run_imbalance_ablation", True)),
        "imbalance_models": list(config.get("imbalance_models", ["RandomForest", "XGBoost"])),
        "imbalance_strategies_by_feature_mode": config.get(
            "imbalance_strategies_by_feature_mode", {}
        ),
        "seed": int(config["seed"]),
    }
    metadata_path = output_dir / "closed_set_run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    for task in ("binary", "multiclass"):
        y = train_labels[task]
        y_test = test_labels[task]
        classes = label_names[task]
        splitter = StratifiedGroupKFold(
            n_splits=fold_count, shuffle=True, random_state=int(config["seed"])
        )
        for model_name in model_names:
            for fold_index, (fit_indices, validation_indices) in enumerate(
                splitter.split(X_train, y, groups=groups), start=1
            ):
                pred, scores, fit_seconds, predict_seconds = _fit_predict(
                    X_train.iloc[fit_indices],
                    y[fit_indices],
                    X_train.iloc[validation_indices],
                    model_name,
                    task,
                    len(classes),
                    config,
                    class_weight=True,
                )
                cv_rows.append(
                    {
                        "task": task,
                        "model": model_name,
                        "fold": fold_index,
                        "fit_rows": len(fit_indices),
                        "validation_rows": len(validation_indices),
                        "training_seconds": fit_seconds,
                        "inference_seconds": predict_seconds,
                        **_metrics(task, y[validation_indices], pred, scores),
                    }
                )

            pred, scores, fit_seconds, predict_seconds = _fit_predict(
                X_train,
                y,
                X_test,
                model_name,
                task,
                len(classes),
                config,
                class_weight=True,
            )
            test_rows.append(
                {
                    "task": task,
                    "model": model_name,
                    "imbalance_strategy": "class_weight",
                    "train_rows": len(X_train),
                    "test_rows": len(X_test),
                    "training_seconds": fit_seconds,
                    "inference_seconds": predict_seconds,
                    **_metrics(task, y_test, pred, scores),
                }
            )
            confusion_rows.extend(
                _confusion_rows(task, model_name, "class_weight", y_test, pred, classes)
            )
            per_class_rows.extend(
                _per_class_rows(task, model_name, "class_weight", y_test, pred, classes)
            )

    pd.DataFrame(cv_rows).to_csv(table_dir / "closed_set_cv_metrics.csv", index=False)
    cv_frame = pd.DataFrame(cv_rows)
    metric_columns = [
        column
        for column in cv_frame.columns
        if column not in {"task", "model", "fold", "fit_rows", "validation_rows"}
    ]
    summary = cv_frame.groupby(["task", "model"])[metric_columns].agg(["mean", "std"]).reset_index()
    summary.columns = [
        f"{column[0]}_{column[1]}" if isinstance(column, tuple) and column[1] else str(column[0])
        if isinstance(column, tuple)
        else str(column)
        for column in summary.columns
    ]
    summary.to_csv(table_dir / "closed_set_cv_summary.csv", index=False)

    if bool(config.get("run_imbalance_ablation", True)):
        regimes = config.get(
            "imbalance_strategies_by_feature_mode",
            {
                "mixed": list(
                    config.get(
                        "imbalance_strategies",
                        ["none", "class_weight", "random_over", "smotenc"],
                    )
                )
            },
        )
        imbalance_models = list(config.get("imbalance_models", ["RandomForest", "XGBoost"]))
        imbalance_cv_rows: list[dict[str, Any]] = []
        imbalance_test_rows: list[dict[str, Any]] = []
        for feature_mode, strategies in regimes.items():
            for model_name in imbalance_models:
                for strategy in strategies:
                    for fold_index, (fit_indices, validation_indices) in enumerate(
                        splitter.split(
                            X_train, train_labels["multiclass"], groups=groups
                        ),
                        start=1,
                    ):
                        predictions, probabilities, fit_seconds, inference_seconds, after_rows, feature_count, sampler_status = _fit_imbalance_variant(
                            X_train.iloc[fit_indices],
                            train_labels["multiclass"][fit_indices],
                            X_train.iloc[validation_indices],
                            model_name,
                            strategy,
                            feature_mode,
                            len(label_names["multiclass"]),
                            config,
                            int(config["seed"]) + fold_index,
                        )
                        imbalance_cv_rows.append(
                            {
                                "task": "multiclass",
                                "model": model_name,
                                "feature_mode": feature_mode,
                                "imbalance_strategy": strategy,
                                "sampler_status": sampler_status,
                                "fold": fold_index,
                                "fit_rows_before_sampling": len(fit_indices),
                                "fit_rows_after_sampling": after_rows,
                                "model_feature_count": feature_count,
                                "training_seconds": fit_seconds,
                                "inference_seconds": inference_seconds,
                                **(
                                    _metrics(
                                        "multiclass",
                                        train_labels["multiclass"][validation_indices],
                                        predictions,
                                        probabilities,
                                    )
                                    if predictions is not None and probabilities is not None
                                    else {
                                        "accuracy": np.nan,
                                        "macro_f1": np.nan,
                                        "weighted_f1": np.nan,
                                        "balanced_accuracy": np.nan,
                                    }
                                ),
                            }
                        )

                    predictions, probabilities, fit_seconds, inference_seconds, after_rows, feature_count, sampler_status = _fit_imbalance_variant(
                        X_train,
                        train_labels["multiclass"],
                        X_test,
                        model_name,
                        strategy,
                        feature_mode,
                        len(label_names["multiclass"]),
                        config,
                        int(config["seed"]),
                    )
                    imbalance_test_rows.append(
                        {
                            "task": "multiclass",
                            "model": model_name,
                            "feature_mode": feature_mode,
                            "imbalance_strategy": strategy,
                            "sampler_status": sampler_status,
                            "fit_rows_before_sampling": len(X_train),
                            "fit_rows_after_sampling": after_rows,
                            "model_feature_count": feature_count,
                            "training_seconds": fit_seconds,
                            "inference_seconds": inference_seconds,
                            **(
                                _metrics(
                                    "multiclass",
                                    test_labels["multiclass"],
                                    predictions,
                                    probabilities,
                                )
                                if predictions is not None and probabilities is not None
                                else {
                                    "accuracy": np.nan,
                                    "macro_f1": np.nan,
                                    "weighted_f1": np.nan,
                                    "balanced_accuracy": np.nan,
                                }
                            ),
                        }
                    )
                    if predictions is not None:
                        confusion_rows.extend(
                            _confusion_rows(
                                "multiclass",
                                model_name,
                                strategy,
                                test_labels["multiclass"],
                                predictions,
                                label_names["multiclass"],
                                feature_mode,
                            )
                        )
                        per_class_rows.extend(
                            _per_class_rows(
                                "multiclass",
                                model_name,
                                strategy,
                                test_labels["multiclass"],
                                predictions,
                                label_names["multiclass"],
                                feature_mode,
                            )
                        )
        pd.DataFrame(imbalance_cv_rows).to_csv(table_dir / "imbalance_cv_metrics.csv", index=False)
        pd.DataFrame(imbalance_test_rows).to_csv(table_dir / "imbalance_test_metrics.csv", index=False)
        imbalance_cv = pd.DataFrame(imbalance_cv_rows)
        summary_columns = [
            column
            for column in imbalance_cv.columns
            if column
            not in {
                "task",
                "model",
                "feature_mode",
                "imbalance_strategy",
                "fold",
                "fit_rows_before_sampling",
                "fit_rows_after_sampling",
                "model_feature_count",
                "sampler_status",
            }
        ]
        imbalance_summary = (
            imbalance_cv.groupby(
                ["task", "model", "feature_mode", "imbalance_strategy"]
            )[summary_columns]
            .agg(["mean", "std"])
            .reset_index()
        )
        imbalance_summary.columns = [
            f"{column[0]}_{column[1]}"
            if isinstance(column, tuple) and column[1]
            else str(column[0])
            if isinstance(column, tuple)
            else str(column)
            for column in imbalance_summary.columns
        ]
        imbalance_summary.to_csv(table_dir / "imbalance_cv_summary.csv", index=False)

    pd.DataFrame(test_rows).to_csv(table_dir / "closed_set_test_metrics.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(table_dir / "closed_set_confusion_matrices.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(table_dir / "closed_set_per_class_recall.csv", index=False)
    print(
        f"Completed closed-set binary/multiclass benchmarks: {fold_count}-fold CV "
        f"and final official-test metrics saved under {table_dir}"
    )
    metadata["run_status"] = "complete"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")


def run_closed_set_benchmarks(config: dict[str, Any], root: Path) -> None:
    """Run closed-set experiments with scheduler-aware CPU limits."""
    with limit_threadpools(config):
        _run_closed_set_benchmarks_impl(config, root)
