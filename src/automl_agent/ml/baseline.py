"""Fold-safe cross-validation evaluator and baseline model runner."""

from __future__ import annotations

import time
import uuid
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from automl_agent.ml.models import MODEL_REGISTRY, build_estimator, get_baseline_model_name
from automl_agent.ml.preprocessing import build_full_pipeline
from automl_agent.ml.splits import PreparedDataset
from automl_agent.schemas import (
    ActionType,
    DecisionSource,
    ExperimentResult,
    ExperimentStatus,
    ImbalanceStrategy,
    PreprocessingStrategy,
    TaskType,
)


def _random_oversample_fold(
    X_fold: pd.DataFrame,
    y_fold: np.ndarray,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Randomly oversample minority classes strictly within a single training fold."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y_fold, return_counts=True)
    max_count = int(counts.max())
    sampled_indices: list[np.ndarray] = []
    for cls, count in zip(classes, counts):
        cls_idx = np.where(y_fold == cls)[0]
        if count < max_count:
            extra = rng.choice(cls_idx, size=max_count - count, replace=True)
            sampled_indices.append(np.concatenate([cls_idx, extra]))
        else:
            sampled_indices.append(cls_idx)
    all_idx = np.concatenate(sampled_indices)
    rng.shuffle(all_idx)
    return X_fold.iloc[all_idx].reset_index(drop=True), y_fold[all_idx]


def evaluate_model_cv(
    prepared: PreparedDataset,
    model_name: str,
    params: dict[str, Any] | None = None,
    preprocessing_strategy: PreprocessingStrategy = PreprocessingStrategy.STANDARD,
    imbalance_strategy: ImbalanceStrategy = ImbalanceStrategy.NONE,
    random_seed: int = 42,
    fit_full_model: bool = True,
) -> tuple[dict[str, Any], Any | None]:
    """Run leak-free fixed-fold CV and optionally refit on full train+val split."""
    start = time.perf_counter()
    X_tv = prepared.X_train_val
    y_tv = prepared.y_train_val
    n_splits = len(prepared.cv_splits)

    train_scores: list[float] = []
    val_scores: list[float] = []
    oof_preds = np.empty(len(y_tv), dtype=y_tv.dtype)

    for fold_idx, (tr_idx, va_idx) in enumerate(prepared.cv_splits):
        X_tr = X_tv.iloc[tr_idx]
        y_tr = y_tv[tr_idx]
        X_va = X_tv.iloc[va_idx]
        y_va = y_tv[va_idx]

        # Fold-safe oversampling (strictly on training fold only!)
        if (
            prepared.task_type == TaskType.CLASSIFICATION
            and imbalance_strategy == ImbalanceStrategy.RANDOM_OVERSAMPLE
        ):
            X_tr, y_tr = _random_oversample_fold(
                X_tr, y_tr, seed=random_seed + fold_idx
            )

        estimator = build_estimator(
            model_name=model_name,
            params=params,
            imbalance_strategy=imbalance_strategy,
            random_seed=random_seed,
        )
        pipe = build_full_pipeline(
            estimator=estimator,
            numerical_features=prepared.numerical_features,
            categorical_features=prepared.categorical_features,
            strategy=preprocessing_strategy,
        )
        pipe.fit(X_tr, y_tr)

        tr_pred = pipe.predict(X_tr)
        va_pred = pipe.predict(X_va)
        oof_preds[va_idx] = va_pred

        if prepared.task_type == TaskType.CLASSIFICATION:
            avg = "weighted" if prepared.primary_metric_name == "f1_weighted" else "macro"
            train_scores.append(float(f1_score(y_tr, tr_pred, average=avg, zero_division=0)))
            val_scores.append(float(f1_score(y_va, va_pred, average=avg, zero_division=0)))
        else:
            if prepared.primary_metric_name == "neg_rmse":
                train_scores.append(float(-np.sqrt(mean_squared_error(y_tr, tr_pred))))
                val_scores.append(float(-np.sqrt(mean_squared_error(y_va, va_pred))))
            else:
                train_scores.append(float(r2_score(y_tr, tr_pred)))
                val_scores.append(float(r2_score(y_va, va_pred)))

    n_fits = n_splits
    fitted_full = None
    if fit_full_model:
        X_full = X_tv
        y_full = y_tv
        if (
            prepared.task_type == TaskType.CLASSIFICATION
            and imbalance_strategy == ImbalanceStrategy.RANDOM_OVERSAMPLE
        ):
            X_full, y_full = _random_oversample_fold(X_full, y_full, seed=random_seed)
        full_est = build_estimator(
            model_name=model_name,
            params=params,
            imbalance_strategy=imbalance_strategy,
            random_seed=random_seed,
        )
        fitted_full = build_full_pipeline(
            estimator=full_est,
            numerical_features=prepared.numerical_features,
            categorical_features=prepared.categorical_features,
            strategy=preprocessing_strategy,
        )
        fitted_full.fit(X_full, y_full)
        n_fits += 1

    elapsed = time.perf_counter() - start
    metrics: dict[str, Any] = {
        "train_score": float(np.mean(train_scores)),
        "cv_score": float(np.mean(val_scores)),
        "cv_std": float(np.std(val_scores)),
        "fold_scores": [round(s, 6) for s in val_scores],
        "execution_time_seconds": round(elapsed, 6),
        "n_model_fits": n_fits,
    }

    if prepared.task_type == TaskType.CLASSIFICATION:
        metrics["accuracy"] = float(accuracy_score(y_tv, oof_preds))
        metrics["precision"] = float(
            precision_score(y_tv, oof_preds, average="macro", zero_division=0)
        )
        metrics["recall"] = float(
            recall_score(y_tv, oof_preds, average="macro", zero_division=0)
        )
        metrics["f1_macro"] = float(
            f1_score(y_tv, oof_preds, average="macro", zero_division=0)
        )
        metrics["f1_weighted"] = float(
            f1_score(y_tv, oof_preds, average="weighted", zero_division=0)
        )
        if prepared.label_encoder is not None:
            label_ids = list(range(len(prepared.label_encoder.classes_)))
            metrics["class_labels"] = [str(c) for c in prepared.label_encoder.classes_]
        else:
            label_ids = sorted(np.unique(np.concatenate([y_tv, oof_preds])).tolist())
            metrics["class_labels"] = [str(c) for c in label_ids]
        metrics["confusion_matrix"] = confusion_matrix(
            y_tv, oof_preds, labels=label_ids
        ).tolist()
    else:
        mae = float(mean_absolute_error(y_tv, oof_preds))
        mse = float(mean_squared_error(y_tv, oof_preds))
        metrics["mae"] = mae
        metrics["mse"] = mse
        metrics["rmse"] = float(np.sqrt(mse))
        metrics["r2"] = float(r2_score(y_tv, oof_preds))

    return metrics, fitted_full


def run_baseline_experiment(
    prepared: PreparedDataset,
    session_id: str,
    random_seed: int = 42,
    model_name: str | None = None,
    preprocessing_strategy: PreprocessingStrategy = PreprocessingStrategy.STANDARD,
) -> tuple[ExperimentResult, Any]:
    """Run the fixed baseline experiment and return ExperimentResult + fitted pipeline."""
    chosen = model_name or get_baseline_model_name(prepared.task_type)
    params = dict(MODEL_REGISTRY[chosen].default_params)
    metrics, fitted_model = evaluate_model_cv(
        prepared=prepared,
        model_name=chosen,
        params=params,
        preprocessing_strategy=preprocessing_strategy,
        imbalance_strategy=ImbalanceStrategy.NONE,
        random_seed=random_seed,
        fit_full_model=True,
    )
    result = ExperimentResult(
        experiment_id=f"exp_{uuid.uuid4().hex[:10]}",
        session_id=session_id,
        iteration=0,
        plan_signature=f"baseline|{chosen}|{preprocessing_strategy.value}|none",
        action=ActionType.TRY_MODEL,
        model_name=chosen,
        hyperparameters=params,
        preprocessing_strategy=preprocessing_strategy,
        imbalance_strategy=ImbalanceStrategy.NONE,
        primary_metric_name=prepared.primary_metric_name,
        status=ExperimentStatus.ACCEPTED,
        tool_used="train_and_cv",
        decision_source=DecisionSource.SYSTEM_BASELINE,
        **metrics,
    )
    return result, fitted_model
