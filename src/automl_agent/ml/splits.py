"""Strict train/test isolation vault and fixed cross-validation split generator.

The TestSetVault ensures that the held-out final test set can NEVER be read or
used during autonomous experiment selection, and can be evaluated at most once
after the controller finishes experimentation.
"""

from __future__ import annotations

from dataclasses import dataclass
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
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from automl_agent.schemas import FinalTestEvaluation, TaskType
from automl_agent.security import (
    MAX_CLASSIFICATION_CLASSES,
    SecurityValidationError,
    TestSetIsolationError,
)


class TestSetVault:
    """Locked container guarding the untouched final test split."""

    def __init__(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series | np.ndarray,
        task_type: TaskType,
        primary_metric_name: str,
        label_encoder: LabelEncoder | None = None,
    ) -> None:
        self.__X_test = X_test.copy()
        self.__y_test = np.asarray(y_test).copy()
        self.task_type = task_type
        self.primary_metric_name = primary_metric_name
        self._label_encoder = label_encoder
        self._unlocked_for_final_eval = False
        self._evaluated = False

    @property
    def n_test_rows(self) -> int:
        return int(len(self.__X_test))

    @property
    def is_locked(self) -> bool:
        return not self._unlocked_for_final_eval

    @property
    def is_evaluated(self) -> bool:
        return self._evaluated

    def unlock_for_final_evaluation(self) -> None:
        """Unlock vault strictly once when the agent enters FINAL_EVALUATION."""
        if self._evaluated:
            raise TestSetIsolationError(
                "Final test set has already been evaluated and cannot be reused."
            )
        self._unlocked_for_final_eval = True

    def evaluate_once(
        self,
        fitted_model: Any,
        model_name: str,
        experiment_id: str,
    ) -> FinalTestEvaluation:
        """Run a single evaluation on the untouched final test set."""
        if not self._unlocked_for_final_eval:
            raise TestSetIsolationError(
                "Access denied: final test set is locked during experiment selection."
            )
        if self._evaluated:
            raise TestSetIsolationError(
                "Access denied: final test set has already been evaluated once."
            )

        y_pred = fitted_model.predict(self.__X_test)
        y_true = self.__y_test
        self._evaluated = True
        self._unlocked_for_final_eval = False

        if self.task_type == TaskType.CLASSIFICATION:
            f1_mac = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
            f1_w = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
            acc = float(accuracy_score(y_true, y_pred))
            prec = float(
                precision_score(y_true, y_pred, average="macro", zero_division=0)
            )
            rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
            if self._label_encoder is not None:
                label_ids = list(range(len(self._label_encoder.classes_)))
                labels = [str(c) for c in self._label_encoder.classes_]
            else:
                label_ids = sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())
                labels = [str(c) for c in label_ids]
            cm = confusion_matrix(y_true, y_pred, labels=label_ids).tolist()
            primary_score = (
                f1_w if self.primary_metric_name == "f1_weighted" else f1_mac
            )
            return FinalTestEvaluation(
                model_name=model_name,
                experiment_id=experiment_id,
                primary_metric_name=self.primary_metric_name,
                primary_metric_score=primary_score,
                accuracy=acc,
                precision=prec,
                recall=rec,
                f1_macro=f1_mac,
                f1_weighted=f1_w,
                confusion_matrix=cm,
                class_labels=labels,
                test_size_rows=len(y_true),
            )

        mae = float(mean_absolute_error(y_true, y_pred))
        mse = float(mean_squared_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_true, y_pred))
        primary_score = -rmse if self.primary_metric_name == "neg_rmse" else r2
        return FinalTestEvaluation(
            model_name=model_name,
            experiment_id=experiment_id,
            primary_metric_name=self.primary_metric_name,
            primary_metric_score=primary_score,
            mae=mae,
            mse=mse,
            rmse=rmse,
            r2=r2,
            test_size_rows=len(y_true),
        )


@dataclass
class PreparedDataset:
    X_train_val: pd.DataFrame
    y_train_val: np.ndarray
    vault: TestSetVault
    cv_splits: list[tuple[np.ndarray, np.ndarray]]
    numerical_features: list[str]
    categorical_features: list[str]
    task_type: TaskType
    primary_metric_name: str
    label_encoder: LabelEncoder | None = None
    n_splits: int = 5
    X_full_train_val: pd.DataFrame | None = None
    y_full_train_val: np.ndarray | None = None
    is_subsampled_for_cv: bool = False


def prepare_dataset_splits(
    df: pd.DataFrame,
    target_column: str,
    task_type: TaskType,
    numerical_features: list[str],
    categorical_features: list[str],
    primary_metric_name: str,
    test_size: float = 0.20,
    n_splits: int = 5,
    random_seed: int = 42,
    max_cv_rows: int | None = 20_000,
) -> PreparedDataset:
    """Drop null targets, encode classification labels, isolate test set, and create fixed CV folds."""
    clean_df = df.dropna(subset=[target_column]).copy()
    X = clean_df.drop(columns=[target_column]).copy()
    y_raw = clean_df[target_column].copy()

    label_encoder: LabelEncoder | None = None
    if task_type == TaskType.CLASSIFICATION:
        n_unique_target = int(y_raw.astype(str).nunique())
        if n_unique_target > MAX_CLASSIFICATION_CLASSES:
            raise SecurityValidationError(
                f"Target column '{target_column}' has {n_unique_target:,} unique classes, "
                f"exceeding the safe classification limit ({MAX_CLASSIFICATION_CLASSES}). "
                "Select a label column with fewer unique classes or choose regression for numeric targets."
            )
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_raw.astype(str))
        # Check if stratification is feasible (every class >= 2 samples)
        _, counts = np.unique(y_encoded, return_counts=True)
        stratify_arg = y_encoded if int(counts.min()) >= 2 else None
    else:
        try:
            y_encoded = y_raw.astype(float).to_numpy()
        except (ValueError, TypeError) as exc:
            raise SecurityValidationError(
                f"Target column '{target_column}' contains non-numeric values and cannot be used for regression."
            ) from exc
        stratify_arg = None

    X_tv, X_test, y_tv, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        random_state=random_seed,
        stratify=stratify_arg,
    )
    X_tv = X_tv.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)

    # Keep full train+val for final refit, optionally subsample for fast CV exploration on large datasets
    X_full_tv: pd.DataFrame | None = None
    y_full_tv: np.ndarray | None = None
    is_subsampled = False
    if max_cv_rows is not None and len(X_tv) > max_cv_rows:
        X_full_tv = X_tv
        y_full_tv = y_tv
        is_subsampled = True
        strat_sub = None
        if task_type == TaskType.CLASSIFICATION:
            _, tv_c = np.unique(y_tv, return_counts=True)
            if int(tv_c.min()) >= 2 and len(tv_c) < max_cv_rows:
                strat_sub = y_tv
        X_tv, _, y_tv, _ = train_test_split(
            X_tv,
            y_tv,
            train_size=max_cv_rows,
            random_state=random_seed,
            stratify=strat_sub,
        )
        X_tv = X_tv.reset_index(drop=True)

    # Determine safe number of CV folds
    if task_type == TaskType.CLASSIFICATION:
        _, tv_counts = np.unique(y_tv, return_counts=True)
        effective_splits = max(2, min(n_splits, int(tv_counts.min())))
        cv = StratifiedKFold(
            n_splits=effective_splits,
            shuffle=True,
            random_state=random_seed,
        )
    else:
        effective_splits = max(2, min(n_splits, len(X_tv)))
        cv = KFold(
            n_splits=effective_splits,
            shuffle=True,
            random_state=random_seed,
        )

    cv_splits = [
        (train_idx, val_idx) for train_idx, val_idx in cv.split(X_tv, y_tv)
    ]

    vault = TestSetVault(
        X_test=X_test,
        y_test=y_test,
        task_type=task_type,
        primary_metric_name=primary_metric_name,
        label_encoder=label_encoder,
    )

    return PreparedDataset(
        X_train_val=X_tv,
        y_train_val=y_tv,
        vault=vault,
        cv_splits=cv_splits,
        numerical_features=[c for c in numerical_features if c in X_tv.columns],
        categorical_features=[c for c in categorical_features if c in X_tv.columns],
        task_type=task_type,
        primary_metric_name=primary_metric_name,
        label_encoder=label_encoder,
        n_splits=effective_splits,
        X_full_train_val=X_full_tv,
        y_full_train_val=y_full_tv,
        is_subsampled_for_cv=is_subsampled,
    )
