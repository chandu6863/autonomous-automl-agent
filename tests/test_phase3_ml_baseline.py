"""Tests for Phase 3: TestSetVault isolation, leak-free pipelines, and baseline runner."""

from __future__ import annotations

import pandas as pd
import pytest

from automl_agent.ml.baseline import run_baseline_experiment
from automl_agent.ml.splits import prepare_dataset_splits
from automl_agent.perception import PerceptionEngine
from automl_agent.schemas import ImbalanceStrategy, PreprocessingStrategy, TaskType
from automl_agent.security import TestSetIsolationError


def test_test_set_vault_blocks_premature_and_repeated_access(
    breast_cancer_df: pd.DataFrame,
) -> None:
    profile = PerceptionEngine().profile(breast_cancer_df, target_column="target")
    prepared = prepare_dataset_splits(
        breast_cancer_df,
        target_column="target",
        task_type=profile.task_type,
        numerical_features=profile.numerical_features,
        categorical_features=profile.categorical_features,
        primary_metric_name=profile.primary_metric,
        n_splits=3,
        random_seed=42,
    )
    exp, model = run_baseline_experiment(prepared, session_id="s1", random_seed=42)
    assert exp.cv_score > 0.85
    assert exp.n_model_fits == 4  # 3 CV folds + 1 final refit

    # Locked vault MUST reject evaluation
    with pytest.raises(TestSetIsolationError):
        prepared.vault.evaluate_once(model, exp.model_name, exp.experiment_id)

    # Unlock once -> succeeds
    prepared.vault.unlock_for_final_evaluation()
    final_eval = prepared.vault.evaluate_once(model, exp.model_name, exp.experiment_id)
    assert final_eval.primary_metric_score > 0.85
    assert final_eval.confusion_matrix is not None

    # Second unlock or second evaluation MUST fail
    with pytest.raises(TestSetIsolationError):
        prepared.vault.unlock_for_final_evaluation()
    with pytest.raises(TestSetIsolationError):
        prepared.vault.evaluate_once(model, exp.model_name, exp.experiment_id)


def test_mixed_dataset_and_oversampling_fold_safe(
    imbalanced_mixed_df: pd.DataFrame,
) -> None:
    from automl_agent.ml.baseline import evaluate_model_cv

    profile = PerceptionEngine().profile(imbalanced_mixed_df, target_column="target")
    prepared = prepare_dataset_splits(
        imbalanced_mixed_df,
        target_column="target",
        task_type=profile.task_type,
        numerical_features=profile.numerical_features,
        categorical_features=profile.categorical_features,
        primary_metric_name=profile.primary_metric,
        n_splits=3,
        random_seed=7,
    )
    metrics, model = evaluate_model_cv(
        prepared=prepared,
        model_name="logistic_regression",
        preprocessing_strategy=PreprocessingStrategy.ROBUST,
        imbalance_strategy=ImbalanceStrategy.RANDOM_OVERSAMPLE,
        random_seed=7,
    )
    assert model is not None
    assert 0.0 <= metrics["cv_score"] <= 1.0
    assert metrics["n_model_fits"] == 4


def test_regression_baseline(regression_df: pd.DataFrame) -> None:
    profile = PerceptionEngine().profile(regression_df, target_column="target")
    assert profile.task_type == TaskType.REGRESSION
    prepared = prepare_dataset_splits(
        regression_df,
        target_column="target",
        task_type=profile.task_type,
        numerical_features=profile.numerical_features,
        categorical_features=profile.categorical_features,
        primary_metric_name="r2",
        n_splits=3,
        random_seed=42,
    )
    exp, _ = run_baseline_experiment(prepared, session_id="s_reg", random_seed=42)
    assert exp.model_name == "linear_regression"
    assert exp.r2 is not None and exp.r2 > 0.9
    assert exp.rmse is not None and exp.mae is not None


def test_confusion_matrix_matches_labels_when_rare_class_missing() -> None:
    import numpy as np

    # Rare class "rare_z" has only 1 sample, so test split omits it!
    df = pd.DataFrame(
        {
            "x1": np.linspace(0, 10, 41),
            "x2": np.sin(np.linspace(0, 10, 41)),
            "target": ["a"] * 20 + ["b"] * 20 + ["rare_z"],
        }
    )
    prepared = prepare_dataset_splits(
        df=df,
        target_column="target",
        task_type=TaskType.CLASSIFICATION,
        numerical_features=["x1", "x2"],
        categorical_features=[],
        primary_metric_name="f1_macro",
        test_size=0.25,
        n_splits=3,
        random_seed=42,
    )
    exp, model = run_baseline_experiment(prepared, session_id="s_rare", random_seed=42)
    assert exp.confusion_matrix is not None and exp.class_labels is not None
    assert len(exp.confusion_matrix) == len(exp.class_labels) == 3

    prepared.vault.unlock_for_final_evaluation()
    ft = prepared.vault.evaluate_once(model, exp.model_name, exp.experiment_id)
    assert ft.confusion_matrix is not None and ft.class_labels is not None
    assert len(ft.confusion_matrix) == len(ft.class_labels) == 3
    assert all(len(row) == 3 for row in ft.confusion_matrix)

