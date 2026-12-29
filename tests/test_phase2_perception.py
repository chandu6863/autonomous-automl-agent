"""Tests for Phase 2: Dataset Perception & Privacy-Minimized Profiling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from automl_agent.perception import PerceptionEngine, identify_task_type
from automl_agent.schemas import TaskType
from automl_agent.security import assert_no_disallowed_llm_keys


def test_task_identification() -> None:
    assert identify_task_type(pd.Series(["cat", "dog", "cat"])) == TaskType.CLASSIFICATION
    assert identify_task_type(pd.Series([0, 1, 0, 1] * 20)) == TaskType.CLASSIFICATION
    assert identify_task_type(pd.Series(np.linspace(0.1, 99.9, 100))) == TaskType.REGRESSION
    assert (
        identify_task_type(pd.Series([0, 1, 0, 1] * 20), task_override=TaskType.REGRESSION)
        == TaskType.REGRESSION
    )


def test_perception_detects_mixed_types_missing_and_imbalance(
    imbalanced_mixed_df: pd.DataFrame,
) -> None:
    engine = PerceptionEngine()
    profile = engine.profile(imbalanced_mixed_df, target_column="target", dataset_name="imb")
    assert profile.task_type == TaskType.CLASSIFICATION
    assert profile.n_rows == len(imbalanced_mixed_df)
    assert "cat_region" in profile.categorical_features
    assert "num_0" in profile.numerical_features
    assert profile.missing_total_cells >= 16
    assert profile.is_imbalanced is True
    assert profile.imbalance_ratio is not None and profile.imbalance_ratio > 3.0

    # Ensure LLM summary never exposes raw rows or secret keys
    summary = profile.to_llm_summary()
    assert_no_disallowed_llm_keys(summary)
    assert "raw_rows" not in summary


def test_perception_detects_leakage_and_constants() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=80)
    df = pd.DataFrame(
        {
            "patient_id": np.arange(80),
            "const_col": np.ones(80),
            "leaky_target_copy": y.astype(float) + rng.normal(0, 0.01, size=80),
            "normal_feat": rng.normal(0, 1, size=80),
            "target": y,
        }
    )
    # Add exact duplicate row
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    profile = PerceptionEngine().profile(df, target_column="target", dataset_name="leak_test")
    types = {ind.indicator_type for ind in profile.leakage_indicators}
    assert "high_target_correlation" in types
    assert "constant_feature" in types
    assert "duplicate_rows" in types
    assert "const_col" in profile.constant_features


def test_perception_regression_profile(regression_df: pd.DataFrame) -> None:
    profile = PerceptionEngine().profile(regression_df, target_column="target", dataset_name="reg")
    assert profile.task_type == TaskType.REGRESSION
    assert profile.primary_metric == "r2"
    assert profile.target_mean is not None
    assert profile.n_classes is None
