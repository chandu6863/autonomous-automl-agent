"""Regression tests preventing multi-GB OOM crashes on large/high-cardinality CSV datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from automl_agent.config import load_settings
from automl_agent.controller import AgentController
from automl_agent.ml.preprocessing import build_preprocessor
from automl_agent.ml.splits import prepare_dataset_splits
from automl_agent.perception import PerceptionEngine
from automl_agent.schemas import ExperimentBudget, TaskType
from automl_agent.security import (
    MAX_ONEHOT_CATEGORIES,
    SecurityValidationError,
    suggest_target_columns,
)


def test_rejects_high_cardinality_classification_target() -> None:
    n = 400
    df = pd.DataFrame(
        {
            "num": np.linspace(0, 1, n),
            "label": [f"unique_text_{i}" for i in range(n)],
        }
    )
    with pytest.raises(SecurityValidationError, match="unique values"):
        PerceptionEngine().profile(df, target_column="label", dataset_name="oom_test")

    with pytest.raises(SecurityValidationError, match="unique classes"):
        prepare_dataset_splits(
            df=df,
            target_column="label",
            task_type=TaskType.CLASSIFICATION,
            numerical_features=["num"],
            categorical_features=[],
            primary_metric_name="f1_macro",
            n_splits=3,
        )


def test_rejects_non_numeric_regression_target() -> None:
    df = pd.DataFrame(
        {
            "num": np.arange(40, dtype=float),
            "text_col": [f"row_{i}" for i in range(40)],
        }
    )
    with pytest.raises(SecurityValidationError, match="non-numeric"):
        PerceptionEngine().profile(
            df, target_column="text_col", task_override=TaskType.REGRESSION
        )


def test_onehot_encoder_caps_high_cardinality_features() -> None:
    rng = np.random.default_rng(42)
    n = 600
    df = pd.DataFrame(
        {
            "high_card_cat": [f"item_{i % 350}" for i in range(n)],
            "num_feat": rng.normal(0, 1, size=n),
        }
    )
    pre = build_preprocessor(["num_feat"], ["high_card_cat"])
    transformed = pre.fit_transform(df)
    # 1 numeric + at most MAX_ONEHOT_CATEGORIES one-hot columns (NOT 350!)
    assert transformed.shape[1] <= 1 + MAX_ONEHOT_CATEGORIES


def test_controller_excludes_id_and_constant_columns(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 200
    y = rng.integers(0, 2, size=n)
    df = pd.DataFrame(
        {
            "record_id": [f"ID_{i}" for i in range(n)],
            "const_col": np.ones(n),
            "feat_a": y * 2.0 + rng.normal(0, 0.5, size=n),
            "feat_b": rng.normal(0, 1, size=n),
            "target": y,
        }
    )
    settings = load_settings().model_copy(
        update={
            "gemini_api_key": None,
            "llm_provider": "fallback",
            "data_dir": tmp_path,
            "sqlite_db_path": tmp_path / "hc.db",
        }
    )
    ctrl = AgentController(settings=settings, random_seed=42, persist_models=False)
    summary = ctrl.run(
        df=df,
        target_column="target",
        dataset_name="with_id_col",
        budget=ExperimentBudget(max_experiments=3, max_model_fits=25),
        n_splits=3,
    )
    assert summary.final_test_evaluation is not None
    assert ctrl.prepared is not None
    assert "record_id" not in ctrl.prepared.categorical_features
    assert "const_col" not in ctrl.prepared.numerical_features
    assert "feat_a" in ctrl.prepared.numerical_features


def test_suggest_target_columns_prefers_valid_labels() -> None:
    df = pd.DataFrame(
        {
            "user_uuid": [f"u_{i}" for i in range(100)],
            "age": np.arange(100),
            "churn": [0, 1] * 50,
            "free_text": [f"comment_{i}" for i in range(100)],
        }
    )
    suggestions = suggest_target_columns(df)
    assert suggestions["classification"] == ["churn"]
