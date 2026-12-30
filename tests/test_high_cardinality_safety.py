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


def test_validator_blocks_knn_on_large_dataset() -> None:
    from automl_agent.planner import PlanningEngine
    from automl_agent.schemas import (
        ActionType,
        DecisionSource,
        ExperimentBudget,
        LLMDecisionResponse,
        ReasoningResult,
    )
    from automl_agent.validator import SafetyValidator

    df = pd.DataFrame({"a": [0.0, 1.0] * 10, "b": [1.0, 0.0] * 10, "target": [0, 1] * 10})
    profile = PerceptionEngine().profile(df, target_column="target")
    big_profile = profile.model_copy(update={"n_rows": 50_000})

    dec = LLMDecisionResponse(
        analysis_summary="Try KNN.",
        recommended_action=ActionType.TRY_MODEL,
        selected_model="knn",
        objective="Evaluate KNN.",
        reason="Untried model.",
        expected_benefit="Higher score.",
    )
    res = ReasoningResult(
        decision=dec, decision_source=DecisionSource.LLM_GEMINI, provider_name="test"
    )
    plan = PlanningEngine().build_plan(res, big_profile, iteration=1, n_splits=5)
    v = SafetyValidator().validate(
        plan, big_profile, ExperimentBudget(), 1, 6, 1.0, set(), True, 5
    )
    assert not v.approved
    assert any("KNN" in r for r in v.rejection_reasons)


def test_cv_subsampling_preserves_full_train_val_and_test() -> None:
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame(
        {
            "x1": rng.normal(0, 1, size=n),
            "x2": rng.normal(0, 1, size=n),
            "target": rng.integers(0, 2, size=n),
        }
    )
    prep = prepare_dataset_splits(
        df=df,
        target_column="target",
        task_type=TaskType.CLASSIFICATION,
        numerical_features=["x1", "x2"],
        categorical_features=[],
        primary_metric_name="f1_macro",
        test_size=0.20,
        n_splits=3,
        random_seed=42,
        max_cv_rows=150,
    )
    assert prep.is_subsampled_for_cv is True
    assert len(prep.X_train_val) == 150
    assert prep.X_full_train_val is not None and len(prep.X_full_train_val) == 400
    assert prep.vault.n_test_rows == 100


def test_agent_explores_hist_gradient_boosting_and_beats_linear_on_nonlinear(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    n = 600
    x1 = rng.uniform(-2, 2, size=n)
    x2 = rng.uniform(-2, 2, size=n)
    # Classic XOR non-linear boundary where logistic regression ~50% and HGB >> 85%
    y = ((x1 * x2) > 0).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})

    settings = load_settings().model_copy(
        update={
            "gemini_api_key": None,
            "llm_provider": "fallback",
            "data_dir": tmp_path,
            "sqlite_db_path": tmp_path / "nl.db",
        }
    )
    ctrl = AgentController(settings=settings, random_seed=42, persist_models=False)
    summary = ctrl.run(
        df=df,
        target_column="target",
        dataset_name="xor_nonlinear",
        budget=ExperimentBudget(max_experiments=4, max_model_fits=40),
        n_splits=3,
    )
    assert summary.best_model_name in {"hist_gradient_boosting", "random_forest", "decision_tree"}
    assert (summary.best_cv_score or 0.0) > 0.85
    assert summary.validation_improvement > 0.25

