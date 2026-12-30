"""Tests for post-rejection adaptation log, Optuna trial summaries, and fallback diagnostics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from app.components import optuna_trials_to_dataframe, param_changes_html
from app.explainer import friendly_fallback_reason, is_error_fallback
from automl_agent.ml.splits import prepare_dataset_splits
from automl_agent.perception import PerceptionEngine
from automl_agent.reporting import (
    adaptation_log_to_dataframe,
    compute_adaptation_log,
    generate_json_export,
    generate_markdown_report,
)
from automl_agent.schemas import (
    ActionType,
    AgentPhase,
    DecisionSource,
    ExperimentPlan,
    ExperimentResult,
    ExperimentStatus,
    ImbalanceStrategy,
    PreprocessingStrategy,
    SessionSummary,
    TaskType,
)
from automl_agent.tools import ToolExecutor


def _make_exp(
    iteration: int,
    model_name: str,
    action: ActionType,
    cv_score: float,
    status: ExperimentStatus,
    hyperparameters: dict | None = None,
    preproc: PreprocessingStrategy = PreprocessingStrategy.STANDARD,
    imb: ImbalanceStrategy = ImbalanceStrategy.NONE,
    optuna_trials_summary: list[dict] | None = None,
) -> ExperimentResult:
    return ExperimentResult(
        experiment_id=f"exp_{iteration}",
        session_id="sess_test",
        iteration=iteration,
        plan_signature=f"sig_{iteration}",
        action=action,
        model_name=model_name,
        hyperparameters=hyperparameters or {},
        preprocessing_strategy=preproc,
        imbalance_strategy=imb,
        primary_metric_name="f1_macro",
        train_score=min(1.0, cv_score + 0.02),
        cv_score=cv_score,
        cv_std=0.01,
        execution_time_seconds=0.25,
        n_model_fits=5,
        tool_used="train_and_cv",
        decision_source=DecisionSource.DETERMINISTIC_FALLBACK,
        fallback_reason="missing_api_key",
        status=status,
        optuna_trials_summary=optuna_trials_summary,
    )


def test_optuna_trials_summary_recorded_via_tool_executor(wine_df: pd.DataFrame) -> None:
    profile = PerceptionEngine().profile(wine_df, target_column="target")
    prepared = prepare_dataset_splits(
        df=wine_df,
        target_column=profile.target_column,
        task_type=profile.task_type,
        numerical_features=profile.numerical_features,
        categorical_features=profile.categorical_features,
        primary_metric_name=profile.primary_metric,
        random_seed=42,
        n_splits=3,
    )
    plan = ExperimentPlan(
        plan_id="plan_1",
        iteration=1,
        action=ActionType.TUNE_MODEL,
        objective="Tune random forest hyperparameters.",
        model_name="random_forest",
        allowed_parameters={},
        n_optuna_trials=3,
        preprocessing_strategy=PreprocessingStrategy.STANDARD,
        imbalance_strategy=ImbalanceStrategy.NONE,
        reason="Explore depth and tree count.",
        expected_benefit="Higher CV F1.",
        evidence_used=["baseline_complete"],
        estimated_cost_fits=10,
        decision_source=DecisionSource.DETERMINISTIC_FALLBACK,
        plan_signature="tune_rf_1",
    )
    result, _ = ToolExecutor(random_seed=42).execute_plan(plan, prepared, session_id="sess_opt")

    assert result.optuna_trials_summary is not None
    assert len(result.optuna_trials_summary) == 3
    best_flags = [t["is_best"] for t in result.optuna_trials_summary]
    assert sum(best_flags) == 1
    assert all({"trial", "cv_score", "params", "is_best"} <= set(t.keys()) for t in result.optuna_trials_summary)

    df = optuna_trials_to_dataframe(result.optuna_trials_summary)
    assert len(df) == 3
    assert list(df.columns) == ["Trial", "CV Score", "Hyperparameters", "Selected"]
    assert (df["Selected"] == "BEST").sum() == 1


def test_compute_adaptation_log_tracks_diffs_and_post_rejection() -> None:
    e0 = _make_exp(
        0,
        "logistic_regression",
        ActionType.TRY_MODEL,
        0.82,
        ExperimentStatus.ACCEPTED,
        hyperparameters={"C": 1.0},
    )
    e1 = _make_exp(
        1,
        "random_forest",
        ActionType.TRY_MODEL,
        0.89,
        ExperimentStatus.ACCEPTED,
        hyperparameters={"n_estimators": 100, "max_depth": 12},
    )
    e2 = _make_exp(
        2,
        "random_forest",
        ActionType.TUNE_MODEL,
        0.87,
        ExperimentStatus.REJECTED,
        hyperparameters={"n_estimators": 200, "max_depth": 6},
        optuna_trials_summary=[
            {"trial": 1, "cv_score": 0.86, "params": {"n_estimators": 150, "max_depth": 4}, "is_best": False},
            {"trial": 2, "cv_score": 0.87, "params": {"n_estimators": 200, "max_depth": 6}, "is_best": True},
        ],
    )
    e3 = _make_exp(
        3,
        "random_forest",
        ActionType.CHANGE_PREPROCESSING,
        0.91,
        ExperimentStatus.ACCEPTED,
        hyperparameters={"n_estimators": 200, "max_depth": 8},
        preproc=PreprocessingStrategy.ROBUST,
        imb=ImbalanceStrategy.CLASS_WEIGHT_BALANCED,
    )

    log = compute_adaptation_log([e0, e1, e2, e3])
    assert len(log) == 3

    # Iter 1 switches model family
    assert log[0]["after_rejected"] is False
    assert "model: logistic_regression -> random_forest" in log[0]["parameter_changes"]
    assert round(log[0]["delta_vs_ref"], 4) == 0.07

    # Iter 2 tunes random forest -> rejected
    assert "max_depth: 12 -> 6" in log[1]["parameter_changes"]
    assert "n_estimators: 100 -> 200" in log[1]["parameter_changes"]
    assert log[1]["optuna_trials"] == 2
    assert round(log[1]["delta_vs_ref"], 4) == -0.02

    # Iter 3 happens right after rejected #2 and changes max_depth, preprocessing, imbalance
    assert log[2]["after_rejected"] is True
    assert log[2]["triggered_after"] == "After REJECTED #2 (random_forest)"
    assert "max_depth: 6 -> 8" in log[2]["parameter_changes"]
    assert "preprocessing: standard -> robust" in log[2]["parameter_changes"]
    assert "imbalance: none -> class_weight_balanced" in log[2]["parameter_changes"]
    assert round(log[2]["delta_vs_best"], 4) == 0.02

    df = adaptation_log_to_dataframe([e0, e1, e2, e3])
    assert len(df) == 3
    assert "Changes (Before -> After)" in df.columns

    # Ensure diff pill HTML renders cleanly and escapes safely
    pill_html = param_changes_html(
        log[2]["parameter_changes"],
        after_rejected=True,
        triggered_after=log[2]["triggered_after"],
    )
    assert "After REJECTED #2 (random_forest)" in pill_html
    assert "max_depth: 6 -&gt; 8" in pill_html


def test_reports_include_adaptation_log_and_optuna_trials() -> None:
    e0 = _make_exp(0, "logistic_regression", ActionType.TRY_MODEL, 0.80, ExperimentStatus.ACCEPTED, {"C": 1.0})
    e1 = _make_exp(
        1,
        "random_forest",
        ActionType.TUNE_MODEL,
        0.88,
        ExperimentStatus.ACCEPTED,
        {"n_estimators": 150, "max_depth": 8},
        optuna_trials_summary=[
            {"trial": 1, "cv_score": 0.88, "params": {"n_estimators": 150, "max_depth": 8}, "is_best": True},
        ],
    )
    summary = SessionSummary(
        session_id="sess_test",
        dataset_id="ds_1",
        dataset_name="wine",
        target_column="target",
        task_type=TaskType.CLASSIFICATION,
        phase=AgentPhase.COMPLETED,
        best_model_name="random_forest",
        baseline_cv_score=0.80,
        best_cv_score=0.88,
        validation_improvement=0.08,
        n_experiments_run=2,
        n_model_fits_used=10,
    )

    md = generate_markdown_report(summary, None, [e0, e1], [], [])
    assert "## 7. Fine-Tuning & Post-Rejection Adaptation Log" in md
    assert "### Optuna Hyperparameter Search Trials" in md
    assert "`n_estimators=150`" in md

    exported = json.loads(generate_json_export(summary, None, [e0, e1], [], []))
    assert "adaptation_log" in exported
    assert len(exported["adaptation_log"]) == 1
    assert exported["adaptation_log"][0]["optuna_trials"] == 1


def test_friendly_fallback_reason_specific_diagnostics() -> None:
    assert friendly_fallback_reason("api_error (ClientError): 429 RESOURCE_EXHAUSTED quota") == "rate limit / quota (429)"
    assert friendly_fallback_reason("api_error (ClientError): 404 NOT_FOUND model missing") == "model not found (404)"
    assert friendly_fallback_reason("api_error (ClientError): 403 PERMISSION_DENIED") == "invalid API key (401/403)"
    assert friendly_fallback_reason("api_error (ClientError): 401 API_KEY_INVALID") == "invalid API key (401/403)"
    assert friendly_fallback_reason("api_error (ReadTimeout): timed out") == "API timeout"
    assert friendly_fallback_reason("api_error (ConnectionError): getaddrinfo failed") == "network offline"
    assert friendly_fallback_reason("api_error (ServerError): 503 UNAVAILABLE") == "service busy (503)"
    assert friendly_fallback_reason("malformed_response: bad json") == "unreadable AI reply"
    assert friendly_fallback_reason("missing_api_key") == "no API key"
    assert friendly_fallback_reason("llm_provider_set_to_fallback") == "backup mode selected"

    assert is_error_fallback("missing_api_key") is False
    assert is_error_fallback("llm_provider_set_to_fallback") is False
    assert is_error_fallback(None) is False
    assert is_error_fallback("api_error (ClientError): 429 RESOURCE_EXHAUSTED") is True
    assert is_error_fallback("malformed_json: Expecting value") is True
