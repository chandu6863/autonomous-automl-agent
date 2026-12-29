"""Tests for Phases 8–11: Tools, Observer, SQLite Memory, Controller E2E, and Reporting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from automl_agent.config import load_settings
from automl_agent.controller import AgentController
from automl_agent.memory import ExperimentMemory
from automl_agent.observer import ObservationEngine
from automl_agent.perception import PerceptionEngine
from automl_agent.reporting import generate_json_export, generate_markdown_report
from automl_agent.schemas import (
    ActionType,
    AgentPhase,
    DecisionSource,
    ExperimentBudget,
    ExperimentResult,
    ExperimentStatus,
    ImbalanceStrategy,
    PreprocessingStrategy,
)
from automl_agent.security import load_model_safely
from automl_agent.tools import ToolExecutor, create_default_tool_registry


def test_tool_registry_and_observer(wine_df: pd.DataFrame) -> None:
    registry = create_default_tool_registry()
    names = {t["name"] for t in registry.list_tools()}
    assert "train_and_cv" in names
    assert "tune_hyperparameters_optuna" in names
    assert "evaluate_final_model" in names

    profile = PerceptionEngine().profile(wine_df, target_column="target")
    obs_eng = ObservationEngine(min_improvement_delta=0.005)
    base = ExperimentResult(
        experiment_id="e1", session_id="s1", iteration=0, plan_signature="base",
        action=ActionType.TRY_MODEL, model_name="logistic_regression",
        preprocessing_strategy=PreprocessingStrategy.STANDARD,
        imbalance_strategy=ImbalanceStrategy.NONE,
        primary_metric_name="f1_macro", train_score=0.99, cv_score=0.80, cv_std=0.06,
        execution_time_seconds=0.1, n_model_fits=6, tool_used="train_and_cv",
        decision_source=DecisionSource.SYSTEM_BASELINE, status=ExperimentStatus.ACCEPTED,
    )
    rep_base = obs_eng.observe(base, current_best=None, profile=profile)
    assert rep_base.accepted is True
    assert any(h.hypothesis_type == "possible_overfitting" for h in rep_base.hypotheses)
    assert any(h.hypothesis_type == "high_cv_variance" for h in rep_base.hypotheses)

    # Inferior candidate rejected
    worse = base.model_copy(update={"experiment_id": "e2", "iteration": 1, "cv_score": 0.78})
    rep_worse = obs_eng.observe(worse, current_best=base, profile=profile)
    assert rep_worse.accepted is False
    assert worse.status == ExperimentStatus.REJECTED

    # Superior candidate accepted
    better = base.model_copy(update={"experiment_id": "e3", "iteration": 2, "cv_score": 0.92, "train_score": 0.94})
    rep_better = obs_eng.observe(better, current_best=base, profile=profile)
    assert rep_better.accepted is True
    assert better.status == ExperimentStatus.ACCEPTED

    _ = ToolExecutor(registry=registry)


def test_memory_persistence_and_deletion(tmp_path: Path, wine_df: pd.DataFrame) -> None:
    db = tmp_path / "mem.db"
    mem = ExperimentMemory(db)
    profile = PerceptionEngine().profile(wine_df, target_column="target", dataset_name="wine")
    mem.save_dataset_profile(profile)

    settings = load_settings().model_copy(
        update={
            "gemini_api_key": None,
            "llm_provider": "fallback",
            "data_dir": tmp_path,
            "sqlite_db_path": db,
        }
    )
    controller = AgentController(settings=settings, memory=mem, random_seed=42)
    summary = controller.run(
        df=wine_df,
        target_column="target",
        dataset_name="wine",
        budget=ExperimentBudget(max_experiments=4, max_model_fits=40, max_wall_clock_seconds=60.0),
        n_splits=3,
    )
    assert summary.phase == AgentPhase.COMPLETED
    assert summary.n_experiments_run >= 2
    assert summary.n_fallback_calls >= 1
    assert summary.n_llm_calls == 0  # Honest accounting: no fake LLM calls!
    assert summary.final_test_evaluation is not None
    assert summary.final_test_evaluation.primary_metric_score > 0.85

    exps = mem.get_session_experiments(summary.session_id)
    decs = mem.get_session_decisions(summary.session_id)
    obs = mem.get_session_observations(summary.session_id)
    assert len(exps) == summary.n_experiments_run
    assert len(decs) >= 1
    assert len(obs) == summary.n_experiments_run

    # Saved model loads safely via skops
    best_exp = next(e for e in exps if e.experiment_id == summary.best_experiment_id)
    assert best_exp.model_artifact_path is not None
    loaded = load_model_safely(Path(best_exp.model_artifact_path))
    assert hasattr(loaded, "predict")

    # Report & JSON exports work
    md = generate_markdown_report(summary, profile, exps, decs, obs)
    assert "DETERMINISTIC FALLBACK" in md
    assert "Single Final Untouched Test-Set Evaluation" in md
    js = generate_json_export(summary, profile, exps, decs, obs)
    assert summary.session_id in js

    # Data deletion clears database cleanly
    mem.delete_all_data()
    assert mem.list_sessions() == []


def test_controller_handles_imbalanced_mixed_and_regression(
    tmp_path: Path,
    imbalanced_mixed_df: pd.DataFrame,
    regression_df: pd.DataFrame,
) -> None:
    settings = load_settings().model_copy(
        update={
            "gemini_api_key": None,
            "llm_provider": "fallback",
            "data_dir": tmp_path,
            "sqlite_db_path": tmp_path / "m2.db",
        }
    )
    ctrl_cls = AgentController(settings=settings, random_seed=42, persist_models=False)
    sum_cls = ctrl_cls.run(
        df=imbalanced_mixed_df,
        target_column="target",
        dataset_name="imb",
        budget=ExperimentBudget(max_experiments=4, max_model_fits=40),
        n_splits=3,
    )
    assert sum_cls.phase == AgentPhase.COMPLETED
    assert sum_cls.final_test_evaluation is not None

    ctrl_reg = AgentController(settings=settings, random_seed=42, persist_models=False)
    sum_reg = ctrl_reg.run(
        df=regression_df,
        target_column="target",
        dataset_name="reg",
        budget=ExperimentBudget(max_experiments=4, max_model_fits=40),
        n_splits=3,
    )
    assert sum_reg.phase == AgentPhase.COMPLETED
    assert sum_reg.final_test_evaluation is not None
    assert sum_reg.final_test_evaluation.r2 is not None
    assert sum_reg.final_test_evaluation.r2 > 0.85
