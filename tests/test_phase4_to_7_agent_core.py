"""Tests for Phases 4–7: State, Reasoning, Planning, and Deterministic Validation."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from automl_agent.perception import PerceptionEngine
from automl_agent.planner import PlanningEngine
from automl_agent.reasoning import LLMProvider, ReasoningEngine, parse_llm_json
from automl_agent.schemas import (
    ActionType,
    DecisionSource,
    ExperimentBudget,
    ImbalanceStrategy,
    LLMDecisionResponse,
    PreprocessingStrategy,
)
from automl_agent.state import AgentState
from automl_agent.validator import SafetyValidator


class _MockValidLLM(LLMProvider):
    provider_name = "mock_gemini"
    model_name = "mock-flash"

    def decide(self, context: dict[str, Any]):
        payload = {
            "analysis_summary": "Baseline linear model may miss non-linear interactions.",
            "identified_weaknesses": ["Linear boundary assumption"],
            "alternatives_considered": ["random_forest", "knn"],
            "recommended_action": "TRY_MODEL",
            "selected_model": "random_forest",
            "parameters": {"n_estimators": 60, "max_depth": 6},
            "preprocessing_strategy": "standard",
            "imbalance_strategy": "none",
            "n_optuna_trials": None,
            "objective": "Test Random Forest for non-linear separability.",
            "reason": "Ensemble trees handle interactions robustly.",
            "expected_benefit": "Higher macro-F1 on CV folds.",
            "evidence_used": ["baseline_cv_score"],
            "confidence": 0.8,
        }
        return parse_llm_json(json.dumps(payload)), 0.12, json.dumps(payload)


class _MockBrokenLLM(LLMProvider):
    provider_name = "mock_gemini"
    model_name = "mock-broken"

    def decide(self, context: dict[str, Any]):
        raise ValueError("not valid json {{{")


def test_state_budget_stopping(wine_df: pd.DataFrame) -> None:
    profile = PerceptionEngine().profile(wine_df, target_column="target")
    state = AgentState(
        dataset_profile=profile,
        budget=ExperimentBudget(max_experiments=3, max_model_fits=20),
    )
    assert state.check_stopping_condition() is None
    assert state.budget.max_consecutive_rejections == 15
    state.consecutive_rejections = 14
    assert state.check_stopping_condition() is None
    state.consecutive_rejections = 15
    assert "Early stop: 15 consecutive" in (state.check_stopping_condition() or "")
    state.consecutive_rejections = 0
    state.n_experiments_run = 3
    assert "Experiment budget" in (state.check_stopping_condition() or "")


def test_parse_llm_json_handles_fences_and_rejects_bad_schema() -> None:
    fenced = """```json
    {
        "analysis_summary": "Good baseline observed.",
        "recommended_action": "STOP",
        "objective": "Stop cleanly.",
        "reason": "High score achieved.",
        "expected_benefit": "Save compute."
    }
    ```"""
    parsed = parse_llm_json(fenced)
    assert parsed.recommended_action == ActionType.STOP

    with pytest.raises(ValueError):
        parse_llm_json("completely invalid text without json")

    with pytest.raises(Exception):
        parse_llm_json(json.dumps({"recommended_action": "RUN_ARBITRARY_PYTHON"}))


def test_reasoning_distinguishes_real_llm_vs_transparent_fallback(
    wine_df: pd.DataFrame,
) -> None:
    profile = PerceptionEngine().profile(wine_df, target_column="target")

    # 1. Mock real LLM provider
    eng_real = ReasoningEngine(provider=_MockValidLLM())
    res_real = eng_real.reason(
        profile=profile, history=[], latest_observation=None, best_experiment=None,
        remaining_experiments=5, remaining_fits=40, remaining_seconds=60.0,
    )
    assert res_real.decision_source == DecisionSource.LLM_GEMINI
    assert res_real.fallback_reason is None
    assert res_real.latency_seconds == 0.12

    # 2. Broken LLM -> explicit transparent fallback
    eng_broken = ReasoningEngine(provider=_MockBrokenLLM())
    res_fb = eng_broken.reason(
        profile=profile, history=[], latest_observation=None, best_experiment=None,
        remaining_experiments=5, remaining_fits=40, remaining_seconds=60.0,
    )
    assert res_fb.decision_source == DecisionSource.DETERMINISTIC_FALLBACK
    assert res_fb.fallback_reason is not None and "malformed" in res_fb.fallback_reason

    # 3. Missing credentials -> explicit transparent fallback
    eng_none = ReasoningEngine(provider=None)
    res_none = eng_none.reason(
        profile=profile, history=[], latest_observation=None, best_experiment=None,
        remaining_experiments=5, remaining_fits=40, remaining_seconds=60.0,
    )
    assert res_none.decision_source == DecisionSource.DETERMINISTIC_FALLBACK
    assert res_none.fallback_reason == "missing_api_key"


def test_validator_enforces_all_safety_rules(
    wine_df: pd.DataFrame,
    regression_df: pd.DataFrame,
) -> None:
    cls_profile = PerceptionEngine().profile(wine_df, target_column="target")
    reg_profile = PerceptionEngine().profile(regression_df, target_column="target")
    budget = ExperimentBudget(max_experiments=5, max_model_fits=50)
    planner = PlanningEngine()
    validator = SafetyValidator()

    # Helper to construct reasoning result
    def make_reasoning(dec: LLMDecisionResponse):
        from automl_agent.schemas import ReasoningResult
        return ReasoningResult(
            decision=dec,
            decision_source=DecisionSource.LLM_GEMINI,
            provider_name="test",
        )

    # Valid plan approved
    valid_dec = LLMDecisionResponse(
        analysis_summary="Valid random forest exploration.",
        recommended_action=ActionType.TRY_MODEL,
        selected_model="random_forest",
        parameters={"n_estimators": 50, "max_depth": 5},
        objective="Try Random Forest.",
        reason="Strong tabular baseline.",
        expected_benefit="Higher F1.",
    )
    plan_ok = planner.build_plan(make_reasoning(valid_dec), cls_profile, iteration=1, n_splits=5)
    v_ok = validator.validate(plan_ok, cls_profile, budget, 1, 6, 1.0, set(), True, 5)
    assert v_ok.approved is True

    # Duplicate plan rejected
    v_dup = validator.validate(
        plan_ok, cls_profile, budget, 1, 6, 1.0, {plan_ok.plan_signature}, True, 5
    )
    assert v_dup.approved is False
    assert any("Duplicate" in r for r in v_dup.rejection_reasons)

    # Disallowed model rejected
    bad_model = valid_dec.model_copy(update={"selected_model": "xgboost_magic"})
    plan_bm = planner.build_plan(make_reasoning(bad_model), cls_profile, iteration=1)
    assert validator.validate(plan_bm, cls_profile, budget, 1, 6, 1.0, set()).approved is False

    # Parameter out of bounds rejected
    bad_param = valid_dec.model_copy(update={"parameters": {"n_estimators": 99999}})
    plan_bp = planner.build_plan(make_reasoning(bad_param), cls_profile, iteration=1)
    assert validator.validate(plan_bp, cls_profile, budget, 1, 6, 1.0, set()).approved is False

    # Code injection rejected
    inj = valid_dec.model_copy(update={"reason": "import os; os.system('whoami')"})
    plan_inj = planner.build_plan(make_reasoning(inj), cls_profile, iteration=1)
    assert validator.validate(plan_inj, cls_profile, budget, 1, 6, 1.0, set()).approved is False

    # Test-set access attempt rejected
    ts_bad = valid_dec.model_copy(update={"objective": "Optimize directly on x_test labels."})
    plan_ts = planner.build_plan(make_reasoning(ts_bad), cls_profile, iteration=1)
    assert validator.validate(plan_ts, cls_profile, budget, 1, 6, 1.0, set()).approved is False

    # Unlocked test vault rejected
    assert validator.validate(
        plan_ok, cls_profile, budget, 1, 6, 1.0, set(), test_vault_locked=False
    ).approved is False

    # Handle imbalance on KNN with class_weight_balanced rejected
    bad_imb = LLMDecisionResponse(
        analysis_summary="Try class weight on KNN.",
        recommended_action=ActionType.HANDLE_IMBALANCE,
        selected_model="knn",
        imbalance_strategy=ImbalanceStrategy.CLASS_WEIGHT_BALANCED,
        objective="Handle imbalance.",
        reason="Imbalanced data.",
        expected_benefit="Better recall.",
    )
    plan_imb = planner.build_plan(make_reasoning(bad_imb), cls_profile, iteration=1)
    assert validator.validate(plan_imb, cls_profile, budget, 1, 6, 1.0, set()).approved is False

    # Classification model on regression dataset rejected
    plan_mismatch = planner.build_plan(make_reasoning(valid_dec), reg_profile, iteration=1)
    assert validator.validate(plan_mismatch, reg_profile, budget, 1, 6, 1.0, set()).approved is False

    # Insufficient fit budget rejected
    v_budget = validator.validate(plan_ok, cls_profile, budget, 1, 49, 1.0, set(), True, 5)
    assert v_budget.approved is False
    _ = PreprocessingStrategy.STANDARD


def test_gemini_provider_avoids_additional_properties_schema(
    monkeypatch: pytest.MonkeyPatch,
    wine_df: pd.DataFrame,
) -> None:
    import types as pytypes
    from automl_agent.reasoning import GeminiProvider, build_reasoning_context

    captured: dict[str, Any] = {}

    class _FakeModels:
        def generate_content(self, model: str, contents: str, config: Any) -> Any:
            captured["model"] = model
            captured["config"] = config
            return pytypes.SimpleNamespace(
                text=json.dumps(
                    {
                        "analysis_summary": "Wine dataset has 3 balanced classes.",
                        "identified_weaknesses": ["No baseline yet"],
                        "alternatives_considered": ["logistic_regression", "random_forest"],
                        "recommended_action": "TRY_MODEL",
                        "selected_model": "random_forest",
                        "parameters": {"n_estimators": 80, "max_depth": 6},
                        "preprocessing_strategy": "standard",
                        "imbalance_strategy": "none",
                        "n_optuna_trials": None,
                        "objective": "Evaluate Random Forest baseline.",
                        "reason": "Strong ensemble baseline for tabular data.",
                        "expected_benefit": "High macro-F1.",
                        "evidence_used": ["n_classes=3"],
                        "confidence": 0.85,
                    }
                )
            )

    class _FakeClient:
        def __init__(self, api_key: str) -> None:
            captured["api_key"] = api_key
            self.models = _FakeModels()

    import google.genai as genai_mod

    monkeypatch.setattr(genai_mod, "Client", _FakeClient)

    profile = PerceptionEngine().profile(wine_df, target_column="target", dataset_name="wine")
    context = build_reasoning_context(
        profile=profile,
        history=[],
        latest_observation=None,
        best_experiment=None,
        remaining_experiments=5,
        remaining_fits=40,
        remaining_seconds=60.0,
    )
    provider = GeminiProvider(api_key="test-key", model_name="gemini-3.5-flash-lite")
    decision, latency, _ = provider.decide(context)

    assert decision.recommended_action == ActionType.TRY_MODEL
    assert decision.selected_model == "random_forest"
    assert latency >= 0.0
    assert captured["config"].response_mime_type == "application/json"
    assert captured["config"].response_schema is None

