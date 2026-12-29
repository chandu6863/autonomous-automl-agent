"""Planning Engine: converts reasoning outputs into executable, history-aware ExperimentPlans."""

from __future__ import annotations

import json
import uuid
from typing import Any

from automl_agent.ml.models import MODEL_REGISTRY
from automl_agent.schemas import (
    ActionType,
    DatasetProfile,
    ExperimentPlan,
    ImbalanceStrategy,
    PreprocessingStrategy,
    ReasoningResult,
    TaskType,
)


def compute_plan_signature(
    action: ActionType,
    model_name: str | None,
    preprocessing_strategy: PreprocessingStrategy,
    imbalance_strategy: ImbalanceStrategy,
    parameters: dict[str, Any],
    n_optuna_trials: int = 0,
) -> str:
    """Deterministic canonical signature for duplicate-experiment detection."""
    if action == ActionType.STOP:
        return "STOP"
    param_key = json.dumps(parameters, sort_keys=True, default=str)
    return (
        f"{action.value}|{model_name or 'none'}|"
        f"{preprocessing_strategy.value}|{imbalance_strategy.value}|"
        f"trials={n_optuna_trials}|params={param_key}"
    )


class PlanningEngine:
    """Translates a ReasoningResult into a structured ExperimentPlan."""

    def build_plan(
        self,
        reasoning: ReasoningResult,
        profile: DatasetProfile,
        iteration: int,
        n_splits: int = 5,
        tried_signatures: set[str] | None = None,
        remaining_fits: int = 100,
    ) -> ExperimentPlan:
        dec = reasoning.decision
        action = dec.recommended_action
        model_name = dec.selected_model

        preproc = dec.preprocessing_strategy or PreprocessingStrategy.STANDARD
        imbalance = dec.imbalance_strategy or ImbalanceStrategy.NONE

        if profile.task_type == TaskType.REGRESSION and action != ActionType.STOP:
            imbalance = ImbalanceStrategy.NONE

        params: dict[str, Any] = dict(dec.parameters or {})
        n_trials = 0
        estimated_cost_fits = 0

        if action == ActionType.STOP:
            model_name = None
            params = {}
            estimated_cost_fits = 0
        elif action == ActionType.SIMPLIFY_MODEL:
            # Fill simplification preset defaults if LLM omitted explicit overrides
            if model_name in MODEL_REGISTRY and not params:
                params = dict(MODEL_REGISTRY[model_name].simplified_params)
            estimated_cost_fits = n_splits + 1
        elif action == ActionType.TUNE_MODEL:
            max_affordable = max(1, (remaining_fits - 1) // max(n_splits, 1))
            requested = dec.n_optuna_trials or 5
            n_trials = max(1, min(requested, max_affordable, 20))
            estimated_cost_fits = (n_trials * n_splits) + 1
        else:
            estimated_cost_fits = n_splits + 1

        signature = compute_plan_signature(
            action=action,
            model_name=model_name,
            preprocessing_strategy=preproc,
            imbalance_strategy=imbalance,
            parameters=params,
            n_optuna_trials=n_trials,
        )

        # Note duplicate information inside objective metadata without silently overriding
        # (validator enforces duplicate blocking deterministically).
        _ = tried_signatures

        return ExperimentPlan(
            plan_id=f"plan_{uuid.uuid4().hex[:10]}",
            iteration=iteration,
            action=action,
            objective=dec.objective,
            model_name=model_name,
            allowed_parameters=params,
            preprocessing_strategy=preproc,
            imbalance_strategy=imbalance,
            n_optuna_trials=n_trials,
            reason=dec.reason,
            expected_benefit=dec.expected_benefit,
            evidence_used=list(dec.evidence_used),
            estimated_cost_fits=estimated_cost_fits,
            decision_source=reasoning.decision_source,
            fallback_reason=reasoning.fallback_reason,
            plan_signature=signature,
            llm_latency_seconds=reasoning.latency_seconds,
            analysis_summary=dec.analysis_summary,
            identified_weaknesses=list(dec.identified_weaknesses),
            alternatives_considered=list(dec.alternatives_considered),
            confidence=dec.confidence,
        )
