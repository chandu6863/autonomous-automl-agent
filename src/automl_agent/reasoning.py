"""Reasoning Engine: configurable LLM provider (Google Gemini) + transparent fallback.

Design guarantees:
- Only privacy-minimized aggregate metadata & experiment summaries enter the prompt.
- The LLM never executes code; it must emit strict JSON matching LLMDecisionResponse.
- Failures (missing API key, SDK error, timeout, malformed JSON, schema error) trigger
  an explicitly labeled DeterministicFallbackProvider — NEVER disguised as LLM output.
"""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any

from pydantic import ValidationError

from automl_agent.config import Settings
from automl_agent.logging_config import get_logger
from automl_agent.ml.models import MODEL_REGISTRY, get_allowed_models
from automl_agent.schemas import (
    ActionType,
    DatasetProfile,
    DecisionSource,
    ExperimentResult,
    ImbalanceStrategy,
    LLMDecisionResponse,
    ObservationReport,
    PreprocessingStrategy,
    ReasoningResult,
    TaskType,
)
from automl_agent.security import assert_no_disallowed_llm_keys, sanitize_for_llm

logger = get_logger("reasoning")


SYSTEM_INSTRUCTION = """You are an evidence-based AutoML Experiment Selection Agent.
You analyse aggregate tabular dataset metadata and past cross-validation experiment results.
You MUST choose the single most informative next experiment from the restricted action space:
- TRY_MODEL: try an untried model family from the allowed models list.
- TUNE_MODEL: run bounded Optuna hyperparameter optimization on a promising model.
- HANDLE_IMBALANCE: address class imbalance (class_weight_balanced or random_oversample) for classification only.
- SIMPLIFY_MODEL: reduce complexity of a model showing evidence of overfitting (large train-CV gap).
- CHANGE_PREPROCESSING: switch numerical scaler (standard, robust, minmax, none) based on outliers/skew/model needs.
- STOP: stop experimenting if validation performance has plateaued or remaining budget cannot yield useful gains.

Rules:
1. Never propose arbitrary Python code, imports, or models outside the allowed list.
2. Never reference or request the final test set or raw dataset rows.
3. Avoid repeating unsuccessful experiment signatures listed in history.
4. Base every diagnosis on observable validation evidence (treat diagnoses as hypotheses).
5. Return ONLY a single valid JSON object conforming strictly to the required schema.
"""


def parse_llm_json(raw_text: str) -> LLMDecisionResponse:
    """Extract JSON from an LLM text response and validate against LLMDecisionResponse."""
    if not raw_text or not raw_text.strip():
        raise ValueError("LLM returned an empty response.")

    text = raw_text.strip()
    # Strip optional markdown code fences if a provider wraps JSON
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        # Attempt best-effort extraction of outermost JSON object
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"Malformed JSON from LLM: {exc}") from exc
        parsed = json.loads(text[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("LLM JSON output must be an object.")

    return LLMDecisionResponse.model_validate(parsed)


def build_reasoning_context(
    profile: DatasetProfile,
    history: list[dict[str, Any]],
    latest_observation: ObservationReport | None,
    best_experiment: ExperimentResult | None,
    remaining_experiments: int,
    remaining_fits: int,
    remaining_seconds: float,
    previous_rejections: list[str] | None = None,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Assemble strictly privacy-minimized reasoning context."""
    allowed_models = get_allowed_models(profile.task_type, n_rows=profile.n_rows)
    raw_context: dict[str, Any] = {
        "dataset_profile": profile.to_llm_summary(),
        "allowed_actions": [a.value for a in ActionType],
        "allowed_models": allowed_models,
        "allowed_preprocessing": [p.value for p in PreprocessingStrategy],
        "allowed_imbalance_strategies": (
            [i.value for i in ImbalanceStrategy]
            if profile.task_type == TaskType.CLASSIFICATION
            else ["none"]
        ),
        "cv_folds": n_splits,
        "remaining_budget": {
            "remaining_experiments": remaining_experiments,
            "remaining_model_fits": remaining_fits,
            "remaining_wall_clock_seconds": round(remaining_seconds, 1),
        },
        "current_best": (
            {
                "model_name": best_experiment.model_name,
                "cv_score": round(best_experiment.cv_score, 4),
                "cv_std": round(best_experiment.cv_std, 4),
                "train_score": round(best_experiment.train_score, 4),
                "preprocessing": best_experiment.preprocessing_strategy.value,
                "imbalance_strategy": best_experiment.imbalance_strategy.value,
                "hyperparameters": best_experiment.hyperparameters,
            }
            if best_experiment is not None
            else None
        ),
        "latest_observation": (
            {
                "train_cv_gap": round(latest_observation.train_cv_gap, 4),
                "delta_vs_best": round(latest_observation.delta_vs_best, 4),
                "accepted": latest_observation.accepted,
                "hypotheses": [h.statement for h in latest_observation.hypotheses],
                "summary": latest_observation.summary,
            }
            if latest_observation is not None
            else None
        ),
        "experiment_history": history,
        "recent_validation_rejections": (previous_rejections or [])[-5:],
        "required_json_schema": {
            "analysis_summary": "string",
            "identified_weaknesses": ["string"],
            "alternatives_considered": ["string"],
            "recommended_action": "TRY_MODEL|TUNE_MODEL|HANDLE_IMBALANCE|SIMPLIFY_MODEL|CHANGE_PREPROCESSING|STOP",
            "selected_model": "string from allowed_models or null for STOP",
            "parameters": "dict of allowed hyperparameter overrides (may be empty {})",
            "preprocessing_strategy": "standard|robust|minmax|none",
            "imbalance_strategy": "none|class_weight_balanced|random_oversample",
            "n_optuna_trials": "int 1..30 (only for TUNE_MODEL, else null)",
            "objective": "string",
            "reason": "string",
            "expected_benefit": "string",
            "evidence_used": ["string"],
            "confidence": "float 0.0..1.0",
        },
    }
    sanitized = sanitize_for_llm(raw_context)
    assert_no_disallowed_llm_keys(sanitized)
    return sanitized


class LLMProvider(ABC):
    """Abstract interface for LLM reasoning backends."""

    provider_name: str

    @abstractmethod
    def decide(self, context: dict[str, Any]) -> tuple[LLMDecisionResponse, float, str]:
        """Return (parsed_decision, latency_seconds, raw_text)."""


class GeminiProvider(LLMProvider):
    """Official Google Gemini SDK (`google-genai`) provider with structured JSON output."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds

    def decide(self, context: dict[str, Any]) -> tuple[LLMDecisionResponse, float, str]:
        # Extra defense-in-depth before any network call
        assert_no_disallowed_llm_keys(context)

        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self._api_key)
        prompt = (
            "Analyse the following dataset metadata and experiment history, then choose "
            "the next single best experiment action.\n"
            "Respond with ONLY a raw JSON object matching `required_json_schema` "
            "(no markdown fences, use null where optional fields do not apply, "
            "and return `parameters` as a JSON object like `{}`):\n\n"
            + json.dumps(context, indent=2)
        )

        # Omit response_schema because LLMDecisionResponse.parameters is dict[str, Any],
        # which emits `additionalProperties` unsupported by Gemini Developer API mode.
        # Strict validation is enforced locally by parse_llm_json() + SafetyValidator.
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            temperature=0.2,
        )

        t0 = time.perf_counter()
        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=config,
        )
        latency = time.perf_counter() - t0
        raw_text = response.text or ""
        decision = parse_llm_json(raw_text)
        return decision, latency, raw_text


class DeterministicFallbackProvider:
    """Transparent rule-based heuristic fallback when no LLM is available.

    IMPORTANT: This is NOT an LLM. Every output is tagged with
    `DecisionSource.DETERMINISTIC_FALLBACK` and a clear `fallback_reason`.
    """

    provider_name = "deterministic_fallback"

    def decide(self, context: dict[str, Any]) -> LLMDecisionResponse:
        ds = context["dataset_profile"]
        task_type = TaskType(ds["task_type"])
        allowed_models: list[str] = context["allowed_models"]
        history: list[dict[str, Any]] = context["experiment_history"]
        current_best: dict[str, Any] | None = context.get("current_best")
        latest_obs: dict[str, Any] | None = context.get("latest_observation")
        budget = context["remaining_budget"]
        n_splits = max(int(context.get("cv_folds", 5)), 2)

        remaining_exps = int(budget["remaining_experiments"])
        remaining_fits = int(budget["remaining_model_fits"])
        if remaining_exps <= 0 or remaining_fits < (n_splits + 1):
            return LLMDecisionResponse(
                analysis_summary=(
                    "Remaining experiment or model-fit budget is insufficient to execute "
                    "another cross-validated experiment."
                ),
                identified_weaknesses=["Budget exhausted for further CV evaluation."],
                alternatives_considered=["Stopping cleanly and evaluating best model once."],
                recommended_action=ActionType.STOP,
                selected_model=None,
                objective="Terminate experimentation safely within budget.",
                reason="Insufficient remaining fits or experiment slots.",
                expected_benefit="Preserves final test-set integrity and produces final report.",
                evidence_used=[
                    f"remaining_experiments={remaining_exps}",
                    f"remaining_model_fits={remaining_fits}",
                ],
                confidence=0.95,
            )

        tried_models = {h["model_name"] for h in history}
        tried_actions = {(h["action"], h["model_name"], h["imbalance_strategy"], h["preprocessing"]) for h in history}

        # 1. Explore untried model families FIRST (strong non-linear models lead)
        preferred_order = (
            [
                "hist_gradient_boosting",
                "random_forest",
                "decision_tree",
                "knn",
                "logistic_regression",
            ]
            if task_type == TaskType.CLASSIFICATION
            else [
                "hist_gradient_boosting_regressor",
                "random_forest_regressor",
                "ridge",
                "lasso",
                "decision_tree_regressor",
                "linear_regression",
            ]
        )
        for candidate in preferred_order:
            if candidate in allowed_models and candidate not in tried_models:
                preproc = PreprocessingStrategy.STANDARD
                if (
                    candidate in {"knn", "logistic_regression", "ridge", "lasso"}
                    and ds.get("numerical_summary", {}).get("n_with_outliers", 0) > 0
                ):
                    preproc = PreprocessingStrategy.ROBUST
                return LLMDecisionResponse(
                    analysis_summary=(
                        f"Deterministic heuristic selects untried model family '{candidate}' "
                        f"to broaden hypothesis coverage across {len(tried_models)}/{len(allowed_models)} models."
                    ),
                    identified_weaknesses=["Limited model-family diversity tested so far."],
                    alternatives_considered=[m for m in allowed_models if m not in tried_models][:3],
                    recommended_action=ActionType.TRY_MODEL,
                    selected_model=candidate,
                    preprocessing_strategy=preproc,
                    imbalance_strategy=ImbalanceStrategy.NONE,
                    objective=f"Evaluate {candidate} on fixed CV folds.",
                    reason=f"Model '{candidate}' has not been tested yet.",
                    expected_benefit="Establish comparative CV evidence against incumbent best.",
                    evidence_used=[
                        f"tried_models={sorted(tried_models)}",
                        f"best_cv_score={current_best['cv_score']:.4f}" if current_best else "no_best_yet",
                    ],
                    confidence=0.72,
                )

        # 2. If latest observation strongly suggests overfitting, try simplifying that model once
        if (
            latest_obs is not None
            and float(latest_obs.get("train_cv_gap", 0.0)) >= 0.10
            and current_best is not None
        ):
            target_model = history[-1]["model_name"] if history else current_best["model_name"]
            already_simplified = any(
                h["action"] == ActionType.SIMPLIFY_MODEL.value
                and h["model_name"] == target_model
                for h in history
            )
            if not already_simplified and target_model in MODEL_REGISTRY:
                simp = dict(MODEL_REGISTRY[target_model].simplified_params)
                return LLMDecisionResponse(
                    analysis_summary=(
                        f"Deterministic heuristic observed a train-CV gap of "
                        f"{latest_obs['train_cv_gap']:.3f} for {target_model}, "
                        "suggesting possible overfitting."
                    ),
                    identified_weaknesses=["Possible overfitting (large train-CV gap)."],
                    alternatives_considered=[
                        f"SIMPLIFY_MODEL({target_model})",
                        "TUNE_MODEL(best)",
                    ],
                    recommended_action=ActionType.SIMPLIFY_MODEL,
                    selected_model=target_model,
                    parameters=simp,
                    preprocessing_strategy=PreprocessingStrategy(
                        current_best["preprocessing"]
                    ),
                    imbalance_strategy=ImbalanceStrategy(
                        current_best["imbalance_strategy"]
                    ),
                    objective=f"Test reduced complexity on {target_model} to improve generalization.",
                    reason=(
                        f"Train-CV gap ({latest_obs['train_cv_gap']:.3f}) exceeds 0.10 heuristic threshold."
                    ),
                    expected_benefit="Narrower train-CV gap and stronger cross-validation stability.",
                    evidence_used=[
                        f"train_cv_gap={latest_obs['train_cv_gap']:.4f}",
                        f"model={target_model}",
                    ],
                    confidence=0.65,
                )

        # 3. If imbalanced classification and imbalance mitigation not yet attempted
        if (
            task_type == TaskType.CLASSIFICATION
            and ds.get("is_imbalanced")
            and current_best is not None
            and not any(
                h["imbalance_strategy"] != ImbalanceStrategy.NONE.value for h in history
            )
        ):
            best_name = current_best["model_name"]
            strategy = (
                ImbalanceStrategy.CLASS_WEIGHT_BALANCED
                if MODEL_REGISTRY[best_name].supports_class_weight
                else ImbalanceStrategy.RANDOM_OVERSAMPLE
            )
            return LLMDecisionResponse(
                analysis_summary=(
                    f"Dataset exhibits class imbalance (ratio={ds.get('imbalance_ratio')}). "
                    f"Current best ({best_name}) has not used imbalance mitigation."
                ),
                identified_weaknesses=["Class imbalance may reduce minority-class recall/F1."],
                alternatives_considered=[
                    f"HANDLE_IMBALANCE({best_name}, {strategy.value})",
                    "TUNE_MODEL(best)",
                ],
                recommended_action=ActionType.HANDLE_IMBALANCE,
                selected_model=best_name,
                preprocessing_strategy=PreprocessingStrategy(
                    current_best["preprocessing"]
                ),
                imbalance_strategy=strategy,
                objective=f"Test {strategy.value} on {best_name} to improve macro-F1.",
                reason="No imbalance-aware run has been executed on this imbalanced dataset.",
                expected_benefit="Better minority-class performance and balanced F1.",
                evidence_used=[
                    f"imbalance_ratio={ds.get('imbalance_ratio')}",
                    f"best_cv_score={current_best['cv_score']:.4f}",
                ],
                confidence=0.70,
            )

        # 4. If skewed/outlier numeric features exist and robust scaling hasn't been tested on best
        if (
            current_best is not None
            and ds.get("numerical_summary", {}).get("n_with_outliers", 0) > 0
            and current_best["preprocessing"] != PreprocessingStrategy.ROBUST.value
            and not any(
                h["action"] == ActionType.CHANGE_PREPROCESSING.value
                and h["model_name"] == current_best["model_name"]
                and h["preprocessing"] == PreprocessingStrategy.ROBUST.value
                for h in history
            )
        ):
            best_name = current_best["model_name"]
            return LLMDecisionResponse(
                analysis_summary=(
                    "Outliers detected in numerical features; testing RobustScaler "
                    f"with incumbent best model '{best_name}'."
                ),
                identified_weaknesses=["Numerical features contain IQR outliers."],
                alternatives_considered=["CHANGE_PREPROCESSING(robust)", "TUNE_MODEL"],
                recommended_action=ActionType.CHANGE_PREPROCESSING,
                selected_model=best_name,
                preprocessing_strategy=PreprocessingStrategy.ROBUST,
                imbalance_strategy=ImbalanceStrategy(current_best["imbalance_strategy"]),
                objective="Evaluate outlier-resistant scaling inside CV folds.",
                reason="RobustScaler has not been tested on the current best model.",
                expected_benefit="Reduced sensitivity to extreme feature values.",
                evidence_used=[
                    f"n_with_outliers={ds['numerical_summary']['n_with_outliers']}",
                    f"current_preprocessing={current_best['preprocessing']}",
                ],
                confidence=0.62,
            )

        # 5. Tune the current best model with bounded Optuna trials if enough fit budget
        if current_best is not None:
            best_name = current_best["model_name"]
            already_tuned = any(
                h["action"] == ActionType.TUNE_MODEL.value and h["model_name"] == best_name
                for h in history
            )
            max_trials_by_budget = max(0, (remaining_fits - 1) // n_splits)
            if (
                not already_tuned
                and max_trials_by_budget >= 3
                and best_name != "linear_regression"
            ):
                trials = min(6, max_trials_by_budget)
                return LLMDecisionResponse(
                    analysis_summary=(
                        f"All primary model families tested. Tuning incumbent best '{best_name}' "
                        f"with {trials} bounded Optuna trials."
                    ),
                    identified_weaknesses=["Incumbent best uses default hyperparameters."],
                    alternatives_considered=[
                        f"TUNE_MODEL({best_name})",
                        "STOP",
                    ],
                    recommended_action=ActionType.TUNE_MODEL,
                    selected_model=best_name,
                    preprocessing_strategy=PreprocessingStrategy(
                        current_best["preprocessing"]
                    ),
                    imbalance_strategy=ImbalanceStrategy(
                        current_best["imbalance_strategy"]
                    ),
                    n_optuna_trials=trials,
                    objective=f"Optimize {best_name} hyperparameters via Optuna on fixed CV folds.",
                    reason=(
                        f"'{best_name}' leads with CV={current_best['cv_score']:.4f} "
                        f"and budget allows {trials} trials ({trials*n_splits + 1} fits)."
                    ),
                    expected_benefit="Incremental CV score gain over default configuration.",
                    evidence_used=[
                        f"best_model={best_name}",
                        f"best_cv_score={current_best['cv_score']:.4f}",
                        f"remaining_fits={remaining_fits}",
                    ],
                    confidence=0.72,
                )

        # 6. Try tuning runner-up model if budget remains
        sorted_by_score = sorted(
            history, key=lambda h: float(h["cv_score"]), reverse=True
        )
        max_trials_by_budget = max(0, (remaining_fits - 1) // n_splits)
        if max_trials_by_budget >= 3:
            for item in sorted_by_score:
                cand = item["model_name"]
                if cand == "linear_regression":
                    continue
                if not any(
                    h["action"] == ActionType.TUNE_MODEL.value and h["model_name"] == cand
                    for h in history
                ):
                    trials = min(5, max_trials_by_budget)
                    return LLMDecisionResponse(
                        analysis_summary=(
                            f"Top model already tuned. Running bounded Optuna search on "
                            f"competitive candidate '{cand}'."
                        ),
                        identified_weaknesses=["Secondary strong model remains untuned."],
                        alternatives_considered=[f"TUNE_MODEL({cand})", "STOP"],
                        recommended_action=ActionType.TUNE_MODEL,
                        selected_model=cand,
                        preprocessing_strategy=PreprocessingStrategy(item["preprocessing"]),
                        imbalance_strategy=ImbalanceStrategy(item["imbalance_strategy"]),
                        n_optuna_trials=trials,
                        objective=f"Check if tuned {cand} surpasses current best.",
                        reason=f"{cand} achieved CV={item['cv_score']:.4f} untuned.",
                        expected_benefit="Potential model-family upset after tuning.",
                        evidence_used=[f"candidate_cv={item['cv_score']:.4f}"],
                        confidence=0.58,
                    )

        # Avoid unused warning
        _ = tried_actions

        return LLMDecisionResponse(
            analysis_summary=(
                "All allowed model families and key mitigation/tuning steps have been explored "
                "under the deterministic fallback policy."
            ),
            identified_weaknesses=["Diminishing expected return for additional experiments."],
            alternatives_considered=["STOP and run single final test evaluation."],
            recommended_action=ActionType.STOP,
            selected_model=None,
            objective="Conclude experimentation cleanly.",
            reason="Exploration and tuning checklist exhausted.",
            expected_benefit="Avoids wasted computation and overfitting selection bias.",
            evidence_used=[
                f"n_experiments={len(history)}",
                f"best_cv_score={current_best['cv_score']:.4f}" if current_best else "none",
            ],
            confidence=0.80,
        )


class ReasoningEngine:
    """Coordinates LLM provider invocation with strict parsing and honest fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        provider: LLMProvider | None = None,
    ) -> None:
        self.settings = settings
        self._fallback = DeterministicFallbackProvider()
        self._provider = provider
        if self._provider is None and settings is not None:
            if settings.llm_provider == "gemini" and settings.has_gemini_key:
                self._provider = GeminiProvider(
                    api_key=settings.gemini_api_key or "",
                    model_name=settings.gemini_model,
                    timeout_seconds=settings.llm_timeout_seconds,
                )

    @property
    def is_llm_configured(self) -> bool:
        return self._provider is not None

    @property
    def active_provider_label(self) -> str:
        if self._provider is not None:
            model = getattr(self._provider, "model_name", "")
            return f"{self._provider.provider_name} ({model})" if model else self._provider.provider_name
        return "deterministic_fallback (no LLM credentials configured)"

    def reason(
        self,
        profile: DatasetProfile,
        history: list[dict[str, Any]],
        latest_observation: ObservationReport | None,
        best_experiment: ExperimentResult | None,
        remaining_experiments: int,
        remaining_fits: int,
        remaining_seconds: float,
        previous_rejections: list[str] | None = None,
        n_splits: int = 5,
    ) -> ReasoningResult:
        """Produce a structured ReasoningResult using LLM or explicitly marked fallback."""
        context = build_reasoning_context(
            profile=profile,
            history=history,
            latest_observation=latest_observation,
            best_experiment=best_experiment,
            remaining_experiments=remaining_experiments,
            remaining_fits=remaining_fits,
            remaining_seconds=remaining_seconds,
            previous_rejections=previous_rejections,
            n_splits=n_splits,
        )

        if self._provider is None:
            reason = (
                "llm_provider_set_to_fallback"
                if (self.settings and self.settings.llm_provider == "fallback")
                else "missing_api_key"
            )
            decision = self._fallback.decide(context)
            return ReasoningResult(
                decision=decision,
                decision_source=DecisionSource.DETERMINISTIC_FALLBACK,
                provider_name=self._fallback.provider_name,
                model_name=None,
                latency_seconds=0.0,
                fallback_reason=reason,
            )

        try:
            decision, latency, raw_text = self._provider.decide(context)
            return ReasoningResult(
                decision=decision,
                decision_source=DecisionSource.LLM_GEMINI,
                provider_name=self._provider.provider_name,
                model_name=getattr(self._provider, "model_name", None),
                latency_seconds=round(latency, 4),
                raw_response_text=raw_text[:4000],
                fallback_reason=None,
            )
        except ValidationError as exc:
            fallback_reason = f"schema_validation_error: {str(exc)[:180]}"
            logger.warning("LLM output failed schema validation; using fallback: %s", exc)
        except json.JSONDecodeError as exc:
            fallback_reason = f"malformed_json: {str(exc)[:180]}"
            logger.warning("LLM returned malformed JSON; using fallback: %s", exc)
        except ValueError as exc:
            fallback_reason = f"malformed_response: {str(exc)[:180]}"
            logger.warning("LLM response could not be parsed; using fallback: %s", exc)
        except Exception as exc:  # pragma: no cover - network/SDK failure guard
            fallback_reason = f"api_error ({type(exc).__name__}): {str(exc)[:180]}"
            logger.warning("LLM API call failed; using fallback: %s", exc)

        decision = self._fallback.decide(context)
        return ReasoningResult(
            decision=decision,
            decision_source=DecisionSource.DETERMINISTIC_FALLBACK,
            provider_name=self._fallback.provider_name,
            model_name=None,
            latency_seconds=0.0,
            fallback_reason=fallback_reason,
        )
