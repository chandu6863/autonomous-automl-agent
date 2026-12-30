"""Independent Deterministic Rule-Based Safety and Validation Engine.

The LLM proposes experiments; this deterministic engine decides whether a plan
is permitted to execute. No LLM output can override any rule here.
"""

from __future__ import annotations

from typing import Any

from automl_agent.ml.models import MODEL_REGISTRY, ParamSpec
from automl_agent.schemas import (
    ActionType,
    DatasetProfile,
    ExperimentBudget,
    ExperimentPlan,
    ImbalanceStrategy,
    PreprocessingStrategy,
    TaskType,
    ValidationCheck,
    ValidationResult,
)
from automl_agent.security import contains_forbidden_code

_TEST_SET_TERMS = ("x_test", "y_test", "test_set", "holdout_test", "final_test")


def _validate_param_value(name: str, value: Any, spec: ParamSpec) -> tuple[bool, str]:
    if value is None:
        if spec.allow_none:
            return True, f"{name}=None allowed."
        return False, f"Parameter '{name}' cannot be None."

    if spec.param_type == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return False, f"Parameter '{name}' must be int, got {type(value).__name__}."
        if spec.min_value is not None and value < spec.min_value:
            return False, f"Parameter '{name}'={value} below min {spec.min_value}."
        if spec.max_value is not None and value > spec.max_value:
            return False, f"Parameter '{name}'={value} above max {spec.max_value}."
        return True, f"{name}={value} within [{spec.min_value}, {spec.max_value}]."

    if spec.param_type == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, f"Parameter '{name}' must be numeric, got {type(value).__name__}."
        fval = float(value)
        if spec.min_value is not None and fval < spec.min_value:
            return False, f"Parameter '{name}'={fval} below min {spec.min_value}."
        if spec.max_value is not None and fval > spec.max_value:
            return False, f"Parameter '{name}'={fval} above max {spec.max_value}."
        return True, f"{name}={fval} within [{spec.min_value}, {spec.max_value}]."

    if spec.param_type == "str":
        if not isinstance(value, str):
            return False, f"Parameter '{name}' must be str, got {type(value).__name__}."
        if spec.choices and value not in spec.choices:
            return False, f"Parameter '{name}'='{value}' not in {spec.choices}."
        return True, f"{name}='{value}' allowed."

    if spec.param_type == "bool":
        if not isinstance(value, bool):
            return False, f"Parameter '{name}' must be bool."
        return True, f"{name}={value} allowed."

    return False, f"Unknown parameter spec type '{spec.param_type}' for '{name}'."


class SafetyValidator:
    """Deterministic safety, privacy, budget, and domain rule validator."""

    def validate(
        self,
        plan: ExperimentPlan,
        profile: DatasetProfile,
        budget: ExperimentBudget,
        n_experiments_run: int,
        n_model_fits_used: int,
        elapsed_seconds: float,
        tried_signatures: set[str],
        test_vault_locked: bool = True,
        n_splits: int = 5,
    ) -> ValidationResult:
        checks: list[ValidationCheck] = []
        rejections: list[str] = []
        warnings: list[str] = []

        def record(name: str, passed: bool, message: str, severity: str = "error") -> None:
            checks.append(
                ValidationCheck(
                    rule_name=name,
                    passed=passed,
                    severity=severity,  # type: ignore[arg-type]
                    message=message,
                )
            )
            if not passed:
                if severity == "error":
                    rejections.append(f"[{name}] {message}")
                else:
                    warnings.append(f"[{name}] {message}")

        # 1. Code injection / arbitrary execution guard
        payload_dict = plan.model_dump()
        code_hit = contains_forbidden_code(payload_dict)
        record(
            "no_arbitrary_code",
            code_hit is None,
            "No code-execution patterns detected." if code_hit is None else code_hit,
        )

        # 2. Final test-set isolation guard
        text_blob = f"{plan.objective} {plan.reason} {' '.join(plan.evidence_used)}".lower()
        requests_test_tuning = any(term in text_blob for term in _TEST_SET_TERMS) and (
            plan.action != ActionType.STOP
        )
        record(
            "test_set_isolation",
            test_vault_locked and not requests_test_tuning,
            (
                "Final test set remains locked and untouched during experiment selection."
                if (test_vault_locked and not requests_test_tuning)
                else "Plan rejected: attempted to reference or access final test set."
            ),
        )

        # 3. Action allow-list
        action_valid = isinstance(plan.action, ActionType)
        record(
            "allowed_action",
            action_valid,
            f"Action '{plan.action.value}' is in the restricted 6-action space."
            if action_valid
            else f"Disallowed action '{plan.action}'.",
        )

        # STOP requires no model/budget execution checks beyond safety & isolation
        if plan.action == ActionType.STOP:
            approved = len(rejections) == 0
            return ValidationResult(
                approved=approved,
                checks=checks,
                rejection_reasons=rejections,
                warnings=warnings,
                sanitized_plan=plan if approved else None,
            )

        # 4. Budget enforcement
        exp_ok = n_experiments_run < budget.max_experiments
        record(
            "experiment_budget",
            exp_ok,
            f"Experiments used {n_experiments_run}/{budget.max_experiments}."
            if exp_ok
            else f"Experiment limit reached ({n_experiments_run}/{budget.max_experiments}).",
        )

        remaining_fits = budget.max_model_fits - n_model_fits_used
        fits_ok = plan.estimated_cost_fits <= remaining_fits and plan.estimated_cost_fits >= n_splits
        record(
            "model_fit_budget",
            fits_ok,
            f"Estimated {plan.estimated_cost_fits} fits <= {remaining_fits} remaining."
            if fits_ok
            else f"Insufficient fit budget: need {plan.estimated_cost_fits}, have {remaining_fits}.",
        )

        time_ok = elapsed_seconds < budget.max_wall_clock_seconds
        record(
            "wall_clock_budget",
            time_ok,
            f"Elapsed {elapsed_seconds:.1f}s / {budget.max_wall_clock_seconds:.1f}s."
            if time_ok
            else f"Wall-clock limit exceeded ({elapsed_seconds:.1f}s >= {budget.max_wall_clock_seconds:.1f}s).",
        )

        # 5. Model allow-list & task compatibility
        if plan.model_name not in MODEL_REGISTRY:
            record(
                "allowed_model",
                False,
                f"Model '{plan.model_name}' is not in the allow-listed registry.",
            )
            model_spec = None
        else:
            model_spec = MODEL_REGISTRY[plan.model_name]
            record(
                "allowed_model",
                True,
                f"Model '{plan.model_name}' is approved.",
            )
            compat = model_spec.task_type == profile.task_type
            record(
                "task_compatibility",
                compat,
                f"Model '{plan.model_name}' matches task '{profile.task_type.value}'."
                if compat
                else f"Model '{plan.model_name}' ({model_spec.task_type.value}) incompatible with task '{profile.task_type.value}'.",
            )
            if plan.model_name == "knn" and profile.n_rows > 25_000:
                record(
                    "large_dataset_knn_guard",
                    False,
                    f"KNN is disabled for datasets above 25,000 rows (got {profile.n_rows:,}) to prevent O(n^2) stalls.",
                )

        # 6. Action-specific constraints
        if plan.action == ActionType.HANDLE_IMBALANCE:
            if profile.task_type != TaskType.CLASSIFICATION:
                record(
                    "imbalance_action_valid",
                    False,
                    "HANDLE_IMBALANCE is only permitted for classification tasks.",
                )
            elif plan.imbalance_strategy == ImbalanceStrategy.NONE:
                record(
                    "imbalance_action_valid",
                    False,
                    "HANDLE_IMBALANCE requires a non-'none' imbalance strategy.",
                )
            elif (
                plan.imbalance_strategy == ImbalanceStrategy.CLASS_WEIGHT_BALANCED
                and model_spec is not None
                and not model_spec.supports_class_weight
            ):
                record(
                    "imbalance_action_valid",
                    False,
                    f"Model '{plan.model_name}' does not support class_weight='balanced'; use random_oversample instead.",
                )
            else:
                record(
                    "imbalance_action_valid",
                    True,
                    f"Imbalance strategy '{plan.imbalance_strategy.value}' permitted.",
                )

        if plan.action == ActionType.TUNE_MODEL:
            trials_ok = 1 <= plan.n_optuna_trials <= 30
            record(
                "optuna_trial_bounds",
                trials_ok,
                f"Optuna trials={plan.n_optuna_trials} within [1, 30]."
                if trials_ok
                else f"Optuna trials={plan.n_optuna_trials} outside allowed range [1, 30].",
            )
            if plan.model_name == "linear_regression":
                record(
                    "tunable_model",
                    False,
                    "Ordinary LinearRegression has no tunable hyperparameters in this space.",
                )

        # 7. Preprocessing strategy allow-list
        preproc_ok = isinstance(plan.preprocessing_strategy, PreprocessingStrategy)
        record(
            "allowed_preprocessing",
            preproc_ok,
            f"Preprocessing '{plan.preprocessing_strategy.value}' permitted.",
        )

        # 8. Strict parameter range & key validation
        if model_spec is not None and plan.allowed_parameters:
            bad_params: list[str] = []
            for p_name, p_val in plan.allowed_parameters.items():
                if p_name not in model_spec.param_specs:
                    bad_params.append(f"Disallowed parameter '{p_name}' for '{model_spec.name}'.")
                    continue
                ok, msg = _validate_param_value(p_name, p_val, model_spec.param_specs[p_name])
                if not ok:
                    bad_params.append(msg)
                elif (
                    model_spec.name == "logistic_regression"
                    and p_name == "solver"
                    and p_val == "liblinear"
                    and (profile.n_classes or 0) > 2
                ):
                    bad_params.append(
                        f"Solver 'liblinear' does not support multiclass target ({profile.n_classes} classes)."
                    )
            record(
                "parameter_bounds",
                len(bad_params) == 0,
                "All parameters passed strict type/range checks."
                if not bad_params
                else "; ".join(bad_params),
            )
        else:
            record(
                "parameter_bounds",
                True,
                "No custom parameter overrides supplied (using safe defaults/Optuna space).",
                severity="info",
            )

        # 9. Duplicate experiment prevention
        is_dup = plan.plan_signature in tried_signatures
        record(
            "no_duplicate_experiment",
            not is_dup,
            "Plan signature is unique."
            if not is_dup
            else f"Duplicate experiment rejected (already executed: {plan.plan_signature}).",
        )

        approved = len(rejections) == 0
        return ValidationResult(
            approved=approved,
            checks=checks,
            rejection_reasons=rejections,
            warnings=warnings,
            sanitized_plan=plan if approved else None,
        )
