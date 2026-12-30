"""Tool Registry and Tool Execution Engine for approved ML operations.

All execution goes through explicitly registered Python callables.
The LLM cannot invoke arbitrary functions or execute generated code.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

import optuna
import pandas as pd

from automl_agent.logging_config import get_logger
from automl_agent.ml.baseline import evaluate_model_cv
from automl_agent.ml.models import MODEL_REGISTRY, suggest_optuna_params
from automl_agent.ml.preprocessing import build_preprocessor
from automl_agent.ml.splits import PreparedDataset
from automl_agent.perception import PerceptionEngine
from automl_agent.schemas import (
    ActionType,
    DatasetProfile,
    ExperimentPlan,
    ExperimentResult,
    ExperimentStatus,
    FinalTestEvaluation,
    ImbalanceStrategy,
    PreprocessingStrategy,
)

logger = get_logger("tools")
optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class ToolDefinition:
    name: str
    description: str
    func: Callable[..., Any]


class ToolRegistry:
    """Allow-listed registry of callable ML tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, name: str, description: str, func: Callable[..., Any]) -> None:
        self._tools[name] = ToolDefinition(name=name, description=description, func=func)

    def get(self, name: str) -> ToolDefinition:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered in the approved ToolRegistry.")
        return self._tools[name]

    def list_tools(self) -> list[dict[str, str]]:
        return [
            {"name": t.name, "description": t.description}
            for t in self._tools.values()
        ]

    def call(self, name: str, **kwargs: Any) -> Any:
        tool = self.get(name)
        logger.debug("Executing registered tool '%s'", name)
        return tool.func(**kwargs)


def _tool_profile_dataset(
    df: pd.DataFrame,
    target_column: str,
    dataset_name: str = "uploaded_dataset",
) -> DatasetProfile:
    return PerceptionEngine().profile(df=df, target_column=target_column, dataset_name=dataset_name)


def _tool_build_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
    strategy: PreprocessingStrategy = PreprocessingStrategy.STANDARD,
):
    return build_preprocessor(
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        strategy=strategy,
    )


def _tool_train_and_cv(
    prepared: PreparedDataset,
    model_name: str,
    params: dict[str, Any] | None = None,
    preprocessing_strategy: PreprocessingStrategy = PreprocessingStrategy.STANDARD,
    imbalance_strategy: ImbalanceStrategy = ImbalanceStrategy.NONE,
    random_seed: int = 42,
) -> tuple[dict[str, Any], Any]:
    return evaluate_model_cv(
        prepared=prepared,
        model_name=model_name,
        params=params,
        preprocessing_strategy=preprocessing_strategy,
        imbalance_strategy=imbalance_strategy,
        random_seed=random_seed,
        fit_full_model=True,
    )


def _tool_tune_hyperparameters_optuna(
    prepared: PreparedDataset,
    model_name: str,
    n_trials: int = 5,
    preprocessing_strategy: PreprocessingStrategy = PreprocessingStrategy.STANDARD,
    imbalance_strategy: ImbalanceStrategy = ImbalanceStrategy.NONE,
    random_seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Run bounded Optuna TPE tuning on fixed CV splits (strictly train+val)."""
    t0 = time.perf_counter()
    total_fits = 0
    best_params: dict[str, Any] = {}
    n_samples = len(prepared.X_train_val)

    def objective(trial: optuna.Trial) -> float:
        nonlocal total_fits
        cand_params = suggest_optuna_params(trial, model_name, max_n_samples=n_samples)
        metrics, _ = evaluate_model_cv(
            prepared=prepared,
            model_name=model_name,
            params=cand_params,
            preprocessing_strategy=preprocessing_strategy,
            imbalance_strategy=imbalance_strategy,
            random_seed=random_seed,
            fit_full_model=False,
        )
        total_fits += int(metrics["n_model_fits"])
        trial.set_user_attr("resolved_params", cand_params)
        return float(metrics["cv_score"])

    sampler = optuna.samplers.TPESampler(seed=random_seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=max(1, n_trials), show_progress_bar=False)

    best_params = dict(study.best_trial.user_attrs["resolved_params"])
    final_metrics, fitted_model = evaluate_model_cv(
        prepared=prepared,
        model_name=model_name,
        params=best_params,
        preprocessing_strategy=preprocessing_strategy,
        imbalance_strategy=imbalance_strategy,
        random_seed=random_seed,
        fit_full_model=True,
    )
    best_trial_num = study.best_trial.number
    trials_summary: list[dict[str, Any]] = []
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None:
            trials_summary.append(
                {
                    "trial": int(t.number) + 1,
                    "cv_score": round(float(t.value), 6),
                    "params": dict(t.user_attrs.get("resolved_params", {})),
                    "is_best": t.number == best_trial_num,
                }
            )

    # Report exact cumulative fits (all tuning trial folds + 1 final refit on best)
    final_metrics["n_model_fits"] = total_fits + 1
    final_metrics["execution_time_seconds"] = round(time.perf_counter() - t0, 6)
    final_metrics["optuna_trials_summary"] = trials_summary
    return final_metrics, best_params, fitted_model


def _tool_compare_experiments(experiments: list[ExperimentResult]) -> list[dict[str, Any]]:
    ordered = sorted(
        experiments,
        key=lambda e: (e.cv_score, -e.cv_std, -e.execution_time_seconds),
        reverse=True,
    )
    return [
        {
            "rank": idx + 1,
            "experiment_id": e.experiment_id,
            "iteration": e.iteration,
            "model_name": e.model_name,
            "action": e.action.value,
            "preprocessing": e.preprocessing_strategy.value,
            "imbalance": e.imbalance_strategy.value,
            "train_score": round(e.train_score, 4),
            "cv_score": round(e.cv_score, 4),
            "cv_std": round(e.cv_std, 4),
            "n_model_fits": e.n_model_fits,
            "exec_time_s": round(e.execution_time_seconds, 3),
            "status": e.status.value,
            "source": e.decision_source.value,
        }
        for idx, e in enumerate(ordered)
    ]


def _tool_evaluate_final_model(
    prepared: PreparedDataset,
    fitted_model: Any,
    model_name: str,
    experiment_id: str,
) -> FinalTestEvaluation:
    """Delegate strictly to the locked TestSetVault."""
    return prepared.vault.evaluate_once(
        fitted_model=fitted_model,
        model_name=model_name,
        experiment_id=experiment_id,
    )


def create_default_tool_registry(memory: Any = None) -> ToolRegistry:
    """Build the default ToolRegistry containing all approved ML operations."""
    registry = ToolRegistry()
    registry.register("profile_dataset", "Profile tabular dataset metadata.", _tool_profile_dataset)
    registry.register("build_preprocessor", "Build leak-free ColumnTransformer.", _tool_build_preprocessor)
    registry.register("train_and_cv", "Train and cross-validate an approved model pipeline.", _tool_train_and_cv)
    registry.register(
        "tune_hyperparameters_optuna",
        "Run bounded Optuna hyperparameter optimization on fixed CV folds.",
        _tool_tune_hyperparameters_optuna,
    )
    registry.register(
        "handle_class_imbalance",
        "Train and CV with fold-safe class imbalance handling.",
        _tool_train_and_cv,
    )
    registry.register("compare_experiments", "Rank experiments by CV evidence.", _tool_compare_experiments)
    registry.register(
        "evaluate_final_model",
        "Evaluate the selected final model once on the unlocked TestSetVault.",
        _tool_evaluate_final_model,
    )
    if memory is not None:
        registry.register(
            "persist_experiment",
            "Persist experiment result to SQLite experiment memory.",
            memory.save_experiment,
        )
    return registry


class ToolExecutor:
    """Executes approved ExperimentPlans via the ToolRegistry."""

    def __init__(self, registry: ToolRegistry | None = None, random_seed: int = 42) -> None:
        self.registry = registry or create_default_tool_registry()
        self.random_seed = random_seed

    def execute_plan(
        self,
        plan: ExperimentPlan,
        prepared: PreparedDataset,
        session_id: str,
    ) -> tuple[ExperimentResult, Any]:
        """Dispatch a validated ExperimentPlan to the appropriate registered tool."""
        if plan.action == ActionType.STOP or plan.model_name is None:
            raise ValueError("Cannot execute a STOP plan or plan without a model.")

        model_name = plan.model_name
        resolved_params = dict(plan.allowed_parameters)
        if plan.action == ActionType.SIMPLIFY_MODEL and not resolved_params:
            resolved_params = dict(MODEL_REGISTRY[model_name].simplified_params)

        if plan.action == ActionType.TUNE_MODEL:
            tool_name = "tune_hyperparameters_optuna"
            metrics, best_params, fitted_model = self.registry.call(
                tool_name,
                prepared=prepared,
                model_name=model_name,
                n_trials=plan.n_optuna_trials or 5,
                preprocessing_strategy=plan.preprocessing_strategy,
                imbalance_strategy=plan.imbalance_strategy,
                random_seed=self.random_seed + plan.iteration,
            )
            resolved_params = best_params
        elif plan.action == ActionType.HANDLE_IMBALANCE:
            tool_name = "handle_class_imbalance"
            metrics, fitted_model = self.registry.call(
                tool_name,
                prepared=prepared,
                model_name=model_name,
                params=resolved_params,
                preprocessing_strategy=plan.preprocessing_strategy,
                imbalance_strategy=plan.imbalance_strategy,
                random_seed=self.random_seed,
            )
        else:
            tool_name = "train_and_cv"
            metrics, fitted_model = self.registry.call(
                tool_name,
                prepared=prepared,
                model_name=model_name,
                params=resolved_params,
                preprocessing_strategy=plan.preprocessing_strategy,
                imbalance_strategy=plan.imbalance_strategy,
                random_seed=self.random_seed,
            )

        result = ExperimentResult(
            experiment_id=f"exp_{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            iteration=plan.iteration,
            plan_signature=plan.plan_signature,
            action=plan.action,
            model_name=model_name,
            hyperparameters=resolved_params,
            preprocessing_strategy=plan.preprocessing_strategy,
            imbalance_strategy=plan.imbalance_strategy,
            primary_metric_name=prepared.primary_metric_name,
            tool_used=tool_name,
            decision_source=plan.decision_source,
            fallback_reason=plan.fallback_reason,
            llm_latency_seconds=plan.llm_latency_seconds,
            status=ExperimentStatus.REJECTED,  # Updated by ObservationEngine
            **metrics,
        )
        return result, fitted_model
