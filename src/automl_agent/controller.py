"""Agent Core / Controller implementing the genuine closed-loop autonomous cycle:

PERCEIVE -> BASELINE -> REASON -> PLAN -> VALIDATE -> ACT -> OBSERVE -> REMEMBER -> REPEAT
-> FINAL_EVALUATION (single untouched test-set check) -> REPORT
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd

from automl_agent.config import Settings, load_settings
from automl_agent.logging_config import get_logger
from automl_agent.memory import ExperimentMemory
from automl_agent.ml.baseline import run_baseline_experiment
from automl_agent.ml.splits import PreparedDataset, prepare_dataset_splits
from automl_agent.observer import ObservationEngine
from automl_agent.perception import PerceptionEngine
from automl_agent.planner import PlanningEngine
from automl_agent.reasoning import LLMProvider, ReasoningEngine
from automl_agent.schemas import (
    ActionType,
    AgentPhase,
    DatasetProfile,
    DecisionAuditRecord,
    ExperimentBudget,
    ExperimentStatus,
    SessionSummary,
    TaskType,
    utc_now_iso,
)
from automl_agent.security import sanitize_filename, save_model_safely
from automl_agent.state import AgentState
from automl_agent.tools import ToolExecutor, create_default_tool_registry
from automl_agent.validator import SafetyValidator

logger = get_logger("controller")

StepCallback = Callable[[str, dict[str, Any]], None]


class AgentController:
    """Central autonomous coordinator orchestrating all agent subsystems."""

    def __init__(
        self,
        settings: Settings | None = None,
        memory: ExperimentMemory | None = None,
        llm_provider: LLMProvider | None = None,
        random_seed: int | None = None,
        persist_models: bool = True,
    ) -> None:
        self.settings = settings or load_settings()
        self.settings.ensure_directories()
        self.random_seed = (
            self.settings.default_random_seed if random_seed is None else random_seed
        )
        self.persist_models = persist_models

        self.perception = PerceptionEngine()
        self.memory = memory or ExperimentMemory(self.settings.sqlite_db_path)
        self.reasoning = ReasoningEngine(settings=self.settings, provider=llm_provider)
        self.planner = PlanningEngine()
        self.validator = SafetyValidator()
        self.registry = create_default_tool_registry(memory=self.memory)
        self.executor = ToolExecutor(registry=self.registry, random_seed=self.random_seed)
        self.observer = ObservationEngine(
            min_improvement_delta=self.settings.default_min_improvement_delta
        )

        self.state: AgentState | None = None
        self.prepared: PreparedDataset | None = None
        self._stop_flag = False

    def request_stop(self) -> None:
        """Signal the controller to stop cleanly after the current step."""
        self._stop_flag = True
        if self.state is not None:
            self.state.stop_requested = True

    def _emit(self, callback: StepCallback | None, event: str, payload: dict[str, Any]) -> None:
        if callback is not None:
            callback(event, payload)

    def run(
        self,
        df: pd.DataFrame,
        target_column: str,
        dataset_name: str = "uploaded_dataset",
        budget: ExperimentBudget | None = None,
        task_override: TaskType | None = None,
        primary_metric: str | None = None,
        n_splits: int | None = None,
        test_size: float | None = None,
        step_callback: StepCallback | None = None,
    ) -> SessionSummary:
        """Execute the full autonomous experiment loop end-to-end."""
        self._stop_flag = False
        effective_budget = budget or ExperimentBudget(
            max_experiments=self.settings.default_max_experiments,
            max_model_fits=self.settings.default_max_model_fits,
            max_wall_clock_seconds=self.settings.default_max_wall_clock_seconds,
            min_improvement_delta=self.settings.default_min_improvement_delta,
        )
        self.observer.min_improvement_delta = effective_budget.min_improvement_delta
        effective_splits = n_splits or self.settings.default_cv_folds
        effective_test_size = test_size or self.settings.default_test_size

        # ---------------- 1. PERCEIVE ----------------
        profile: DatasetProfile = self.perception.profile(
            df=df,
            target_column=target_column,
            dataset_name=dataset_name,
            task_override=task_override,
            primary_metric=primary_metric,
        )
        state = AgentState(dataset_profile=profile, budget=effective_budget)
        self.state = state
        state.transition(AgentPhase.PERCEIVE)
        self.memory.save_dataset_profile(profile)
        self.memory.save_session_summary(state.to_session_summary())
        self._emit(step_callback, "phase", {"phase": AgentPhase.PERCEIVE.value, "profile": profile})
        logger.info(
            "Session %s | PERCEIVE %s (%d rows, %d features, task=%s, imbalanced=%s)",
            state.session_id,
            dataset_name,
            profile.n_rows,
            profile.n_features,
            profile.task_type.value,
            profile.is_imbalanced,
        )

        # Exclude constant and ID-like columns from modeling to prevent OOM / memorization
        excluded_cols = set(profile.constant_features) | {
            f.name for f in profile.features if f.is_id_like
        }
        model_num = [c for c in profile.numerical_features if c not in excluded_cols]
        model_cat = [c for c in profile.categorical_features if c not in excluded_cols]
        if not model_num and not model_cat:
            model_num = list(profile.numerical_features)
            model_cat = list(profile.categorical_features)
        elif excluded_cols:
            logger.info(
                "Session %s | Excluded %d constant/ID-like columns from modeling: %s",
                state.session_id,
                len(excluded_cols),
                sorted(excluded_cols)[:10],
            )

        # Prepare strictly isolated train/val vs locked final test split
        prepared = prepare_dataset_splits(
            df=df,
            target_column=target_column,
            task_type=profile.task_type,
            numerical_features=model_num,
            categorical_features=model_cat,
            primary_metric_name=profile.primary_metric,
            test_size=effective_test_size,
            n_splits=effective_splits,
            random_seed=self.random_seed,
        )
        self.prepared = prepared

        # ---------------- 2. BASELINE ----------------
        state.transition(AgentPhase.BASELINE)
        self._emit(step_callback, "phase", {"phase": AgentPhase.BASELINE.value})
        baseline_exp, baseline_model = run_baseline_experiment(
            prepared=prepared,
            session_id=state.session_id,
            random_seed=self.random_seed,
        )
        baseline_obs = self.observer.observe(
            candidate=baseline_exp,
            current_best=None,
            profile=profile,
            recent_history=[],
        )
        state.baseline_experiment = baseline_exp
        state.best_experiment = baseline_exp
        state.best_fitted_model = baseline_model
        state.experiments.append(baseline_exp)
        state.observations.append(baseline_obs)
        state.tried_signatures.add(baseline_exp.plan_signature)
        state.n_experiments_run += 1
        state.n_model_fits_used += baseline_exp.n_model_fits

        self.memory.save_experiment(baseline_exp)
        self.memory.save_observation(state.session_id, baseline_obs)
        self._emit(
            step_callback,
            "experiment",
            {"experiment": baseline_exp, "observation": baseline_obs},
        )
        logger.info(
            "Session %s | BASELINE %s CV=%.4f±%.4f (fits=%d)",
            state.session_id,
            baseline_exp.model_name,
            baseline_exp.cv_score,
            baseline_exp.cv_std,
            baseline_exp.n_model_fits,
        )

        # ---------------- 3. CLOSED AUTONOMOUS LOOP ----------------
        recent_rejections: list[str] = []
        while True:
            if self._stop_flag:
                state.stop_requested = True

            stop_reason = state.check_stopping_condition()
            if stop_reason is not None:
                state.stop_reason = stop_reason
                logger.info("Session %s | Stopping loop: %s", state.session_id, stop_reason)
                break

            state.iteration += 1
            # Retrieve persisted history from SQLite memory before reasoning
            persisted_exps = self.memory.get_session_experiments(state.session_id)
            history_summary = [
                {
                    "iteration": e.iteration,
                    "action": e.action.value,
                    "model_name": e.model_name,
                    "preprocessing": e.preprocessing_strategy.value,
                    "imbalance_strategy": e.imbalance_strategy.value,
                    "hyperparameters": e.hyperparameters,
                    "train_score": round(e.train_score, 4),
                    "cv_score": round(e.cv_score, 4),
                    "cv_std": round(e.cv_std, 4),
                    "train_cv_gap": round(e.train_score - e.cv_score, 4),
                    "n_model_fits": e.n_model_fits,
                    "exec_time_s": round(e.execution_time_seconds, 3),
                    "status": e.status.value,
                    "plan_signature": e.plan_signature,
                }
                for e in persisted_exps[-12:]
            ]

            # --- REASON ---
            state.transition(AgentPhase.REASON)
            self._emit(step_callback, "phase", {"phase": AgentPhase.REASON.value, "iteration": state.iteration})
            reasoning = self.reasoning.reason(
                profile=profile,
                history=history_summary,
                latest_observation=state.observations[-1] if state.observations else None,
                best_experiment=state.best_experiment,
                remaining_experiments=state.remaining_experiments,
                remaining_fits=state.remaining_fits,
                remaining_seconds=state.remaining_seconds,
                previous_rejections=recent_rejections,
                n_splits=prepared.n_splits,
            )
            if reasoning.decision_source.value == "llm_gemini":
                state.n_llm_calls += 1
                state.total_llm_latency_seconds += reasoning.latency_seconds
            else:
                state.n_fallback_calls += 1

            # --- PLAN ---
            state.transition(AgentPhase.PLAN)
            plan = self.planner.build_plan(
                reasoning=reasoning,
                profile=profile,
                iteration=state.iteration,
                n_splits=prepared.n_splits,
                tried_signatures=state.tried_signatures,
                remaining_fits=state.remaining_fits,
            )
            self._emit(step_callback, "plan", {"plan": plan, "reasoning": reasoning})

            # --- VALIDATE (independent deterministic engine) ---
            state.transition(AgentPhase.VALIDATE)
            validation = self.validator.validate(
                plan=plan,
                profile=profile,
                budget=effective_budget,
                n_experiments_run=state.n_experiments_run,
                n_model_fits_used=state.n_model_fits_used,
                elapsed_seconds=state.elapsed_seconds,
                tried_signatures=state.tried_signatures,
                test_vault_locked=prepared.vault.is_locked,
                n_splits=prepared.n_splits,
            )
            self._emit(step_callback, "validation", {"plan": plan, "validation": validation})

            audit = DecisionAuditRecord(
                iteration=state.iteration,
                phase=AgentPhase.VALIDATE,
                decision_source=plan.decision_source,
                fallback_reason=plan.fallback_reason,
                analysis_summary=plan.analysis_summary,
                proposed_action=plan.action,
                selected_model=plan.model_name,
                objective=plan.objective,
                reason=plan.reason,
                expected_benefit=plan.expected_benefit,
                evidence_used=plan.evidence_used,
                validation_approved=validation.approved,
                validation_messages=(
                    validation.rejection_reasons
                    if not validation.approved
                    else [c.message for c in validation.checks if not c.passed]
                ),
                llm_latency_seconds=plan.llm_latency_seconds,
                plan_signature=plan.plan_signature,
            )

            if not validation.approved or validation.sanitized_plan is None:
                state.n_invalid_actions += 1
                state.consecutive_invalid_plans += 1
                if any("Duplicate" in r for r in validation.rejection_reasons):
                    state.n_repeated_plans += 1
                recent_rejections.extend(validation.rejection_reasons)
                audit.outcome_status = ExperimentStatus.INVALID
                state.decisions.append(audit)
                self.memory.save_decision(state.session_id, audit, plan=plan, validation=validation)
                logger.warning(
                    "Session %s | Iter %d | Plan REJECTED by validator: %s",
                    state.session_id,
                    state.iteration,
                    validation.rejection_reasons,
                )
                continue

            # Reset consecutive invalid counter once validator approves
            state.consecutive_invalid_plans = 0
            approved_plan = validation.sanitized_plan

            if approved_plan.action == ActionType.STOP:
                state.stop_reason = f"Agent decided to STOP: {approved_plan.reason}"
                audit.executed = False
                audit.outcome_status = ExperimentStatus.SKIPPED
                state.decisions.append(audit)
                self.memory.save_decision(state.session_id, audit, plan=approved_plan, validation=validation)
                logger.info("Session %s | Iter %d | Agent STOP: %s", state.session_id, state.iteration, approved_plan.reason)
                break

            # --- ACT ---
            state.transition(AgentPhase.ACT)
            self._emit(step_callback, "phase", {"phase": AgentPhase.ACT.value, "plan": approved_plan})
            try:
                exp_result, fitted_model = self.executor.execute_plan(
                    plan=approved_plan,
                    prepared=prepared,
                    session_id=state.session_id,
                )
            except Exception as exc:
                logger.exception("Execution error on iteration %d", state.iteration)
                state.failed_signatures.add(approved_plan.plan_signature)
                state.tried_signatures.add(approved_plan.plan_signature)
                state.consecutive_invalid_plans += 1
                audit.executed = True
                audit.outcome_status = ExperimentStatus.FAILED
                audit.validation_messages.append(f"Execution error: {type(exc).__name__}: {exc}")
                state.decisions.append(audit)
                self.memory.save_decision(state.session_id, audit, plan=approved_plan, validation=validation)
                recent_rejections.append(f"Execution failed for {approved_plan.model_name}: {exc}")
                continue

            # --- OBSERVE ---
            state.transition(AgentPhase.OBSERVE)
            obs = self.observer.observe(
                candidate=exp_result,
                current_best=state.best_experiment,
                profile=profile,
                recent_history=state.experiments,
            )

            # Update state strictly from observation evidence
            state.n_experiments_run += 1
            state.n_model_fits_used += exp_result.n_model_fits
            state.tried_signatures.add(approved_plan.plan_signature)
            state.experiments.append(exp_result)
            state.observations.append(obs)

            if obs.accepted:
                state.best_experiment = exp_result
                state.best_fitted_model = fitted_model
                state.consecutive_rejections = 0
            else:
                state.consecutive_rejections += 1

            audit.executed = True
            audit.outcome_status = exp_result.status
            audit.cv_score = exp_result.cv_score
            audit.delta_vs_best = obs.delta_vs_best
            state.decisions.append(audit)

            # --- REMEMBER ---
            state.transition(AgentPhase.REMEMBER)
            self.memory.save_experiment(exp_result)
            self.memory.save_observation(state.session_id, obs)
            self.memory.save_decision(state.session_id, audit, plan=approved_plan, validation=validation)
            self.memory.save_session_summary(state.to_session_summary())

            self._emit(
                step_callback,
                "experiment",
                {"experiment": exp_result, "observation": obs, "audit": audit},
            )
            logger.info(
                "Session %s | Iter %d | %s %s (%s) CV=%.4f±%.4f [%s]",
                state.session_id,
                state.iteration,
                approved_plan.action.value,
                exp_result.model_name,
                exp_result.decision_source.value,
                exp_result.cv_score,
                exp_result.cv_std,
                exp_result.status.value.upper(),
            )

        # ---------------- 4. SINGLE FINAL TEST EVALUATION ----------------
        state.transition(AgentPhase.FINAL_EVALUATION)
        self._emit(step_callback, "phase", {"phase": AgentPhase.FINAL_EVALUATION.value})
        if state.best_experiment is not None and state.best_fitted_model is not None:
            # If CV exploration used a stratified subsample, refit the winning model once on ALL train+val rows
            if (
                prepared.is_subsampled_for_cv
                and prepared.X_full_train_val is not None
                and prepared.y_full_train_val is not None
            ):
                from automl_agent.ml.baseline import _random_oversample_fold
                from automl_agent.ml.models import build_estimator
                from automl_agent.ml.preprocessing import build_full_pipeline
                from automl_agent.schemas import ImbalanceStrategy

                X_refit = prepared.X_full_train_val
                y_refit = prepared.y_full_train_val
                if (
                    prepared.task_type == TaskType.CLASSIFICATION
                    and state.best_experiment.imbalance_strategy == ImbalanceStrategy.RANDOM_OVERSAMPLE
                ):
                    X_refit, y_refit = _random_oversample_fold(X_refit, y_refit, seed=self.random_seed)

                full_est = build_estimator(
                    model_name=state.best_experiment.model_name,
                    params=state.best_experiment.hyperparameters,
                    imbalance_strategy=state.best_experiment.imbalance_strategy,
                    random_seed=self.random_seed,
                )
                refitted = build_full_pipeline(
                    estimator=full_est,
                    numerical_features=prepared.numerical_features,
                    categorical_features=prepared.categorical_features,
                    strategy=state.best_experiment.preprocessing_strategy,
                )
                refitted.fit(X_refit, y_refit)
                state.best_fitted_model = refitted
                state.n_model_fits_used += 1
                logger.info(
                    "Session %s | Refit winning model %s on full train+val (%d rows)",
                    state.session_id,
                    state.best_experiment.model_name,
                    len(X_refit),
                )

            prepared.vault.unlock_for_final_evaluation()
            final_eval = self.registry.call(
                "evaluate_final_model",
                prepared=prepared,
                fitted_model=state.best_fitted_model,
                model_name=state.best_experiment.model_name,
                experiment_id=state.best_experiment.experiment_id,
            )
            state.final_test_evaluation = final_eval

            if self.persist_models:
                model_filename = sanitize_filename(
                    f"{state.session_id}_{state.best_experiment.model_name}.skops"
                )
                model_path: Path = self.settings.data_dir / "models" / model_filename
                save_model_safely(
                    state.best_fitted_model,
                    model_path,
                    metadata={
                        "session_id": state.session_id,
                        "dataset_name": profile.dataset_name,
                        "target_column": profile.target_column,
                        "task_type": profile.task_type.value,
                        "model_name": state.best_experiment.model_name,
                        "hyperparameters": state.best_experiment.hyperparameters,
                        "cv_score": state.best_experiment.cv_score,
                        "final_test_score": final_eval.primary_metric_score,
                        "created_at": utc_now_iso(),
                    },
                )
                state.best_experiment.model_artifact_path = str(model_path)
                self.memory.save_experiment(state.best_experiment)

        # ---------------- 5. REPORT & COMPLETE ----------------
        state.transition(AgentPhase.REPORT)
        state.completed_at = utc_now_iso()
        final_phase = AgentPhase.STOPPED if state.stop_requested else AgentPhase.COMPLETED
        state.transition(final_phase)
        summary = state.to_session_summary()
        self.memory.save_session_summary(summary)
        self._emit(step_callback, "completed", {"summary": summary})
        return summary
