"""Agent state management, lifecycle phase tracking, and budget enforcement."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from automl_agent.schemas import (
    AgentPhase,
    DatasetProfile,
    DecisionAuditRecord,
    ExperimentBudget,
    ExperimentResult,
    FinalTestEvaluation,
    ObservationReport,
    SessionSummary,
    utc_now_iso,
)


@dataclass
class AgentState:
    """Mutable runtime state owned exclusively by the Agent Controller."""

    dataset_profile: DatasetProfile
    budget: ExperimentBudget
    session_id: str = field(default_factory=lambda: f"sess_{uuid.uuid4().hex[:10]}")
    phase: AgentPhase = AgentPhase.IDLE
    iteration: int = 0
    started_at_monotonic: float = field(default_factory=time.perf_counter)
    created_at: str = field(default_factory=utc_now_iso)
    completed_at: str | None = None
    stop_reason: str | None = None
    stop_requested: bool = False

    # Counters & telemetry
    n_experiments_run: int = 0
    n_model_fits_used: int = 0
    n_llm_calls: int = 0
    n_fallback_calls: int = 0
    total_llm_latency_seconds: float = 0.0
    n_invalid_actions: int = 0
    n_repeated_plans: int = 0
    consecutive_rejections: int = 0
    consecutive_invalid_plans: int = 0

    # History & best tracking
    experiments: list[ExperimentResult] = field(default_factory=list)
    observations: list[ObservationReport] = field(default_factory=list)
    decisions: list[DecisionAuditRecord] = field(default_factory=list)
    tried_signatures: set[str] = field(default_factory=set)
    failed_signatures: set[str] = field(default_factory=set)
    phase_history: list[tuple[str, str]] = field(default_factory=list)

    baseline_experiment: ExperimentResult | None = None
    best_experiment: ExperimentResult | None = None
    best_fitted_model: Any = None
    final_test_evaluation: FinalTestEvaluation | None = None

    def transition(self, new_phase: AgentPhase) -> None:
        self.phase = new_phase
        self.phase_history.append((new_phase.value, utc_now_iso()))

    @property
    def elapsed_seconds(self) -> float:
        return float(time.perf_counter() - self.started_at_monotonic)

    @property
    def remaining_experiments(self) -> int:
        return max(0, self.budget.max_experiments - self.n_experiments_run)

    @property
    def remaining_fits(self) -> int:
        return max(0, self.budget.max_model_fits - self.n_model_fits_used)

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.budget.max_wall_clock_seconds - self.elapsed_seconds)

    def check_stopping_condition(self) -> str | None:
        """Return a human-readable stopping reason if any budget/safety limit is hit."""
        if self.stop_requested:
            return "User requested agent stop."
        if self.n_experiments_run >= self.budget.max_experiments:
            return (
                f"Experiment budget exhausted "
                f"({self.n_experiments_run}/{self.budget.max_experiments})."
            )
        if self.n_model_fits_used >= self.budget.max_model_fits:
            return (
                f"Model-fit budget exhausted "
                f"({self.n_model_fits_used}/{self.budget.max_model_fits})."
            )
        if self.elapsed_seconds >= self.budget.max_wall_clock_seconds:
            return (
                f"Wall-clock budget exhausted "
                f"({self.elapsed_seconds:.1f}s/{self.budget.max_wall_clock_seconds:.1f}s)."
            )
        if self.consecutive_invalid_plans >= self.budget.max_consecutive_invalid_plans:
            return (
                f"Stopped after {self.consecutive_invalid_plans} consecutive "
                "invalid/rejected plans."
            )
        if self.consecutive_rejections >= self.budget.max_consecutive_rejections:
            return (
                f"Early stop: {self.consecutive_rejections} consecutive experiments "
                "did not improve validation score."
            )
        return None

    def get_experiment_history_summary(self, max_items: int = 12) -> list[dict[str, Any]]:
        """Build privacy-safe compact experiment summary list for LLM reasoning."""
        recent = self.experiments[-max_items:]
        summary: list[dict[str, Any]] = []
        for exp in recent:
            summary.append(
                {
                    "iteration": exp.iteration,
                    "action": exp.action.value,
                    "model_name": exp.model_name,
                    "preprocessing": exp.preprocessing_strategy.value,
                    "imbalance_strategy": exp.imbalance_strategy.value,
                    "hyperparameters": exp.hyperparameters,
                    "train_score": round(exp.train_score, 4),
                    "cv_score": round(exp.cv_score, 4),
                    "cv_std": round(exp.cv_std, 4),
                    "train_cv_gap": round(exp.train_score - exp.cv_score, 4),
                    "n_model_fits": exp.n_model_fits,
                    "exec_time_s": round(exp.execution_time_seconds, 3),
                    "status": exp.status.value,
                    "plan_signature": exp.plan_signature,
                }
            )
        return summary

    def to_session_summary(self) -> SessionSummary:
        baseline_cv = (
            self.baseline_experiment.cv_score
            if self.baseline_experiment is not None
            else None
        )
        best_cv = (
            self.best_experiment.cv_score if self.best_experiment is not None else None
        )
        improvement = (
            round(best_cv - baseline_cv, 6)
            if (baseline_cv is not None and best_cv is not None)
            else 0.0
        )
        return SessionSummary(
            session_id=self.session_id,
            dataset_id=self.dataset_profile.dataset_id,
            dataset_name=self.dataset_profile.dataset_name,
            target_column=self.dataset_profile.target_column,
            task_type=self.dataset_profile.task_type,
            phase=self.phase,
            stop_reason=self.stop_reason,
            n_experiments_run=self.n_experiments_run,
            n_model_fits_used=self.n_model_fits_used,
            n_llm_calls=self.n_llm_calls,
            n_fallback_calls=self.n_fallback_calls,
            total_llm_latency_seconds=round(self.total_llm_latency_seconds, 4),
            total_runtime_seconds=round(self.elapsed_seconds, 4),
            n_invalid_actions=self.n_invalid_actions,
            n_repeated_plans=self.n_repeated_plans,
            best_experiment_id=(
                self.best_experiment.experiment_id if self.best_experiment else None
            ),
            best_model_name=(
                self.best_experiment.model_name if self.best_experiment else None
            ),
            best_cv_score=best_cv,
            baseline_cv_score=baseline_cv,
            validation_improvement=improvement,
            final_test_evaluation=self.final_test_evaluation,
            created_at=self.created_at,
            completed_at=self.completed_at,
        )
