"""Shared Pydantic schemas for the Autonomous AutoML Agent.

All communication across Perception, Reasoning, Planning, Validation,
Tool Execution, Observation, Memory, and Controller layers passes through
these strictly typed data models.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Core Enums
# ---------------------------------------------------------------------------


class TaskType(str, Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class AgentPhase(str, Enum):
    IDLE = "IDLE"
    PERCEIVE = "PERCEIVE"
    BASELINE = "BASELINE"
    REASON = "REASON"
    PLAN = "PLAN"
    VALIDATE = "VALIDATE"
    ACT = "ACT"
    OBSERVE = "OBSERVE"
    REMEMBER = "REMEMBER"
    FINAL_EVALUATION = "FINAL_EVALUATION"
    REPORT = "REPORT"
    COMPLETED = "COMPLETED"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


class ActionType(str, Enum):
    TRY_MODEL = "TRY_MODEL"
    TUNE_MODEL = "TUNE_MODEL"
    HANDLE_IMBALANCE = "HANDLE_IMBALANCE"
    SIMPLIFY_MODEL = "SIMPLIFY_MODEL"
    CHANGE_PREPROCESSING = "CHANGE_PREPROCESSING"
    STOP = "STOP"


class DecisionSource(str, Enum):
    LLM_GEMINI = "llm_gemini"
    DETERMINISTIC_FALLBACK = "deterministic_fallback"
    SYSTEM_BASELINE = "system_baseline"
    SYSTEM_GUARD = "system_guard"


class PreprocessingStrategy(str, Enum):
    STANDARD = "standard"
    ROBUST = "robust"
    MINMAX = "minmax"
    NONE = "none"


class ImbalanceStrategy(str, Enum):
    NONE = "none"
    CLASS_WEIGHT_BALANCED = "class_weight_balanced"
    RANDOM_OVERSAMPLE = "random_oversample"


class ExperimentStatus(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    INVALID = "invalid"
    FAILED = "failed"
    SKIPPED = "skipped"


# ---------------------------------------------------------------------------
# Perception Schemas (aggregate metadata only — never raw dataset rows)
# ---------------------------------------------------------------------------


class FeatureProfile(BaseModel):
    name: str
    dtype: str
    kind: Literal["numerical", "categorical", "boolean", "datetime", "other"]
    missing_count: int = 0
    missing_rate: float = 0.0
    n_unique: int = 0
    cardinality_ratio: float = 0.0
    is_constant: bool = False
    is_id_like: bool = False
    # Aggregate numerical statistics (None for non-numeric)
    mean: float | None = None
    std: float | None = None
    min_value: float | None = None
    max_value: float | None = None
    median: float | None = None
    skewness: float | None = None
    outlier_rate_iqr: float | None = None


class LeakageIndicator(BaseModel):
    feature_name: str
    indicator_type: Literal[
        "high_target_correlation",
        "near_perfect_mutual_info",
        "identifier_column",
        "duplicate_rows",
        "constant_feature",
        "target_name_overlap",
    ]
    severity: Literal["low", "medium", "high"]
    score: float | None = None
    description: str


class DatasetProfile(BaseModel):
    dataset_id: str
    dataset_name: str
    target_column: str
    task_type: TaskType
    n_rows: int
    n_cols: int
    n_features: int
    numerical_features: list[str]
    categorical_features: list[str]
    missing_total_cells: int
    missing_rate_overall: float
    duplicate_row_count: int
    duplicate_row_rate: float
    # Target summary (aggregate counts/stats only — no raw rows)
    n_classes: int | None = None
    class_distribution: dict[str, int] | None = None
    class_proportions: dict[str, float] | None = None
    imbalance_ratio: float | None = None
    is_imbalanced: bool = False
    target_mean: float | None = None
    target_std: float | None = None
    target_min: float | None = None
    target_max: float | None = None
    # Computational & quality cues
    size_category: Literal["tiny", "small", "medium", "large"]
    estimated_memory_mb: float
    high_cardinality_features: list[str] = Field(default_factory=list)
    constant_features: list[str] = Field(default_factory=list)
    leakage_indicators: list[LeakageIndicator] = Field(default_factory=list)
    features: list[FeatureProfile] = Field(default_factory=list)
    primary_metric: str = "f1_macro"

    def to_llm_summary(self) -> dict[str, Any]:
        """Return privacy-minimized aggregate metadata dict safe for LLM context."""
        return {
            "dataset_name": self.dataset_name,
            "target_column": self.target_column,
            "task_type": self.task_type.value,
            "primary_metric": self.primary_metric,
            "n_rows": self.n_rows,
            "n_features": self.n_features,
            "n_numerical": len(self.numerical_features),
            "n_categorical": len(self.categorical_features),
            "missing_rate_overall": round(self.missing_rate_overall, 4),
            "duplicate_row_rate": round(self.duplicate_row_rate, 4),
            "n_classes": self.n_classes,
            "class_proportions": (
                {k: round(v, 4) for k, v in self.class_proportions.items()}
                if self.class_proportions and len(self.class_proportions) <= 20
                else None
            ),
            "imbalance_ratio": (
                round(self.imbalance_ratio, 3) if self.imbalance_ratio else None
            ),
            "is_imbalanced": self.is_imbalanced,
            "size_category": self.size_category,
            "n_high_cardinality_features": len(self.high_cardinality_features),
            "n_constant_features": len(self.constant_features),
            "leakage_warnings": [
                {
                    "type": w.indicator_type,
                    "severity": w.severity,
                    "feature_index_note": w.description,
                }
                for w in self.leakage_indicators[:10]
            ],
            "numerical_summary": {
                "n_skewed": sum(
                    1
                    for f in self.features
                    if f.skewness is not None and abs(f.skewness) > 1.0
                ),
                "n_with_outliers": sum(
                    1
                    for f in self.features
                    if f.outlier_rate_iqr is not None and f.outlier_rate_iqr > 0.05
                ),
                "n_with_missing": sum(1 for f in self.features if f.missing_count > 0),
            },
        }


# ---------------------------------------------------------------------------
# Reasoning & Planning Schemas
# ---------------------------------------------------------------------------


class LLMDecisionResponse(BaseModel):
    """Strict JSON schema that the LLM must return."""

    analysis_summary: str = Field(..., min_length=5, max_length=1200)
    identified_weaknesses: list[str] = Field(default_factory=list, max_length=8)
    alternatives_considered: list[str] = Field(default_factory=list, max_length=6)
    recommended_action: ActionType
    selected_model: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    preprocessing_strategy: PreprocessingStrategy | None = None
    imbalance_strategy: ImbalanceStrategy | None = None
    n_optuna_trials: int | None = Field(default=None, ge=1, le=30)
    objective: str = Field(..., min_length=5, max_length=400)
    reason: str = Field(..., min_length=5, max_length=800)
    expected_benefit: str = Field(..., min_length=3, max_length=400)
    evidence_used: list[str] = Field(default_factory=list, max_length=10)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class ReasoningResult(BaseModel):
    """Envelope wrapping either a real LLM decision or a transparent fallback."""

    decision: LLMDecisionResponse
    decision_source: DecisionSource
    provider_name: str
    model_name: str | None = None
    latency_seconds: float = 0.0
    raw_response_text: str | None = None
    fallback_reason: str | None = None
    timestamp: str = Field(default_factory=utc_now_iso)


class ExperimentPlan(BaseModel):
    """Executable, structured plan produced by the Planning Engine."""

    plan_id: str
    iteration: int
    action: ActionType
    objective: str
    model_name: str | None = None
    allowed_parameters: dict[str, Any] = Field(default_factory=dict)
    preprocessing_strategy: PreprocessingStrategy = PreprocessingStrategy.STANDARD
    imbalance_strategy: ImbalanceStrategy = ImbalanceStrategy.NONE
    n_optuna_trials: int = 0
    reason: str
    expected_benefit: str
    evidence_used: list[str] = Field(default_factory=list)
    estimated_cost_fits: int = 0
    decision_source: DecisionSource
    fallback_reason: str | None = None
    plan_signature: str
    llm_latency_seconds: float = 0.0
    analysis_summary: str = ""
    identified_weaknesses: list[str] = Field(default_factory=list)
    alternatives_considered: list[str] = Field(default_factory=list)
    confidence: float = 0.5


# ---------------------------------------------------------------------------
# Rule-Based Validation Schemas
# ---------------------------------------------------------------------------


class ValidationCheck(BaseModel):
    rule_name: str
    passed: bool
    severity: Literal["info", "warning", "error"] = "error"
    message: str


class ValidationResult(BaseModel):
    approved: bool
    checks: list[ValidationCheck] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    sanitized_plan: ExperimentPlan | None = None
    timestamp: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Execution & Observation Schemas
# ---------------------------------------------------------------------------


class ExperimentResult(BaseModel):
    experiment_id: str
    session_id: str
    iteration: int
    plan_signature: str
    action: ActionType
    model_name: str
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    preprocessing_strategy: PreprocessingStrategy
    imbalance_strategy: ImbalanceStrategy
    primary_metric_name: str
    train_score: float
    cv_score: float
    cv_std: float
    fold_scores: list[float] = Field(default_factory=list)
    # Detailed classification metrics (None for regression)
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1_macro: float | None = None
    f1_weighted: float | None = None
    confusion_matrix: list[list[int]] | None = None
    class_labels: list[str] | None = None
    # Detailed regression metrics (None for classification)
    mae: float | None = None
    mse: float | None = None
    rmse: float | None = None
    r2: float | None = None
    # Operational telemetry
    execution_time_seconds: float
    n_model_fits: int
    tool_used: str
    decision_source: DecisionSource
    fallback_reason: str | None = None
    llm_latency_seconds: float = 0.0
    status: ExperimentStatus = ExperimentStatus.REJECTED
    optuna_trials_summary: list[dict[str, Any]] | None = None
    model_artifact_path: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class DiagnosticHypothesis(BaseModel):
    hypothesis_type: Literal[
        "possible_overfitting",
        "possible_underfitting",
        "high_cv_variance",
        "class_imbalance_impact",
        "weak_generalization",
        "improvement_over_best",
        "degradation_over_best",
        "plateau_detected",
        "strong_candidate",
    ]
    severity: Literal["low", "medium", "high"]
    statement: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class ObservationReport(BaseModel):
    experiment_id: str
    iteration: int
    train_cv_gap: float
    delta_vs_best: float
    is_new_best: bool
    accepted: bool
    acceptance_reason: str
    hypotheses: list[DiagnosticHypothesis] = Field(default_factory=list)
    summary: str
    recommended_focus_areas: list[str] = Field(default_factory=list)


class FinalTestEvaluation(BaseModel):
    model_name: str
    experiment_id: str
    primary_metric_name: str
    primary_metric_score: float
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1_macro: float | None = None
    f1_weighted: float | None = None
    confusion_matrix: list[list[int]] | None = None
    class_labels: list[str] | None = None
    mae: float | None = None
    mse: float | None = None
    rmse: float | None = None
    r2: float | None = None
    test_size_rows: int
    evaluated_at: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Budget & Session State Schemas
# ---------------------------------------------------------------------------


class ExperimentBudget(BaseModel):
    max_experiments: int = Field(default=8, ge=1, le=50)
    max_model_fits: int = Field(default=80, ge=5, le=2000)
    max_wall_clock_seconds: float = Field(default=300.0, gt=0)
    max_consecutive_rejections: int = Field(default=15, ge=1, le=20)
    max_consecutive_invalid_plans: int = Field(default=3, ge=1, le=10)
    min_improvement_delta: float = Field(default=0.0005, ge=0.0)


class DecisionAuditRecord(BaseModel):
    iteration: int
    phase: AgentPhase
    decision_source: DecisionSource
    fallback_reason: str | None = None
    analysis_summary: str
    proposed_action: ActionType
    selected_model: str | None = None
    objective: str
    reason: str
    expected_benefit: str
    evidence_used: list[str] = Field(default_factory=list)
    validation_approved: bool
    validation_messages: list[str] = Field(default_factory=list)
    executed: bool = False
    outcome_status: ExperimentStatus | None = None
    cv_score: float | None = None
    delta_vs_best: float | None = None
    llm_latency_seconds: float = 0.0
    plan_signature: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)


class SessionSummary(BaseModel):
    session_id: str
    dataset_id: str
    dataset_name: str
    target_column: str
    task_type: TaskType
    phase: AgentPhase
    stop_reason: str | None = None
    n_experiments_run: int = 0
    n_model_fits_used: int = 0
    n_llm_calls: int = 0
    n_fallback_calls: int = 0
    total_llm_latency_seconds: float = 0.0
    total_runtime_seconds: float = 0.0
    n_invalid_actions: int = 0
    n_repeated_plans: int = 0
    best_experiment_id: str | None = None
    best_model_name: str | None = None
    best_cv_score: float | None = None
    baseline_cv_score: float | None = None
    validation_improvement: float = 0.0
    final_test_evaluation: FinalTestEvaluation | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    completed_at: str | None = None
