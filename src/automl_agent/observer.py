"""Observation and Evaluation Engine.

Produces evidence-based diagnostic hypotheses (explicitly phrased as hypotheses,
never certainties) and determines whether a candidate experiment should be
accepted or rejected purely from cross-validation evidence.
"""

from __future__ import annotations

from automl_agent.schemas import (
    DatasetProfile,
    DiagnosticHypothesis,
    ExperimentResult,
    ExperimentStatus,
    ObservationReport,
    TaskType,
)


class ObservationEngine:
    """Analyses experiment outcomes and decides acceptance using validation evidence."""

    def __init__(
        self,
        min_improvement_delta: float = 0.0005,
        overfit_gap_threshold: float = 0.08,
        high_variance_std_threshold: float = 0.05,
        underfit_classification_threshold: float = 0.70,
        underfit_regression_r2_threshold: float = 0.50,
    ) -> None:
        self.min_improvement_delta = min_improvement_delta
        self.overfit_gap_threshold = overfit_gap_threshold
        self.high_variance_std_threshold = high_variance_std_threshold
        self.underfit_classification_threshold = underfit_classification_threshold
        self.underfit_regression_r2_threshold = underfit_regression_r2_threshold

    def observe(
        self,
        candidate: ExperimentResult,
        current_best: ExperimentResult | None,
        profile: DatasetProfile,
        recent_history: list[ExperimentResult] | None = None,
    ) -> ObservationReport:
        """Evaluate candidate result, emit diagnostic hypotheses, and decide accept/reject."""
        train_cv_gap = float(candidate.train_score - candidate.cv_score)
        hypotheses: list[DiagnosticHypothesis] = []
        focus_areas: list[str] = []

        # --- Acceptance decision (strictly validation-evidence-based) ---
        if current_best is None:
            delta_vs_best = 0.0
            is_new_best = True
            accepted = True
            acceptance_reason = (
                f"Initial baseline established with CV {candidate.primary_metric_name}="
                f"{candidate.cv_score:.4f} (std={candidate.cv_std:.4f})."
            )
        else:
            delta_vs_best = float(candidate.cv_score - current_best.cv_score)
            if delta_vs_best > self.min_improvement_delta:
                is_new_best = True
                accepted = True
                acceptance_reason = (
                    f"Accepted: CV {candidate.primary_metric_name} improved by "
                    f"+{delta_vs_best:.4f} ({current_best.cv_score:.4f} -> {candidate.cv_score:.4f}), "
                    f"exceeding delta threshold {self.min_improvement_delta:.4f}."
                )
            elif (
                abs(delta_vs_best) <= self.min_improvement_delta
                and candidate.cv_std + 0.005 < current_best.cv_std
            ):
                is_new_best = True
                accepted = True
                acceptance_reason = (
                    f"Accepted on stability tie-break: CV score matched incumbent "
                    f"(delta={delta_vs_best:+.4f}) with lower fold variance "
                    f"({current_best.cv_std:.4f} -> {candidate.cv_std:.4f})."
                )
            else:
                is_new_best = False
                accepted = False
                acceptance_reason = (
                    f"Rejected: CV change ({delta_vs_best:+.4f}) did not surpass "
                    f"minimum improvement delta ({self.min_improvement_delta:.4f}) "
                    f"over incumbent best ({current_best.cv_score:.4f})."
                )

        candidate.status = (
            ExperimentStatus.ACCEPTED if accepted else ExperimentStatus.REJECTED
        )

        # --- Diagnostic hypotheses (evidence-based, non-dogmatic) ---
        if train_cv_gap >= self.overfit_gap_threshold:
            severity = "high" if train_cv_gap >= 0.15 else "medium"
            hypotheses.append(
                DiagnosticHypothesis(
                    hypothesis_type="possible_overfitting",
                    severity=severity,
                    statement=(
                        f"Hypothesis: {candidate.model_name} may be overfitting "
                        f"(train={candidate.train_score:.4f} vs CV={candidate.cv_score:.4f}, "
                        f"gap={train_cv_gap:.4f})."
                    ),
                    evidence={
                        "train_score": round(candidate.train_score, 4),
                        "cv_score": round(candidate.cv_score, 4),
                        "train_cv_gap": round(train_cv_gap, 4),
                    },
                )
            )
            focus_areas.append("SIMPLIFY_MODEL")

        if (
            profile.task_type == TaskType.CLASSIFICATION
            and candidate.train_score < self.underfit_classification_threshold
            and candidate.cv_score < self.underfit_classification_threshold
        ) or (
            profile.task_type == TaskType.REGRESSION
            and candidate.primary_metric_name == "r2"
            and candidate.train_score < self.underfit_regression_r2_threshold
            and candidate.cv_score < self.underfit_regression_r2_threshold
        ):
            hypotheses.append(
                DiagnosticHypothesis(
                    hypothesis_type="possible_underfitting",
                    severity="medium",
                    statement=(
                        f"Hypothesis: both train ({candidate.train_score:.4f}) and CV "
                        f"({candidate.cv_score:.4f}) scores are relatively low, suggesting "
                        "possible underfitting or limited model capacity/signal."
                    ),
                    evidence={
                        "train_score": round(candidate.train_score, 4),
                        "cv_score": round(candidate.cv_score, 4),
                    },
                )
            )
            focus_areas.extend(["TRY_MODEL", "TUNE_MODEL"])

        if candidate.cv_std >= self.high_variance_std_threshold:
            hypotheses.append(
                DiagnosticHypothesis(
                    hypothesis_type="high_cv_variance",
                    severity="medium" if candidate.cv_std < 0.10 else "high",
                    statement=(
                        f"Hypothesis: generalization stability may be weak "
                        f"(CV std={candidate.cv_std:.4f} across folds)."
                    ),
                    evidence={
                        "cv_std": round(candidate.cv_std, 4),
                        "fold_scores": candidate.fold_scores,
                    },
                )
            )
            focus_areas.append("CHANGE_PREPROCESSING")

        if (
            profile.task_type == TaskType.CLASSIFICATION
            and profile.is_imbalanced
            and candidate.f1_macro is not None
            and candidate.accuracy is not None
            and (candidate.accuracy - candidate.f1_macro) >= 0.05
        ):
            hypotheses.append(
                DiagnosticHypothesis(
                    hypothesis_type="class_imbalance_impact",
                    severity="medium",
                    statement=(
                        f"Hypothesis: class imbalance (ratio={profile.imbalance_ratio}) "
                        f"may be affecting minority classes (accuracy={candidate.accuracy:.4f} "
                        f"vs macro-F1={candidate.f1_macro:.4f})."
                    ),
                    evidence={
                        "accuracy": round(candidate.accuracy, 4),
                        "f1_macro": round(candidate.f1_macro, 4),
                        "imbalance_ratio": profile.imbalance_ratio,
                    },
                )
            )
            focus_areas.append("HANDLE_IMBALANCE")

        if current_best is not None:
            if accepted and delta_vs_best > self.min_improvement_delta:
                hypotheses.append(
                    DiagnosticHypothesis(
                        hypothesis_type="improvement_over_best",
                        severity="low",
                        statement=(
                            f"Candidate outperformed incumbent best by +{delta_vs_best:.4f} "
                            f"on CV {candidate.primary_metric_name}."
                        ),
                        evidence={"delta_vs_best": round(delta_vs_best, 4)},
                    )
                )
            elif delta_vs_best < -self.min_improvement_delta:
                hypotheses.append(
                    DiagnosticHypothesis(
                        hypothesis_type="degradation_over_best",
                        severity="low",
                        statement=(
                            f"Candidate degraded CV {candidate.primary_metric_name} by "
                            f"{delta_vs_best:.4f} compared to incumbent best."
                        ),
                        evidence={"delta_vs_best": round(delta_vs_best, 4)},
                    )
                )

        if recent_history and len(recent_history) >= 3:
            last_3 = [e.cv_score for e in recent_history[-3:]]
            spread = max(last_3) - min(last_3)
            if spread < self.min_improvement_delta:
                hypotheses.append(
                    DiagnosticHypothesis(
                        hypothesis_type="plateau_detected",
                        severity="low",
                        statement=(
                            f"Hypothesis: recent 3 experiments lie within a narrow band "
                            f"(spread={spread:.4f}), suggesting possible performance plateau."
                        ),
                        evidence={"last_3_scores": [round(x, 4) for x in last_3]},
                    )
                )
                focus_areas.append("STOP")

        if not hypotheses:
            hypotheses.append(
                DiagnosticHypothesis(
                    hypothesis_type="strong_candidate",
                    severity="low",
                    statement=(
                        f"{candidate.model_name} shows balanced train/CV scores "
                        f"({candidate.train_score:.4f} / {candidate.cv_score:.4f}) "
                        f"with low fold variance (std={candidate.cv_std:.4f})."
                    ),
                    evidence={"cv_score": round(candidate.cv_score, 4)},
                )
            )

        summary = (
            f"Iter {candidate.iteration} ({candidate.action.value} -> {candidate.model_name}): "
            f"train={candidate.train_score:.4f}, CV={candidate.cv_score:.4f}±{candidate.cv_std:.4f}, "
            f"gap={train_cv_gap:.4f}. {acceptance_reason}"
        )

        # Deduplicate preserving order
        seen: set[str] = set()
        unique_focus = [f for f in focus_areas if not (f in seen or seen.add(f))]

        return ObservationReport(
            experiment_id=candidate.experiment_id,
            iteration=candidate.iteration,
            train_cv_gap=round(train_cv_gap, 6),
            delta_vs_best=round(delta_vs_best, 6),
            is_new_best=is_new_best,
            accepted=accepted,
            acceptance_reason=acceptance_reason,
            hypotheses=hypotheses,
            summary=summary,
            recommended_focus_areas=unique_focus,
        )
