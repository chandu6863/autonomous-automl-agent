"""Report generation for experiment runs, decision audits, and research exports."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from automl_agent.schemas import (
    DatasetProfile,
    DecisionAuditRecord,
    ExperimentResult,
    ObservationReport,
    SessionSummary,
)


def experiments_to_dataframe(experiments: list[ExperimentResult]) -> pd.DataFrame:
    rows = []
    for e in experiments:
        rows.append(
            {
                "Iteration": e.iteration,
                "Experiment ID": e.experiment_id,
                "Action": e.action.value,
                "Model": e.model_name,
                "Preprocessing": e.preprocessing_strategy.value,
                "Imbalance": e.imbalance_strategy.value,
                "Train Score": round(e.train_score, 4),
                "CV Score": round(e.cv_score, 4),
                "CV Std": round(e.cv_std, 4),
                "Accuracy": round(e.accuracy, 4) if e.accuracy is not None else None,
                "F1 Macro": round(e.f1_macro, 4) if e.f1_macro is not None else None,
                "RMSE": round(e.rmse, 4) if e.rmse is not None else None,
                "R2": round(e.r2, 4) if e.r2 is not None else None,
                "Model Fits": e.n_model_fits,
                "Time (s)": round(e.execution_time_seconds, 3),
                "Decision Source": e.decision_source.value,
                "Fallback Reason": e.fallback_reason or "",
                "Status": e.status.value.upper(),
            }
        )
    return pd.DataFrame(rows)


def decisions_to_dataframe(decisions: list[DecisionAuditRecord]) -> pd.DataFrame:
    rows = []
    for d in decisions:
        rows.append(
            {
                "Iteration": d.iteration,
                "Source": d.decision_source.value,
                "Fallback Reason": d.fallback_reason or "",
                "Action": d.proposed_action.value,
                "Model": d.selected_model or "-",
                "Validator Approved": "YES" if d.validation_approved else "NO",
                "Outcome": d.outcome_status.value.upper() if d.outcome_status else "-",
                "CV Score": round(d.cv_score, 4) if d.cv_score is not None else None,
                "Delta vs Best": (
                    round(d.delta_vs_best, 4) if d.delta_vs_best is not None else None
                ),
                "LLM Latency (s)": round(d.llm_latency_seconds, 3),
                "Reason": d.reason,
            }
        )
    return pd.DataFrame(rows)


def generate_markdown_report(
    summary: SessionSummary,
    profile: DatasetProfile | None,
    experiments: list[ExperimentResult],
    decisions: list[DecisionAuditRecord],
    observations: list[ObservationReport],
) -> str:
    """Produce a structured, committee-ready Markdown experiment report."""
    lines: list[str] = [
        "# Autonomous AutoML Agent — Experiment Report",
        "",
        f"**Session ID:** `{summary.session_id}`  ",
        f"**Dataset:** `{summary.dataset_name}` (target: `{summary.target_column}`, task: `{summary.task_type.value}`)  ",
        f"**Status:** `{summary.phase.value}` — {summary.stop_reason or 'Completed'}  ",
        f"**Created:** {summary.created_at}  ",
        f"**Completed:** {summary.completed_at or 'N/A'}  ",
        "",
        "## 1. Executive Summary",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Best Model | `{summary.best_model_name or 'N/A'}` |",
        f"| Baseline CV Score | {f'{summary.baseline_cv_score:.4f}' if summary.baseline_cv_score is not None else 'N/A'} |",
        f"| Best CV Score | {f'{summary.best_cv_score:.4f}' if summary.best_cv_score is not None else 'N/A'} |",
        f"| Validation Improvement | {summary.validation_improvement:+.4f} |",
        f"| Experiments Executed | {summary.n_experiments_run} |",
        f"| Total Model Fits | {summary.n_model_fits_used} |",
        f"| Total Runtime (s) | {summary.total_runtime_seconds:.2f} |",
        f"| Real LLM Calls (Gemini) | {summary.n_llm_calls} |",
        f"| Deterministic Fallback Calls | {summary.n_fallback_calls} |",
        f"| Total LLM Latency (s) | {summary.total_llm_latency_seconds:.2f} |",
        f"| Invalid / Rejected Plans | {summary.n_invalid_actions} |",
        f"| Repeated Plans Caught | {summary.n_repeated_plans} |",
        "",
    ]

    if summary.final_test_evaluation is not None:
        ft = summary.final_test_evaluation
        lines.extend(
            [
                "## 2. Single Final Untouched Test-Set Evaluation",
                "",
                "> The test set remained locked inside `TestSetVault` throughout experiment selection and was evaluated exactly once after the loop ended.",
                "",
                f"- **Selected Model:** `{ft.model_name}` (`{ft.experiment_id}`)",
                f"- **Test Rows:** {ft.test_size_rows}",
                f"- **Primary Metric ({ft.primary_metric_name}):** `{ft.primary_metric_score:.4f}`",
            ]
        )
        if ft.accuracy is not None:
            lines.extend(
                [
                    f"- **Accuracy:** `{ft.accuracy:.4f}`",
                    f"- **Macro Precision:** `{ft.precision:.4f}`",
                    f"- **Macro Recall:** `{ft.recall:.4f}`",
                    f"- **Macro F1:** `{ft.f1_macro:.4f}`",
                    f"- **Weighted F1:** `{ft.f1_weighted:.4f}`",
                ]
            )
        if ft.rmse is not None:
            lines.extend(
                [
                    f"- **MAE:** `{ft.mae:.4f}`",
                    f"- **MSE:** `{ft.mse:.4f}`",
                    f"- **RMSE:** `{ft.rmse:.4f}`",
                    f"- **R²:** `{ft.r2:.4f}`",
                ]
            )
        lines.append("")

    if profile is not None:
        lines.extend(
            [
                "## 3. Dataset Profile (Aggregate Metadata Only)",
                "",
                f"- **Rows × Columns:** {profile.n_rows} × {profile.n_cols} ({profile.n_features} features)",
                f"- **Numerical / Categorical:** {len(profile.numerical_features)} / {len(profile.categorical_features)}",
                f"- **Overall Missing Rate:** {profile.missing_rate_overall*100:.2f}%",
                f"- **Duplicate Rows:** {profile.duplicate_row_count} ({profile.duplicate_row_rate*100:.2f}%)",
                f"- **Imbalanced:** `{profile.is_imbalanced}` (ratio: `{profile.imbalance_ratio}`)",
                f"- **Leakage Warnings:** {len(profile.leakage_indicators)}",
                "",
            ]
        )

    lines.extend(["## 4. Experiment History", ""])
    if experiments:
        lines.append(
            "| Iter | Action | Model | Preproc | Imbalance | Train | CV (mean±std) | Fits | Source | Status |"
        )
        lines.append("| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |")
        for e in experiments:
            lines.append(
                f"| {e.iteration} | `{e.action.value}` | `{e.model_name}` | "
                f"{e.preprocessing_strategy.value} | {e.imbalance_strategy.value} | "
                f"{e.train_score:.4f} | {e.cv_score:.4f}±{e.cv_std:.4f} | "
                f"{e.n_model_fits} | `{e.decision_source.value}` | **{e.status.value.upper()}** |"
            )
        lines.append("")

    lines.extend(["## 5. Agent Decision & Validation Audit Log", ""])
    if decisions:
        for d in decisions:
            badge = (
                "REAL LLM (Gemini)"
                if d.decision_source.value == "llm_gemini"
                else f"DETERMINISTIC FALLBACK ({d.fallback_reason or 'no_key'})"
            )
            val_label = "APPROVED" if d.validation_approved else "REJECTED"
            lines.extend(
                [
                    f"### Iteration {d.iteration}: `{d.proposed_action.value}` → `{d.selected_model or 'N/A'}`",
                    f"- **Decision Source:** {badge}",
                    f"- **Validator Verdict:** **{val_label}**",
                    f"- **Objective:** {d.objective}",
                    f"- **Reason:** {d.reason}",
                    f"- **Expected Benefit:** {d.expected_benefit}",
                    f"- **Outcome:** `{d.outcome_status.value if d.outcome_status else 'N/A'}`"
                    + (f" (CV={d.cv_score:.4f}, Δ={d.delta_vs_best:+.4f})" if d.cv_score is not None and d.delta_vs_best is not None else ""),
                ]
            )
            if d.validation_messages:
                lines.append(f"- **Validator Notes:** {'; '.join(d.validation_messages)}")
            lines.append("")
    else:
        lines.append("_No post-baseline decision iterations recorded._\n")

    if observations:
        lines.extend(["## 6. Key Diagnostic Hypotheses", ""])
        for o in observations:
            hyp_text = "; ".join(h.statement for h in o.hypotheses)
            lines.append(f"- **Iter {o.iteration}:** {hyp_text}")
        lines.append("")

    adapt_log = compute_adaptation_log(experiments)
    if adapt_log:
        lines.extend(
            [
                "## 7. Fine-Tuning & Post-Rejection Adaptation Log",
                "",
                "| Iter | Triggered After | Action | Model | Exact Parameter / Strategy Changes | Optuna Trials | CV Score | Delta vs Ref | Outcome |",
                "| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in adapt_log:
            changes_str = "; ".join(row["parameter_changes"]) if row["parameter_changes"] else "New model family defaults"
            opt_txt = str(row["optuna_trials"]) if row["optuna_trials"] else "-"
            lines.append(
                f"| {row['iteration']} | {row['triggered_after']} | `{row['action']}` | "
                f"`{row['model_name']}` | {changes_str} | {opt_txt} | "
                f"{row['cv_score']:.4f} | {row['delta_vs_ref']:+.4f} | **{row['status'].upper()}** |"
            )
        lines.append("")

        optuna_exps = [e for e in experiments if e.optuna_trials_summary]
        if optuna_exps:
            lines.extend(["### Optuna Hyperparameter Search Trials", ""])
            for e in optuna_exps:
                lines.append(f"**Iteration {e.iteration} — `{e.model_name}` ({len(e.optuna_trials_summary or [])} trials)**")
                lines.append("")
                lines.append("| Trial | CV Score | Hyperparameters | Selected |")
                lines.append("| :---: | :---: | :--- | :---: |")
                for t in e.optuna_trials_summary or []:
                    p_str = ", ".join(f"`{k}={v:.4g}`" if isinstance(v, float) else f"`{k}={v}`" for k, v in (t.get("params") or {}).items())
                    mark = "**BEST**" if t.get("is_best") else ""
                    lines.append(f"| {t['trial']} | {t['cv_score']:.4f} | {p_str} | {mark} |")
                lines.append("")

    return "\n".join(lines)


def _fmt_val(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def compute_adaptation_log(experiments: list[ExperimentResult]) -> list[dict[str, Any]]:
    """Compute exact before->after parameter and strategy diffs for every iteration after baseline."""
    if len(experiments) <= 1:
        return []

    ordered = sorted(experiments, key=lambda e: e.iteration)
    records: list[dict[str, Any]] = []
    last_by_model: dict[str, ExperimentResult] = {ordered[0].model_name: ordered[0]}
    incumbent_best: ExperimentResult = ordered[0]

    for idx in range(1, len(ordered)):
        prev_exp = ordered[idx - 1]
        cur = ordered[idx]
        ref_exp = last_by_model.get(cur.model_name, incumbent_best)

        changes: list[str] = []
        if cur.model_name == ref_exp.model_name:
            all_keys = sorted(set(ref_exp.hyperparameters.keys()) | set(cur.hyperparameters.keys()))
            for k in all_keys:
                old_v = ref_exp.hyperparameters.get(k)
                new_v = cur.hyperparameters.get(k)
                if old_v != new_v:
                    changes.append(f"{k}: {_fmt_val(old_v)} -> {_fmt_val(new_v)}")
            if ref_exp.preprocessing_strategy != cur.preprocessing_strategy:
                changes.append(
                    f"preprocessing: {ref_exp.preprocessing_strategy.value} -> {cur.preprocessing_strategy.value}"
                )
            if ref_exp.imbalance_strategy != cur.imbalance_strategy:
                changes.append(
                    f"imbalance: {ref_exp.imbalance_strategy.value} -> {cur.imbalance_strategy.value}"
                )
        else:
            changes.append(f"model: {ref_exp.model_name} -> {cur.model_name}")
            if cur.preprocessing_strategy != ref_exp.preprocessing_strategy:
                changes.append(
                    f"preprocessing: {ref_exp.preprocessing_strategy.value} -> {cur.preprocessing_strategy.value}"
                )
            if cur.imbalance_strategy != ref_exp.imbalance_strategy:
                changes.append(
                    f"imbalance: {ref_exp.imbalance_strategy.value} -> {cur.imbalance_strategy.value}"
                )
            if cur.hyperparameters:
                params_str = ", ".join(
                    f"{k}={_fmt_val(v)}" for k, v in sorted(cur.hyperparameters.items())
                )
                changes.append(f"params: {params_str}")

        records.append(
            {
                "iteration": cur.iteration,
                "triggered_after": f"After {prev_exp.status.value.upper()} #{prev_exp.iteration} ({prev_exp.model_name})",
                "after_rejected": prev_exp.status.value == "rejected",
                "action": cur.action.value,
                "model_name": cur.model_name,
                "compared_against": f"#{ref_exp.iteration} ({ref_exp.model_name})",
                "parameter_changes": changes,
                "optuna_trials": len(cur.optuna_trials_summary) if cur.optuna_trials_summary else 0,
                "cv_score": cur.cv_score,
                "delta_vs_ref": cur.cv_score - ref_exp.cv_score,
                "delta_vs_best": cur.cv_score - incumbent_best.cv_score,
                "decision_source": cur.decision_source.value,
                "status": cur.status.value,
            }
        )

        last_by_model[cur.model_name] = cur
        if cur.status.value == "accepted":
            incumbent_best = cur

    return records


def adaptation_log_to_dataframe(experiments: list[ExperimentResult]) -> pd.DataFrame:
    rows = []
    for r in compute_adaptation_log(experiments):
        rows.append(
            {
                "Iteration": r["iteration"],
                "Triggered After": r["triggered_after"],
                "Action": r["action"],
                "Model": r["model_name"],
                "Changes (Before -> After)": "; ".join(r["parameter_changes"]) or "-",
                "Optuna Trials": r["optuna_trials"] if r["optuna_trials"] else None,
                "CV Score": round(r["cv_score"], 4),
                "Delta vs Ref": round(r["delta_vs_ref"], 4),
                "Delta vs Best": round(r["delta_vs_best"], 4),
                "Source": r["decision_source"],
                "Outcome": r["status"].upper(),
            }
        )
    return pd.DataFrame(rows)


def generate_json_export(
    summary: SessionSummary,
    profile: DatasetProfile | None,
    experiments: list[ExperimentResult],
    decisions: list[DecisionAuditRecord],
    observations: list[ObservationReport],
) -> str:
    payload: dict[str, Any] = {
        "session_summary": summary.model_dump(),
        "dataset_profile_summary": profile.to_llm_summary() if profile else None,
        "experiments": [e.model_dump() for e in experiments],
        "decisions": [d.model_dump() for d in decisions],
        "observations": [o.model_dump() for o in observations],
        "adaptation_log": compute_adaptation_log(experiments),
    }
    return json.dumps(payload, indent=2, default=str)
