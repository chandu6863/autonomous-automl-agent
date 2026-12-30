"""Decisions audit trail — structured log of proposals, safety checks, and outcomes."""

from __future__ import annotations

import html

import streamlit as st

from app.components import (
    optuna_trials_to_dataframe,
    param_changes_html,
    render_metric_card,
    render_page_header,
    source_tag_html,
    status_tag_html,
    validation_tag_html,
)
from app.explainer import (
    format_score,
    friendly_action,
    friendly_fallback_reason,
    friendly_model,
    is_error_fallback,
)
from app.ui_state import get_active_session_data, init_app_state
from automl_agent.reporting import adaptation_log_to_dataframe, compute_adaptation_log

init_app_state()

render_page_header(
    "Decisions",
    "Audit log of reasoning outputs, deterministic safety checks, post-rejection adaptations, and outcomes.",
)

summary, experiments, decisions, _ = get_active_session_data()
if summary is None:
    st.info("No session available. Start a run in Agent Run.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_metric_card("Total Decisions", str(len(decisions)))
with k2:
    render_metric_card("Gemini Calls", str(summary.n_llm_calls))
with k3:
    render_metric_card("Fallback Calls", str(summary.n_fallback_calls))
with k4:
    render_metric_card("Blocked Plans", str(summary.n_invalid_actions))

adapt_log = compute_adaptation_log(experiments)
adapt_by_iter = {r["iteration"]: r for r in adapt_log}
exp_by_iter = {e.iteration: e for e in experiments}

if adapt_log:
    st.write("")
    h_left, h_right = st.columns([3.2, 1.0])
    with h_left:
        st.markdown("#### Post-Rejection & Fine-Tuning Log")
        st.caption("Exact before → after hyperparameter, preprocessing, and imbalance changes recorded for each iteration.")
    with h_right:
        adapt_df = adaptation_log_to_dataframe(experiments)
        st.download_button(
            "Download CSV",
            data=adapt_df.to_csv(index=False),
            file_name=f"{summary.session_id}_adaptation_log.csv",
            mime="text/csv",
            width="stretch",
        )
    st.dataframe(adapt_df, hide_index=True, width="stretch")

if not decisions:
    st.caption("Only the starter baseline executed in this session.")
    st.stop()

st.write("")
flt = st.radio("Filter", ["All", "Accepted", "Rejected", "Blocked"], horizontal=True, label_visibility="collapsed")

for d in decisions:
    out_val = d.outcome_status.value if d.outcome_status else ""
    if flt == "Accepted" and out_val != "accepted":
        continue
    if flt == "Rejected" and out_val != "rejected":
        continue
    if flt == "Blocked" and d.validation_approved:
        continue

    adapt = adapt_by_iter.get(d.iteration)
    exp = exp_by_iter.get(d.iteration)

    card_cls = "invalid" if not d.validation_approved else "accepted" if out_val == "accepted" else "rejected"
    score_txt = (
        f"CV: <b>{format_score(d.cv_score, summary.task_type)}</b> · Δ <b>{(d.delta_vs_best * 100):+.2f}%</b>"
        if d.cv_score is not None and d.delta_vs_best is not None and summary.task_type.value == "classification"
        else f"CV: <b>{format_score(d.cv_score, summary.task_type)}</b> · Δ <b>{d.delta_vs_best:+.4f}</b>"
        if d.cv_score is not None and d.delta_vs_best is not None
        else "Not executed"
    )
    val_txt = html.escape(" ; ".join(d.validation_messages)) if d.validation_messages else "All safety checks passed."
    ev_html = (
        f'<div class="ev-row">{"".join(f"<span class=\"tag tag-muted\">{html.escape(e)}</span>" for e in d.evidence_used)}</div>'
        if d.evidence_used else ""
    )
    diff_html = ""
    if adapt:
        pills = param_changes_html(
            adapt.get("parameter_changes") or [],
            after_rejected=bool(adapt.get("after_rejected")),
            triggered_after=adapt.get("triggered_after"),
        )
        if pills:
            diff_html = f'<div style="margin-top:8px;padding-top:8px;border-top:1px solid #f1f5f9;"><div class="log-k">Changes Applied</div>{pills}</div>'

    st.markdown(
        f"""
        <div class="log-card {card_cls}">
          <div class="log-head">
            <div class="log-title">#{d.iteration} · {html.escape(friendly_action(d.proposed_action))} · {html.escape(friendly_model(d.selected_model))}</div>
            <div>{source_tag_html(d.decision_source, d.fallback_reason)}{validation_tag_html(d.validation_approved)}{status_tag_html(d.outcome_status)}</div>
          </div>
          <div class="log-grid">
            <div><div class="log-k">Observation</div>{html.escape(d.analysis_summary)}</div>
            <div><div class="log-k">Rationale</div>{html.escape(d.reason)}</div>
            <div><div class="log-k">Validation</div>{val_txt}</div>
            <div><div class="log-k">Outcome</div>{score_txt}{ev_html}</div>
          </div>
          {diff_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if exp is not None and exp.optuna_trials_summary:
        with st.expander(f"#{d.iteration} Optuna trials ({len(exp.optuna_trials_summary)})"):
            st.dataframe(optuna_trials_to_dataframe(exp.optuna_trials_summary), hide_index=True, width="stretch")

    if d.decision_source.value == "deterministic_fallback" and is_error_fallback(d.fallback_reason):
        label = friendly_fallback_reason(d.fallback_reason)
        with st.expander(f"#{d.iteration} Fallback diagnostic: {label}"):
            st.code(d.fallback_reason or "", language=None)
