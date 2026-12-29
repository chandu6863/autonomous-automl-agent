"""Decisions audit trail — structured log of proposals, safety checks, and outcomes."""

from __future__ import annotations

import html

import streamlit as st

from app.components import (
    render_metric_card,
    render_page_header,
    source_tag_html,
    status_tag_html,
    validation_tag_html,
)
from app.explainer import format_score, friendly_action, friendly_model
from app.ui_state import get_active_session_data, init_app_state

init_app_state()

render_page_header(
    "Decisions",
    "Audit log of reasoning outputs, deterministic safety checks, and validation outcomes.",
)

summary, _, decisions, _ = get_active_session_data()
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
        </div>
        """,
        unsafe_allow_html=True,
    )
