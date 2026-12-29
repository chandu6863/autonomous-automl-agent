"""Page 4: Why It Decided That — plain-English decision story timeline."""

from __future__ import annotations

import html

import streamlit as st

from app.components import (
    render_guide_box,
    render_kpi_card,
    render_page_header,
    source_badge_html,
    status_badge_html,
    validation_badge_html,
)
from app.explainer import (
    format_score,
    friendly_action,
    friendly_action_desc,
    friendly_model,
)
from app.ui_state import get_active_session_data, init_app_state

init_app_state()

render_page_header(
    "Step 3 · Why Did the Agent Make Each Decision?",
    "Every single move the agent proposed is explained below like a lab notebook: "
    "what it noticed, why it chose the move, whether our Safety Officer allowed it, and what happened afterward.",
)

summary, experiments, decisions, observations = get_active_session_data()
if summary is None:
    render_guide_box("No runs saved yet! Complete <b>Step 2: Watch Agent Live</b> first.", warning=True)
    st.stop()

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Decisions Made", str(len(decisions)), f"Run {summary.session_id}")
with k2:
    render_kpi_card("Live AI Calls", str(summary.n_llm_calls), "Real Google Gemini reasoning")
with k3:
    render_kpi_card("Backup Rule Calls", str(summary.n_fallback_calls), "Transparent deterministic fallback")
with k4:
    render_kpi_card("Blocked by Safety", str(summary.n_invalid_actions), "Unsafe or duplicate plans caught")

if not decisions:
    render_guide_box("Only the starter baseline ran in this session — no follow-up decisions were recorded.")
    st.stop()

st.write("")
filter_choice = st.radio(
    "Filter timeline:",
    options=["All Decisions", "★ Kept as Best", "Not Kept", "Blocked by Safety"],
    horizontal=True,
)

shown = 0
for d in decisions:
    out_val = d.outcome_status.value if d.outcome_status else ""
    if filter_choice == "★ Kept as Best" and out_val != "accepted":
        continue
    if filter_choice == "Not Kept" and out_val != "rejected":
        continue
    if filter_choice == "Blocked by Safety" and d.validation_approved:
        continue
    shown += 1

    card_cls = (
        "invalid" if not d.validation_approved
        else "accepted" if out_val == "accepted"
        else "rejected"
    )
    score_block = (
        f"Score: <b>{format_score(d.cv_score, summary.task_type)}</b><br>"
        f"Change vs best: <b>{(d.delta_vs_best * 100):+.2f}%</b>"
        if d.cv_score is not None and d.delta_vs_best is not None and summary.task_type.value == "classification"
        else f"Score: <b>{format_score(d.cv_score, summary.task_type)}</b><br>Change vs best: <b>{d.delta_vs_best:+.4f}</b>"
        if d.cv_score is not None and d.delta_vs_best is not None
        else "Did not run (stopped or blocked)."
    )
    ev_html = (
        f'<div class="ev-row">{"".join(f"<span class=\"pill pill-muted\">{html.escape(e)}</span>" for e in d.evidence_used)}</div>'
        if d.evidence_used
        else "<span style='color:#64748b;'>—</span>"
    )
    val_note = (
        html.escape(" ; ".join(d.validation_messages))
        if d.validation_messages
        else "All safety rules passed (allowed model, valid settings, within budget, hidden test set locked)."
    )

    st.markdown(
        f"""
        <div class="story-card {card_cls}">
          <div class="story-head">
            <div class="story-title">Decision #{d.iteration}: {html.escape(friendly_action(d.proposed_action))} → {html.escape(friendly_model(d.selected_model))}</div>
            <div>{source_badge_html(d.decision_source, d.fallback_reason)} {validation_badge_html(d.validation_approved)} {status_badge_html(d.outcome_status)}</div>
          </div>
          <div style="font-size:0.92rem;color:#334155;margin-bottom:8px;">
            <b>Plain-English Idea:</b> {html.escape(friendly_action_desc(d.proposed_action))}
          </div>
          <div class="story-grid">
            <div class="story-sub"><div class="lbl">1. What the Agent Noticed</div>{html.escape(d.analysis_summary)}</div>
            <div class="story-sub"><div class="lbl">2. Why It Picked This Move</div>{html.escape(d.reason)}<br><span style="color:#0f766e;"><b>Goal:</b> {html.escape(d.expected_benefit)}</span></div>
            <div class="story-sub"><div class="lbl">3. Safety Officer Check</div>{val_note}</div>
            <div class="story-sub"><div class="lbl">4. Actual Outcome</div>{score_block}{ev_html}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if shown == 0:
    st.info("No decisions match that filter.")
