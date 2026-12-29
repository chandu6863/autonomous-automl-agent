"""Page 4: Agent Decisions & Validation Audit Log."""

from __future__ import annotations

import streamlit as st

from app.components import (
    render_source_badge,
    render_status_badge,
    render_validation_badge,
)
from app.ui_state import get_active_session_data, init_app_state
from automl_agent.reporting import decisions_to_dataframe

init_app_state()

st.title("Agent Decisions & Audit Trail")
st.caption(
    "Complete record of every reasoning proposal, provenance tag (LLM vs fallback), "
    "rule-based validation verdict, evidence used, and execution outcome."
)

summary, experiments, decisions, observations = get_active_session_data()
if summary is None:
    st.info("No agent session available yet. Run the agent on the **Autonomous Agent** page.")
    st.stop()

st.write(f"**Session:** `{summary.session_id}` | **Dataset:** `{summary.dataset_name}`")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Decisions", len(decisions))
c2.metric("Real LLM Decisions", summary.n_llm_calls)
c3.metric("Fallback Decisions", summary.n_fallback_calls)
c4.metric("Rejected by Validator", summary.n_invalid_actions)

if not decisions:
    st.info("Only the baseline experiment ran in this session; no post-baseline decisions were logged.")
    st.stop()

st.dataframe(decisions_to_dataframe(decisions), width="stretch")

st.divider()
st.markdown("### Detailed Decision Cards")
for d in decisions:
    title = f"Iteration {d.iteration}: {d.proposed_action.value} → {d.selected_model or 'STOP'}"
    with st.expander(title, expanded=True):
        b1, b2, b3 = st.columns(3)
        with b1:
            render_source_badge(d.decision_source, d.fallback_reason)
        with b2:
            render_validation_badge(d.validation_approved)
        with b3:
            render_status_badge(d.outcome_status)

        st.markdown(f"**Analysis Summary:** {d.analysis_summary}")
        st.markdown(f"**Objective:** {d.objective}")
        st.markdown(f"**Reason:** {d.reason}")
        st.markdown(f"**Expected Benefit:** {d.expected_benefit}")
        if d.evidence_used:
            st.markdown("**Evidence Cited:** " + ", ".join(f"`{ev}`" for ev in d.evidence_used))
        if d.cv_score is not None:
            st.write(
                f"**Observed CV Score:** `{d.cv_score:.4f}` | **Δ vs Best:** `{d.delta_vs_best:+.4f}` | "
                f"**LLM Latency:** `{d.llm_latency_seconds:.3f}s`"
            )
        if d.validation_messages:
            st.warning("Validator notes: " + " ; ".join(d.validation_messages))
