"""Page 1: Home Dashboard."""

from __future__ import annotations

import streamlit as st

from app.components import render_source_badge
from app.ui_state import get_active_session_data, get_memory, get_provider_status_text, init_app_state

init_app_state()

st.title("LLM-Guided Autonomous AutoML Agent")
st.subheader("Evidence-Based Experiment Selection on Tabular Data")

st.markdown(
    """
This system implements a genuine closed-loop autonomous AI Agent — not a chatbot bolted onto AutoML:

**`PERCEIVE → BASELINE → REASON → PLAN → VALIDATE → ACT → OBSERVE → REMEMBER → REPEAT → FINAL TEST`**

- **Strict Test-Set Isolation:** Held-out test rows remain locked inside `TestSetVault` and are evaluated **once** after experimentation stops.
- **Deterministic Safety Gate:** A rule-based validator independently approves or rejects every proposed action.
- **Privacy Minimization:** Only aggregate statistical metadata and experiment summaries reach the LLM — never raw dataset rows.
- **Transparent Provenance:** Every decision is labeled as either **Real LLM Reasoning (Gemini)** or **Deterministic Fallback (Not LLM)**.
"""
)

st.divider()

llm_ok, provider_label = get_provider_status_text()
profile = st.session_state.get("dataset_profile")
summary, experiments, _, _ = get_active_session_data()
mem = get_memory()
all_sessions = mem.list_sessions(limit=20)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Reasoning Backend", "Gemini LLM" if llm_ok else "Fallback Mode")
    st.caption(provider_label)
with c2:
    st.metric("Loaded Dataset", profile.dataset_name if profile else "None")
    st.caption(f"{profile.n_rows} × {profile.n_cols}" if profile else "Upload on Dataset Analysis")
with c3:
    st.metric("Latest Agent Phase", summary.phase.value if summary else "IDLE")
    st.caption(f"{summary.n_experiments_run} experiments run" if summary else "Not started")
with c4:
    best_txt = f"{summary.best_cv_score:.4f}" if (summary and summary.best_cv_score is not None) else "—"
    delta_txt = f"{summary.validation_improvement:+.4f} vs baseline" if summary else None
    st.metric("Best CV Score", best_txt, delta=delta_txt)

if summary is not None:
    st.divider()
    st.markdown("### Active Session Snapshot")
    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.write(f"**Session ID:** `{summary.session_id}` | **Target:** `{summary.target_column}` | **Task:** `{summary.task_type.value}`")
        st.write(f"**Stop Reason:** {summary.stop_reason or 'In progress'}")
        st.write(
            f"**Real LLM Calls:** `{summary.n_llm_calls}` | **Fallback Calls:** `{summary.n_fallback_calls}` | "
            f"**Invalid/Rejected Plans:** `{summary.n_invalid_actions}` | **Model Fits:** `{summary.n_model_fits_used}`"
        )
    with col_b:
        if summary.n_llm_calls > 0:
            render_source_badge("llm_gemini")
        elif summary.n_fallback_calls > 0:
            render_source_badge("deterministic_fallback", "no LLM calls executed")
        else:
            render_source_badge("system_baseline")

if all_sessions:
    st.divider()
    st.markdown("### Recent Persisted Sessions (SQLite Experiment Memory)")
    rows = [
        {
            "Session ID": s.session_id,
            "Dataset": s.dataset_name,
            "Task": s.task_type.value,
            "Best Model": s.best_model_name or "-",
            "Best CV": round(s.best_cv_score, 4) if s.best_cv_score is not None else None,
            "Fits": s.n_model_fits_used,
            "LLM Calls": s.n_llm_calls,
            "Fallback Calls": s.n_fallback_calls,
            "Phase": s.phase.value,
        }
        for s in all_sessions[:10]
    ]
    st.dataframe(rows, width="stretch")
    pick = st.selectbox(
        "Switch active session view",
        options=[s.session_id for s in all_sessions],
        index=0,
    )
    if st.button("Load Selected Session"):
        chosen = next(s for s in all_sessions if s.session_id == pick)
        st.session_state["active_session_id"] = chosen.session_id
        st.session_state["last_summary"] = chosen
        st.success(f"Loaded session `{chosen.session_id}`.")
        st.rerun()
