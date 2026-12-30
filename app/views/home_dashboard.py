"""Overview dashboard — concise status, active dataset, and recent sessions."""

from __future__ import annotations

import streamlit as st

from app.components import (
    get_gemini_logo_data_uri,
    render_metric_card,
    render_page_header,
    render_pipeline_bar,
)
from app.explainer import format_score, friendly_model
from app.ui_state import (
    get_active_session_data,
    get_memory,
    get_provider_status_text,
    init_app_state,
)

init_app_state()

render_page_header(
    "Overview",
    "Autonomous tabular ML experimentation with deterministic safety validation and held-out test isolation.",
)

llm_ok, provider_label = get_provider_status_text()
profile = st.session_state.get("dataset_profile")
summary, _, _, _ = get_active_session_data()
mem = get_memory()
all_sessions = mem.list_sessions(limit=25)

c1, c2, c3, c4 = st.columns(4)
with c1:
    if llm_ok:
        g_uri = get_gemini_logo_data_uri()
        icon_html = (
            f'<img src="{g_uri}" alt="Gemini" title="{provider_label}" style="width:28px;height:28px;display:block;margin-top:2px;" />'
            if g_uri
            else "✦"
        )
        st.markdown(
            f'<div class="metric-card" title="{provider_label}">'
            f'<div class="metric-lbl">Reasoning Engine</div>'
            f'<div class="metric-val" style="display:flex;align-items:center;gap:8px;">{icon_html}</div>'
            f'<div class="metric-sub">Live API</div></div>',
            unsafe_allow_html=True,
        )
    else:
        render_metric_card(
            "Reasoning Engine",
            "Fallback",
            "Deterministic rule policy",
        )
with c2:
    render_metric_card(
        "Dataset",
        profile.dataset_name[:20] if profile else "None",
        f"{profile.n_rows:,} × {profile.n_cols}" if profile else "Upload or load sample in Datasets",
    )
with c3:
    render_metric_card(
        "Last Run",
        summary.phase.value.title() if summary else "Idle",
        f"{summary.n_experiments_run} experiments · {summary.n_model_fits_used} fits" if summary else "No runs yet",
    )
with c4:
    if summary and summary.best_cv_score is not None:
        d = summary.validation_improvement
        d_txt = f"{d * 100:+.2f}% vs baseline" if summary.task_type.value == "classification" else f"{d:+.4f} vs baseline"
        render_metric_card(
            "Best CV Score",
            format_score(summary.best_cv_score, summary.task_type),
            friendly_model(summary.best_model_name),
            delta_text=d_txt,
            delta_positive=d >= 0,
        )
    else:
        render_metric_card("Best CV Score", "—", "Start an experiment in Agent Run")

render_pipeline_bar(summary.phase.value if summary else "IDLE")

b1, b2, b3 = st.columns(3)
with b1:
    if st.button("Open Datasets", type="primary", use_container_width=True):
        st.switch_page("views/dataset_analysis.py")
with b2:
    if st.button("New Agent Run", use_container_width=True):
        st.switch_page("views/autonomous_agent.py")
with b3:
    if st.button("View Benchmarks", use_container_width=True):
        st.switch_page("views/research_evaluation.py")

st.write("")
st.markdown("#### Saved Sessions")
if all_sessions:
    rows = [
        {
            "Session ID": s.session_id,
            "Dataset": s.dataset_name,
            "Task": s.task_type.value,
            "Best Model": friendly_model(s.best_model_name),
            "Best CV": format_score(s.best_cv_score, s.task_type),
            "Fits": s.n_model_fits_used,
            "LLM": s.n_llm_calls,
            "Fallback": s.n_fallback_calls,
            "Status": s.phase.value.title(),
        }
        for s in all_sessions
    ]
    st.dataframe(rows, width="stretch", hide_index=True)

    sel_col, btn_col = st.columns([3, 1])
    with sel_col:
        pick = st.selectbox("Active session", options=[s.session_id for s in all_sessions], label_visibility="collapsed")
    with btn_col:
        if st.button("Load session", use_container_width=True):
            chosen = next(s for s in all_sessions if s.session_id == pick)
            st.session_state["active_session_id"] = chosen.session_id
            st.session_state["last_summary"] = chosen
            st.rerun()
else:
    st.caption("No sessions recorded yet. Load a dataset and run the agent to populate history.")
