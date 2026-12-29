"""Page 1: Home Dashboard — clear, welcoming overview for every team member and reviewer."""

from __future__ import annotations

import streamlit as st

from app.components import (
    render_hero,
    render_kpi_card,
    render_pipeline_stepper,
    source_badge_html,
)
from app.explainer import GLOSSARY_ITEMS, format_score, friendly_model, friendly_phase
from app.ui_state import (
    get_active_session_data,
    get_memory,
    get_provider_status_text,
    init_app_state,
)

init_app_state()

render_hero(
    eyebrow="Final-Year B.Tech CSE Research Project",
    title="Your Autonomous Machine Learning Agent",
    subtitle=(
        "Instead of manually guessing which ML model to try next, this AI Agent inspects your CSV table, "
        "runs experiments automatically, checks every move through a safety rulebook, learns from the scores, "
        "and explains every decision in plain English."
    ),
)

llm_ok, provider_label = get_provider_status_text()
profile = st.session_state.get("dataset_profile")
summary, experiments, _, _ = get_active_session_data()
mem = get_memory()
all_sessions = mem.list_sessions(limit=20)

# Live KPI Strip
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card(
        "AI Brain Mode",
        "Gemini Live" if llm_ok else "Backup Rules",
        "Live Google Gemini API" if llm_ok else "Transparent fallback (no API key yet)",
    )
with c2:
    render_kpi_card(
        "Loaded Dataset",
        profile.dataset_name[:18] if profile else "None yet",
        f"{profile.n_rows:,} rows · {profile.n_features} features" if profile else "Start at Step 1 in sidebar",
    )
with c3:
    phase_title, _ = friendly_phase(summary.phase.value if summary else "IDLE")
    render_kpi_card(
        "Agent Status",
        phase_title.split(".")[0] if summary and "." in phase_title else (phase_title if summary else "Ready"),
        f"{summary.n_experiments_run} models tested" if summary else "Waiting for first run",
    )
with c4:
    if summary and summary.best_cv_score is not None:
        val_txt = format_score(summary.best_cv_score, summary.task_type)
        d_val = summary.validation_improvement
        d_txt = (
            f"{d_val * 100:+.2f}% vs starter"
            if summary.task_type.value == "classification"
            else f"{d_val:+.4f} vs starter"
        )
        render_kpi_card(
            "Best Practice Score",
            val_txt,
            f"Winner: {friendly_model(summary.best_model_name)}",
            delta_text=d_txt,
            delta_positive=d_val >= 0,
        )
    else:
        render_kpi_card("Best Practice Score", "—", "Run Step 2 to see score climb")

# Visual pipeline status
render_pipeline_stepper(summary.phase.value if summary else "IDLE")

# 4-Step Quick Start for team members
st.markdown("### How to Use This Website in 4 Simple Steps")
s1, s2, s3, s4 = st.columns(4)
steps = [
    (s1, "1", "Upload & Scan Data", "Go to <b>1. Upload & Scan Data</b> in the left menu. Upload a CSV or click a built-in sample (like Breast Cancer). We check its health instantly."),
    (s2, "2", "Watch Agent Live", "Open <b>2. Watch Agent Live</b> and press <b>Start</b>. Watch the pipeline light up in real time as the agent thinks, checks safety rules, and trains models."),
    (s3, "3", "Read Why It Decided", "Open <b>3. Why It Decided That</b> and <b>4. Compare All Tries</b> to see plain-English reasons for every kept or rejected model."),
    (s4, "4", "See Winning Model", "Check <b>5. Winning Model</b> for the sealed Final Exam score on unseen data, plus downloadable reports and the trained model file."),
]
for col, num, title, desc in steps:
    with col:
        st.markdown(
            f"""
            <div class="step-card">
              <div class="step-num">{num}</div>
              <div class="step-title">{title}</div>
              <div class="step-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")
q1, q2, q3 = st.columns(3)
with q1:
    if st.button("📊  Go to Step 1: Upload & Scan Data", type="primary", width="stretch"):
        st.switch_page("views/dataset_analysis.py")
with q2:
    if st.button("🤖  Go to Step 2: Watch Agent Live", width="stretch"):
        st.switch_page("views/autonomous_agent.py")
with q3:
    if st.button("🔬  View Research Benchmarks", width="stretch"):
        st.switch_page("views/research_evaluation.py")

if summary is not None:
    st.write("")
    st.markdown("### Latest Run Snapshot")
    src_html = (
        source_badge_html("llm_gemini")
        if summary.n_llm_calls > 0
        else source_badge_html("deterministic_fallback", "no Gemini key used")
        if summary.n_fallback_calls > 0
        else source_badge_html("system_baseline")
    )
    st.markdown(
        f"""
        <div class="story-card accepted">
          <div class="story-head">
            <div class="story-title">Session <code>{summary.session_id}</code> · {summary.dataset_name}</div>
            {src_html}
          </div>
          <div class="story-grid">
            <div class="story-sub"><div class="lbl">Winner So Far</div><b>{friendly_model(summary.best_model_name)}</b><br>Target column: <code>{summary.target_column}</code></div>
            <div class="story-sub"><div class="lbl">Experiments & Fits</div><b>{summary.n_experiments_run}</b> experiments run<br><b>{summary.n_model_fits_used}</b> total model trainings</div>
            <div class="story-sub"><div class="lbl">AI vs Backup Calls</div><b>{summary.n_llm_calls}</b> real Gemini calls<br><b>{summary.n_fallback_calls}</b> backup-rule calls</div>
            <div class="story-sub"><div class="lbl">Why It Stopped</div>{summary.stop_reason or 'Still running'}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if all_sessions:
    with st.expander(f"Switch Between Saved Runs ({len(all_sessions)} stored in local notebook)"):
        rows = [
            {
                "Session": s.session_id,
                "Dataset": s.dataset_name,
                "Winner": friendly_model(s.best_model_name),
                "Best CV": format_score(s.best_cv_score, s.task_type),
                "Trainings": s.n_model_fits_used,
                "Gemini Calls": s.n_llm_calls,
                "Backup Calls": s.n_fallback_calls,
                "Status": s.phase.value,
            }
            for s in all_sessions[:12]
        ]
        st.dataframe(rows, width="stretch", hide_index=True)
        pick = st.selectbox("Select a run to load", options=[s.session_id for s in all_sessions])
        if st.button("Load Selected Run"):
            chosen = next(s for s in all_sessions if s.session_id == pick)
            st.session_state["active_session_id"] = chosen.session_id
            st.session_state["last_summary"] = chosen
            st.success(f"Loaded run `{chosen.session_id}`.")
            st.rerun()

st.write("")
with st.expander("📖 Plain-English Glossary (Confused by any ML term? Click here!)", expanded=False):
    g_cols = st.columns(2)
    for i, (term, definition) in enumerate(GLOSSARY_ITEMS):
        with g_cols[i % 2]:
            st.markdown(
                f"""
                <div class="glossary-item" style="margin-bottom:10px;">
                  <div class="glossary-term">{term}</div>
                  <div class="glossary-def">{definition}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
