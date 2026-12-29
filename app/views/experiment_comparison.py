"""Page 5: Compare All Tries — visual leaderboard and overfitting guide."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import (
    build_cv_progression_chart,
    render_guide_box,
    render_kpi_card,
    render_page_header,
)
from app.explainer import format_score, friendly_action, friendly_model
from app.ui_state import get_active_session_data, init_app_state

init_app_state()

render_page_header(
    "Step 4 · Compare Every Model the Agent Tried",
    "See side-by-side which algorithms performed best, whether any model memorized too much (overfitting), "
    "and how much compute time each attempt used.",
)

summary, experiments, _, observations = get_active_session_data()
if summary is None or not experiments:
    render_guide_box("No experiments to compare yet. Complete <b>Step 2: Watch Agent Live</b> first.", warning=True)
    st.stop()

is_cls = summary.task_type.value == "classification"
scale = 100.0 if is_cls else 1.0
unit = "%" if is_cls else ""

best = max(experiments, key=lambda e: e.cv_score)
fastest = min(experiments, key=lambda e: e.execution_time_seconds)
base = experiments[0]
gain = best.cv_score - base.cv_score

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Top Algorithm", friendly_model(best.model_name), f"Found on Try #{best.iteration}")
with k2:
    render_kpi_card(
        "Top Practice Score",
        format_score(best.cv_score, summary.task_type),
        f"Starter was {format_score(base.cv_score, summary.task_type)}",
        delta_text=f"{gain * scale:+.2f}{unit} gain",
        delta_positive=gain >= 0,
    )
with k3:
    render_kpi_card("Fastest Model", friendly_model(fastest.model_name), f"{fastest.execution_time_seconds:.2f}s runtime")
with k4:
    render_kpi_card("Total Trainings", str(sum(e.n_model_fits for e in experiments)), f"Across {len(experiments)} experiments")

st.write("")
render_guide_box(
    "<b>How to read the chart below:</b> The <b>solid green/gray line</b> is the honest <b>Practice Test (CV) score</b>. "
    "The <b>dashed line</b> is the <b>Study (Train) score</b>. If the dashed line sits WAY above the solid line, "
    "the model is <b>memorizing instead of learning (overfitting)</b> — green dots mark attempts that became the new best!"
)
st.plotly_chart(build_cv_progression_chart(experiments), width="stretch")

rows = []
for e in sorted(experiments, key=lambda x: x.cv_score, reverse=True):
    rows.append(
        {
            "Rank": 0,
            "Try #": e.iteration,
            "Model": friendly_model(e.model_name),
            "Move Taken": "Starter Baseline" if e.iteration == 0 else friendly_action(e.action),
            "Practice Score (CV)": format_score(e.cv_score, summary.task_type),
            "Study Score (Train)": format_score(e.train_score, summary.task_type),
            "Memorization Gap": f"{(e.train_score - e.cv_score) * scale:.2f}{unit}",
            "Trainings": e.n_model_fits,
            "Time (s)": round(e.execution_time_seconds, 2),
            "Decision": "★ Kept as Best" if e.status.value == "accepted" else "Not Kept",
            "_cv_num": round(e.cv_score * scale, 2),
            "_gap_num": round((e.train_score - e.cv_score) * scale, 2),
        }
    )
for i, r in enumerate(rows, start=1):
    r["Rank"] = f"#{i}"
df_display = pd.DataFrame(rows)

c1, c2 = st.columns(2)
with c1:
    fig_bar = px.bar(
        df_display.sort_values("Try #"),
        x="Try #",
        y="_cv_num",
        color="Model",
        text="_cv_num",
        hover_data=["Move Taken", "Decision", "Time (s)"],
        labels={"_cv_num": f"Practice Score ({unit or 'score'})"},
        title="Practice Score by Attempt & Algorithm",
        color_discrete_sequence=["#0d9488", "#2563eb", "#f59e0b", "#7c3aed", "#059669"],
    )
    fig_bar.update_layout(template="plotly_white", height=350, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_bar, width="stretch")

with c2:
    fig_rt = px.scatter(
        df_display,
        x="Time (s)",
        y="_cv_num",
        size="Trainings",
        color="Decision",
        hover_data=["Try #", "Model", "Move Taken"],
        labels={"_cv_num": f"Practice Score ({unit or 'score'})"},
        title="Speed vs. Score (Top-Left = Fast & Accurate!)",
        color_discrete_map={"★ Kept as Best": "#16a34a", "Not Kept": "#94a3b8"},
    )
    fig_rt.update_layout(template="plotly_white", height=350, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_rt, width="stretch")

st.markdown("### Leaderboard (Best to Worst)")
show_cols = [c for c in df_display.columns if not c.startswith("_")]
st.dataframe(df_display[show_cols], width="stretch", hide_index=True)

if observations:
    with st.expander("📝 Plain-English Notes Written by the Observation Engine"):
        for o in observations:
            st.markdown(f"**Try #{o.iteration}** — {'★ Kept' if o.accepted else 'Not Kept'}: {o.acceptance_reason}")
            for h in o.hypotheses:
                st.caption(f"• {h.statement}")
