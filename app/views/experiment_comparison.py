"""Experiments — leaderboard, CV trajectory, and runtime efficiency."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import (
    build_cv_progression_chart,
    render_metric_card,
    render_page_header,
)
from app.explainer import format_score, friendly_action, friendly_model
from app.ui_state import get_active_session_data, init_app_state

init_app_state()

render_page_header(
    "Experiments",
    "Comparison of cross-validation score, train-validation gap, model fits, and runtime.",
)

summary, experiments, _, _ = get_active_session_data()
if summary is None or not experiments:
    st.info("No completed experiments. Start a run in Agent Run.")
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
    render_metric_card("Best Model", friendly_model(best.model_name), f"Iteration #{best.iteration}")
with k2:
    render_metric_card(
        "Best CV",
        format_score(best.cv_score, summary.task_type),
        delta_text=f"{gain * scale:+.2f}{unit} vs baseline",
        delta_positive=gain >= 0,
    )
with k3:
    render_metric_card("Fastest Run", friendly_model(fastest.model_name), f"{fastest.execution_time_seconds:.2f}s")
with k4:
    render_metric_card("Total Fits", str(sum(e.n_model_fits for e in experiments)), f"{len(experiments)} experiments")

st.write("")
st.plotly_chart(build_cv_progression_chart(experiments), width="stretch")

rows = []
for rank, e in enumerate(sorted(experiments, key=lambda x: x.cv_score, reverse=True), start=1):
    rows.append(
        {
            "Rank": rank,
            "Iter": e.iteration,
            "Model": friendly_model(e.model_name),
            "Action": "Baseline" if e.iteration == 0 else friendly_action(e.action),
            "CV Score": format_score(e.cv_score, summary.task_type),
            "Train Score": format_score(e.train_score, summary.task_type),
            "Gap": f"{(e.train_score - e.cv_score) * scale:.2f}{unit}",
            "Fits": e.n_model_fits,
            "Time (s)": round(e.execution_time_seconds, 2),
            "Source": e.decision_source.value,
            "Status": e.status.value.title(),
            "_cv": round(e.cv_score * scale, 2),
        }
    )
df_exp = pd.DataFrame(rows)

c1, c2 = st.columns(2)
with c1:
    fig_bar = px.bar(
        df_exp.sort_values("Iter"),
        x="Iter",
        y="_cv",
        color="Model",
        hover_data=["Action", "Status", "Time (s)"],
        labels={"_cv": f"CV ({unit or 'score'})"},
        title="CV Score by Iteration",
        color_discrete_sequence=["#0f766e", "#334155", "#0284c7", "#b45309", "#15803d"],
    )
    fig_bar.update_layout(template="plotly_white", height=320, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=30, r=16, t=46, b=28))
    st.plotly_chart(fig_bar, width="stretch")

with c2:
    fig_rt = px.scatter(
        df_exp,
        x="Time (s)",
        y="_cv",
        size="Fits",
        color="Status",
        hover_data=["Iter", "Model", "Action"],
        labels={"_cv": f"CV ({unit or 'score'})"},
        title="Runtime vs. CV Score",
        color_discrete_map={"Accepted": "#15803d", "Rejected": "#94a3b8"},
    )
    fig_rt.update_layout(template="plotly_white", height=320, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=30, r=16, t=46, b=28))
    st.plotly_chart(fig_rt, width="stretch")

st.markdown("#### Leaderboard")
st.dataframe(df_exp.drop(columns=["_cv"]), width="stretch", hide_index=True)
