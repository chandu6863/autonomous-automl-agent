"""Experiments — rich visual analytics for CV trajectory, stability, overfitting, and compute efficiency."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import (
    build_budget_curve_chart,
    build_cv_progression_chart,
    build_fold_boxplot_chart,
    build_model_family_chart,
    build_overfit_gap_chart,
    render_metric_card,
    render_page_header,
)
from app.explainer import format_score, friendly_action, friendly_model
from app.ui_state import get_active_session_data, init_app_state

init_app_state()

render_page_header(
    "Experiments",
    "Interactive visual analysis of CV score progression, fold stability, overfitting gap, and compute efficiency.",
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
mean_gap = sum((e.train_score - e.cv_score) * scale for e in experiments) / len(experiments)

k1, k2, k3, k4, k5 = st.columns(5)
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
    render_metric_card("Avg Gap", f"{mean_gap:+.2f}{unit}", "Train − CV mean")
with k4:
    render_metric_card("Fastest Run", friendly_model(fastest.model_name), f"{fastest.execution_time_seconds:.2f}s")
with k5:
    render_metric_card("Total Fits", str(sum(e.n_model_fits for e in experiments)), f"{len(experiments)} experiments")

rows = []
for rank, e in enumerate(sorted(experiments, key=lambda x: x.cv_score, reverse=True), start=1):
    rows.append(
        {
            "Rank": rank,
            "Iter": e.iteration,
            "Model": friendly_model(e.model_name),
            "Action": "Baseline" if e.iteration == 0 else friendly_action(e.action),
            "CV": round(e.cv_score * scale, 2) if is_cls else round(e.cv_score, 4),
            "Train": round(e.train_score * scale, 2) if is_cls else round(e.train_score, 4),
            "Std": round(e.cv_std * scale, 2) if is_cls else round(e.cv_std, 4),
            "Gap": round((e.train_score - e.cv_score) * scale, 2) if is_cls else round(e.train_score - e.cv_score, 4),
            "Fits": e.n_model_fits,
            "Time (s)": round(e.execution_time_seconds, 2),
            "Source": e.decision_source.value,
            "Status": e.status.value.title(),
        }
    )
df_exp = pd.DataFrame(rows)

st.write("")
tab_traj, tab_stab, tab_eff = st.tabs(
    ["Trajectory & Models", "Stability & Overfitting", "Runtime & Leaderboard"]
)

with tab_traj:
    st.plotly_chart(build_cv_progression_chart(experiments), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_budget_curve_chart(experiments), width="stretch")
    with c2:
        st.plotly_chart(build_model_family_chart(experiments), width="stretch")

with tab_stab:
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_overfit_gap_chart(experiments), width="stretch")
    with c2:
        st.plotly_chart(build_fold_boxplot_chart(experiments), width="stretch")

    fig_scatter_tr = px.scatter(
        df_exp,
        x="Train",
        y="CV",
        size="Fits",
        color="Status",
        text="Iter",
        hover_data=["Model", "Action", "Gap", "Time (s)"],
        labels={"Train": f"Training Score ({unit or 'score'})", "CV": f"CV Score ({unit or 'score'})"},
        title="Train vs. CV Parity (Closer to Diagonal = Better Generalization)",
        color_discrete_map={"Accepted": "#15803d", "Rejected": "#64748b"},
    )
    low_v = float(min(df_exp["Train"].min(), df_exp["CV"].min())) - (2.0 if is_cls else 0.05)
    high_v = float(max(df_exp["Train"].max(), df_exp["CV"].max())) + (2.0 if is_cls else 0.05)
    fig_scatter_tr.add_shape(type="line", x0=low_v, y0=low_v, x1=high_v, y1=high_v, line=dict(dash="dash", color="#94a3b8", width=1.4))
    fig_scatter_tr.update_traces(textposition="top center")
    fig_scatter_tr.update_layout(template="plotly_white", height=340, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=40, r=20, t=54, b=36))
    st.plotly_chart(fig_scatter_tr, width="stretch")

with tab_eff:
    c1, c2 = st.columns(2)
    with c1:
        fig_bar = px.bar(
            df_exp.sort_values("Iter"),
            x="Iter",
            y="CV",
            color="Model",
            text="CV",
            hover_data=["Action", "Status", "Time (s)", "Fits"],
            labels={"CV": f"CV Score ({unit or 'score'})"},
            title="CV Score by Iteration",
            color_discrete_sequence=["#0f766e", "#334155", "#0284c7", "#b45309", "#15803d"],
        )
        fig_bar.update_layout(template="plotly_white", height=330, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=30, r=16, t=48, b=28))
        st.plotly_chart(fig_bar, width="stretch")

    with c2:
        fig_rt = px.scatter(
            df_exp,
            x="Time (s)",
            y="CV",
            size="Fits",
            color="Status",
            hover_data=["Iter", "Model", "Action"],
            labels={"CV": f"CV Score ({unit or 'score'})"},
            title="Runtime vs. CV Score (Bubble = Model Fits)",
            color_discrete_map={"Accepted": "#15803d", "Rejected": "#94a3b8"},
        )
        fig_rt.update_layout(template="plotly_white", height=330, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=30, r=16, t=48, b=28))
        st.plotly_chart(fig_rt, width="stretch")

    st.markdown("#### Leaderboard")
    col_cfg = (
        {
            "CV": st.column_config.ProgressColumn("CV (%)", format="%.2f%%", min_value=0.0, max_value=100.0),
            "Train": st.column_config.ProgressColumn("Train (%)", format="%.2f%%", min_value=0.0, max_value=100.0),
        }
        if is_cls
        else {}
    )
    st.dataframe(df_exp, width="stretch", hide_index=True, column_config=col_cfg)
