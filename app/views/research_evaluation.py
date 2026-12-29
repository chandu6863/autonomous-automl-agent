"""Benchmarks — publication-grade visual comparison of Baseline ML, Optuna-Only, and Proposed Agent."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components import (
    build_benchmark_delta_chart,
    build_benchmark_efficiency_chart,
    render_metric_card,
    render_note,
    render_page_header,
)
from app.ui_state import get_settings, init_app_state

init_app_state()
settings = get_settings()

render_page_header(
    "Benchmarks",
    "Controlled evaluation on matched train/test splits, 5-fold CV, fit budgets, and wall-clock limits.",
)

bench_dir = settings.data_dir / "benchmarks"
result_files = sorted(bench_dir.glob("*.json"), reverse=True) if bench_dir.exists() else []
repo_result = Path(__file__).resolve().parent.parent.parent / "docs" / "benchmark_results.json"
available_files = ([repo_result] if repo_result.exists() else []) + [f for f in result_files if f != repo_result]

if not available_files:
    st.info("No benchmark results found. Run `python scripts/run_benchmarks.py` to generate.")
    st.stop()

chosen_file = st.selectbox("Artifact", options=available_files, format_func=lambda p: p.name)
payload = json.loads(chosen_file.read_text(encoding="utf-8"))
runs = payload.get("runs", [])
summary_rows = payload.get("aggregated_summary", [])

if payload.get("notes"):
    render_note(payload["notes"], warning=("IMPORTANT:" in payload["notes"]))

if summary_rows:
    df_sum = pd.DataFrame(summary_rows)
    df_sum["CV (%)"] = (df_sum["best_cv_f1_mean"] * 100).round(2)
    df_sum["CV Std (%)"] = (df_sum["best_cv_f1_std"] * 100).round(2)
    df_sum["Test (%)"] = (df_sum["test_f1_mean"] * 100).round(2)
    df_sum["Test Std (%)"] = (df_sum["test_f1_std"] * 100).round(2)

    # Top KPI strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card("Datasets", str(df_sum["dataset"].nunique()), f"{payload.get('cv_folds', 5)}-fold stratified CV")
    with k2:
        render_metric_card("Seeds / Method", str(len(payload.get("seeds", []))), f"Fit budget: {payload.get('fit_budget', '-')}")
    with k3:
        best_cv_row = df_sum.sort_values("best_cv_f1_mean", ascending=False).iloc[0]
        render_metric_card("Peak Mean CV", f"{best_cv_row['CV (%)']:.2f}%", f"{best_cv_row['dataset']} · {best_cv_row['method']}")
    with k4:
        agent_rows = df_sum[df_sum["method"].str.contains("Agent", case=False)]
        opt_rows = df_sum[df_sum["method"] == "Optuna-Only"]
        if not agent_rows.empty and not opt_rows.empty:
            rt_ratio = opt_rows["mean_runtime_s"].mean() / max(agent_rows["mean_runtime_s"].mean(), 0.01)
            render_metric_card("Agent vs Optuna", f"{rt_ratio:.1f}x faster", "Mean wall-clock ratio")
        else:
            render_metric_card("Total Runs", str(len(runs)))

    st.write("")
    tab_acc, tab_delta, tab_eff, tab_data = st.tabs(
        ["Accuracy & Error Bars", "Delta vs. Baseline", "Efficiency & Variance", "Data Tables"]
    )

    with tab_acc:
        c1, c2 = st.columns(2)
        with c1:
            fig_cv = px.bar(
                df_sum,
                x="dataset",
                y="CV (%)",
                error_y="CV Std (%)",
                color="method",
                barmode="group",
                text="CV (%)",
                title="Mean CV Macro-F1 (± Std)",
                color_discrete_sequence=["#64748b", "#0284c7", "#0f766e"],
            )
            fig_cv.update_layout(
                template="plotly_white",
                height=360,
                paper_bgcolor="rgba(0,0,0,0)",
                yaxis_range=[65, 103],
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=30, r=16, t=60, b=28),
            )
            st.plotly_chart(fig_cv, width="stretch")

        with c2:
            fig_f1 = px.bar(
                df_sum,
                x="dataset",
                y="Test (%)",
                error_y="Test Std (%)",
                color="method",
                barmode="group",
                text="Test (%)",
                title="Mean Final Test Macro-F1 (± Std)",
                color_discrete_sequence=["#64748b", "#0284c7", "#0f766e"],
            )
            fig_f1.update_layout(
                template="plotly_white",
                height=360,
                paper_bgcolor="rgba(0,0,0,0)",
                yaxis_range=[65, 103],
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=30, r=16, t=60, b=28),
            )
            st.plotly_chart(fig_f1, width="stretch")

        # Mean model fits & runtime grouped comparison
        c3, c4 = st.columns(2)
        with c3:
            fig_fits = px.bar(
                df_sum,
                x="dataset",
                y="mean_model_fits",
                color="method",
                barmode="group",
                text="mean_model_fits",
                title="Mean Model Fits Consumed",
                color_discrete_sequence=["#64748b", "#0284c7", "#0f766e"],
            )
            fig_fits.update_layout(template="plotly_white", height=320, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=30, r=16, t=48, b=28))
            st.plotly_chart(fig_fits, width="stretch")
        with c4:
            fig_rt = px.bar(
                df_sum,
                x="dataset",
                y="mean_runtime_s",
                color="method",
                barmode="group",
                text="mean_runtime_s",
                title="Mean Wall-Clock Runtime (s)",
                color_discrete_sequence=["#64748b", "#0284c7", "#0f766e"],
            )
            fig_rt.update_layout(template="plotly_white", height=320, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=30, r=16, t=48, b=28))
            st.plotly_chart(fig_rt, width="stretch")

    with tab_delta:
        st.plotly_chart(build_benchmark_delta_chart(df_sum), width="stretch")
        # Heatmap of Test Macro-F1 across dataset x method
        pivot = df_sum.pivot(index="dataset", columns="method", values="Test (%)")
        fig_hm = go.Figure(
            go.Heatmap(
                z=pivot.values,
                x=list(pivot.columns),
                y=list(pivot.index),
                text=[[f"{v:.2f}%" for v in row] for row in pivot.values],
                texttemplate="%{text}",
                colorscale=[[0.0, "#f1f5f9"], [0.5, "#14b8a6"], [1.0, "#0f172a"]],
                colorbar=dict(title="Test F1 %"),
            )
        )
        fig_hm.update_layout(title="Final Test Macro-F1 Heatmap (Dataset × Method)", template="plotly_white", height=300, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=40, r=20, t=50, b=30))
        st.plotly_chart(fig_hm, width="stretch")

    with tab_eff:
        if runs:
            df_runs = pd.DataFrame(runs)
            df_runs["Test (%)"] = (df_runs["test_f1"] * 100).round(2)
            st.plotly_chart(build_benchmark_efficiency_chart(df_runs), width="stretch")
            fig_box = px.box(
                df_runs,
                x="dataset",
                y="Test (%)",
                color="method",
                points="all",
                title="Seed-by-Seed Final Test Macro-F1 Spread",
                color_discrete_sequence=["#64748b", "#0284c7", "#0f766e"],
            )
            fig_box.update_layout(template="plotly_white", height=350, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=30, r=16, t=48, b=28))
            st.plotly_chart(fig_box, width="stretch")

    with tab_data:
        st.markdown("#### Aggregated Summary")
        cols = [
            "dataset", "method", "n_seeds", "CV (%)", "CV Std (%)",
            "Test (%)", "Test Std (%)", "mean_model_fits", "mean_runtime_s", "decision_mode",
        ]
        st.dataframe(
            df_sum[[c for c in cols if c in df_sum.columns]],
            width="stretch",
            hide_index=True,
            column_config={
                "CV (%)": st.column_config.ProgressColumn("CV (%)", format="%.2f%%", min_value=60.0, max_value=100.0),
                "Test (%)": st.column_config.ProgressColumn("Test (%)", format="%.2f%%", min_value=60.0, max_value=100.0),
            },
        )
        if runs:
            st.markdown("#### Per-Run Records")
            st.dataframe(pd.DataFrame(runs), width="stretch", hide_index=True)
