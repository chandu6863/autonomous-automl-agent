"""Benchmarks — controlled comparison of Baseline ML, Optuna-Only, and Proposed Agent."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import (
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
    df_sum["Test (%)"] = (df_sum["test_f1_mean"] * 100).round(2)

    c1, c2 = st.columns(2)
    with c1:
        fig_cv = px.bar(
            df_sum,
            x="dataset",
            y="CV (%)",
            color="method",
            barmode="group",
            text="CV (%)",
            title="Mean CV Macro-F1 (%)",
            color_discrete_sequence=["#64748b", "#0284c7", "#0f766e"],
        )
        fig_cv.update_layout(template="plotly_white", height=340, paper_bgcolor="rgba(0,0,0,0)", yaxis_range=[65, 102], margin=dict(l=30, r=16, t=46, b=28))
        st.plotly_chart(fig_cv, width="stretch")

    with c2:
        fig_f1 = px.bar(
            df_sum,
            x="dataset",
            y="Test (%)",
            color="method",
            barmode="group",
            text="Test (%)",
            title="Mean Final Test Macro-F1 (%)",
            color_discrete_sequence=["#64748b", "#0284c7", "#0f766e"],
        )
        fig_f1.update_layout(template="plotly_white", height=340, paper_bgcolor="rgba(0,0,0,0)", yaxis_range=[65, 102], margin=dict(l=30, r=16, t=46, b=28))
        st.plotly_chart(fig_f1, width="stretch")

    st.markdown("#### Aggregated Results")
    cols = [
        "dataset", "method", "n_seeds", "best_cv_f1_mean", "best_cv_f1_std",
        "test_f1_mean", "test_f1_std", "mean_model_fits", "mean_runtime_s", "decision_mode",
    ]
    st.dataframe(df_sum[[c for c in cols if c in df_sum.columns]], width="stretch", hide_index=True)

if runs:
    df_runs = pd.DataFrame(runs)
    with st.expander("Per-run records"):
        st.dataframe(df_runs, width="stretch", hide_index=True)
