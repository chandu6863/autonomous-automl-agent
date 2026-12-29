"""Page 7: Research Evaluation (Baseline vs Optuna-Only vs Proposed Agent)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from app.ui_state import get_settings, init_app_state

init_app_state()
settings = get_settings()

st.title("Research Evaluation & Benchmarking")
st.caption(
    "Research Question: Can an LLM-guided autonomous AutoML Agent select experiments more effectively "
    "than conventional optimization approaches under comparable computational budgets?"
)

st.markdown(
    """
Honest empirical reporting policy:
- All comparisons use the **exact same datasets, train/test splits, CV folds, preprocessing policy, and primary metric**.
- Runs explicitly record whether the Proposed Agent used **real Gemini LLM calls** or **deterministic fallback**.
- No scores are fabricated or cherry-picked.
"""
)

bench_dir = settings.data_dir / "benchmarks"
result_files = sorted(bench_dir.glob("*.json"), reverse=True) if bench_dir.exists() else []
repo_result = Path(__file__).resolve().parent.parent.parent / "docs" / "benchmark_results.json"
available_files = []
if repo_result.exists():
    available_files.append(repo_result)
available_files.extend([f for f in result_files if f != repo_result])

if not available_files:
    st.info(
        "No benchmark results file found yet. Run `python scripts/run_benchmarks.py` "
        "from the terminal to execute reproducible comparisons."
    )
    st.stop()

chosen_file = st.selectbox(
    "Select Benchmark Results Artifact",
    options=available_files,
    format_func=lambda p: str(p.name),
)
payload = json.loads(chosen_file.read_text(encoding="utf-8"))
runs = payload.get("runs", [])
summary_rows = payload.get("aggregated_summary", [])

if payload.get("notes"):
    st.warning(payload["notes"])

if summary_rows:
    st.markdown("### Aggregated Results (Mean ± Std across Seeds)")
    df_sum = pd.DataFrame(summary_rows)
    st.dataframe(df_sum, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig_f1 = px.bar(
            df_sum,
            x="dataset",
            y="test_f1_mean",
            color="method",
            barmode="group",
            error_y="test_f1_std" if "test_f1_std" in df_sum.columns else None,
            title="Final Test Macro-F1 by Method & Dataset",
        )
        fig_f1.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_f1, width="stretch")

    with c2:
        fig_cv = px.bar(
            df_sum,
            x="dataset",
            y="best_cv_f1_mean",
            color="method",
            barmode="group",
            error_y="best_cv_f1_std" if "best_cv_f1_std" in df_sum.columns else None,
            title="Best CV Macro-F1 by Method & Dataset",
        )
        fig_cv.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_cv, width="stretch")

if runs:
    df_runs = pd.DataFrame(runs)
    c3, c4 = st.columns(2)
    with c3:
        fig_fits = px.box(
            df_runs,
            x="method",
            y="n_model_fits",
            color="method",
            points="all",
            facet_col="dataset",
            title="Model-Fit Budget Usage by Method",
        )
        fig_fits.update_layout(template="plotly_white", height=340)
        st.plotly_chart(fig_fits, width="stretch")

    with c4:
        fig_time = px.scatter(
            df_runs,
            x="total_runtime_seconds",
            y="test_f1",
            color="method",
            symbol="dataset",
            hover_data=["seed", "n_model_fits", "n_llm_calls", "n_fallback_calls"],
            title="Wall-Clock Time vs Final Test Macro-F1",
        )
        fig_time.update_layout(template="plotly_white", height=340)
        st.plotly_chart(fig_time, width="stretch")

    with st.expander("Raw Per-Run Benchmark Records"):
        st.dataframe(df_runs, width="stretch")
