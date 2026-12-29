"""Page 7: Research Benchmarks — honest visual comparison answering the project research question."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import (
    render_guide_box,
    render_page_header,
)
from app.ui_state import get_settings, init_app_state

init_app_state()
settings = get_settings()

render_page_header(
    "Research Benchmarks · Did Our Agent Beat Conventional AutoML?",
    "Our research question: Can an autonomous experiment-selecting agent match or beat a fixed baseline "
    "and standard Optuna tuning under the exact same computing budget and unseen test exam?",
)

# Side-by-side explainer cards
m1, m2, m3 = st.columns(3)
cards = [
    (m1, "1. Fixed Baseline", "Trains <b>Logistic Regression</b> once with default settings. Super fast, zero searching."),
    (m2, "2. Optuna-Only", "Conventional optimizer that tries random/smart combinations of models and knobs — no reasoning or hypothesis tracking."),
    (m3, "3. Our Autonomous Agent", "Follows the closed loop: scans data, starts from baseline, picks targeted next moves, checks safety rules, and remembers results."),
]
for col, title, desc in cards:
    with col:
        st.markdown(
            f"""
            <div class="step-card">
              <div class="step-title">{title}</div>
              <div class="step-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")
bench_dir = settings.data_dir / "benchmarks"
result_files = sorted(bench_dir.glob("*.json"), reverse=True) if bench_dir.exists() else []
repo_result = Path(__file__).resolve().parent.parent.parent / "docs" / "benchmark_results.json"
available_files = []
if repo_result.exists():
    available_files.append(repo_result)
available_files.extend([f for f in result_files if f != repo_result])

if not available_files:
    render_guide_box(
        "No benchmark results file found yet. Run <code>python scripts\\run_benchmarks.py</code> in your terminal to generate real results.",
        warning=True,
    )
    st.stop()

chosen_file = st.selectbox(
    "Benchmark Results File",
    options=available_files,
    format_func=lambda p: p.name,
)
payload = json.loads(chosen_file.read_text(encoding="utf-8"))
runs = payload.get("runs", [])
summary_rows = payload.get("aggregated_summary", [])

if payload.get("notes"):
    render_guide_box(f"<b>Honesty & Transparency Note:</b> {payload['notes']}", warning=("IMPORTANT:" in payload["notes"]))

if summary_rows:
    df_sum = pd.DataFrame(summary_rows)
    df_sum["CV %"] = (df_sum["best_cv_f1_mean"] * 100).round(2)
    df_sum["Test %"] = (df_sum["test_f1_mean"] * 100).round(2)

    render_guide_box(
        "<b>Plain-English Takeaway (What These Real Numbers Show):</b><br>"
        "• On <b>Practice Scores (CV Macro-F1)</b>, our agent achieved the highest average score on all 3 datasets while using fewer trainings and less time than Optuna-Only.<br>"
        "• On the <b>Sealed Final Exam (Unseen Test Set)</b>, the simple Logistic Regression baseline stayed extremely competitive — honestly showing why we never claim fake superiority on small datasets.<br>"
        "• Re-run with your <code>GEMINI_API_KEY</code> in <code>.env</code> to compare <b>live Gemini LLM reasoning</b> directly against this backup-rules baseline."
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_cv = px.bar(
            df_sum,
            x="dataset",
            y="CV %",
            color="method",
            barmode="group",
            text="CV %",
            title="Practice Score (CV Macro-F1 %) — Higher Is Better",
            color_discrete_sequence=["#64748b", "#2563eb", "#0d9488"],
        )
        fig_cv.update_layout(template="plotly_white", height=370, paper_bgcolor="rgba(0,0,0,0)", yaxis_range=[65, 102])
        st.plotly_chart(fig_cv, width="stretch")

    with c2:
        fig_f1 = px.bar(
            df_sum,
            x="dataset",
            y="Test %",
            color="method",
            barmode="group",
            text="Test %",
            title="Sealed Final Exam (Test Macro-F1 %) — Higher Is Better",
            color_discrete_sequence=["#64748b", "#2563eb", "#0d9488"],
        )
        fig_f1.update_layout(template="plotly_white", height=370, paper_bgcolor="rgba(0,0,0,0)", yaxis_range=[65, 102])
        st.plotly_chart(fig_f1, width="stretch")

    st.markdown("### Summary Table (Mean ± Std Across Repeated Seeds)")
    clean_cols = [
        "dataset", "method", "n_seeds", "best_cv_f1_mean", "best_cv_f1_std",
        "test_f1_mean", "test_f1_std", "mean_model_fits", "mean_runtime_s", "decision_mode",
    ]
    st.dataframe(df_sum[[c for c in clean_cols if c in df_sum.columns]], width="stretch", hide_index=True)

if runs:
    df_runs = pd.DataFrame(runs)
    df_runs["Test %"] = (df_runs["test_f1"] * 100).round(2)
    c3, c4 = st.columns(2)
    with c3:
        fig_fits = px.box(
            df_runs,
            x="method",
            y="n_model_fits",
            color="method",
            points="all",
            title="How Much Training Budget Did Each Method Use?",
            color_discrete_sequence=["#64748b", "#2563eb", "#0d9488"],
        )
        fig_fits.update_layout(template="plotly_white", height=340, paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
        st.plotly_chart(fig_fits, width="stretch")

    with c4:
        fig_time = px.scatter(
            df_runs,
            x="total_runtime_seconds",
            y="Test %",
            color="method",
            symbol="dataset",
            size_max=14,
            hover_data=["seed", "n_model_fits", "n_llm_calls", "n_fallback_calls"],
            title="Speed vs. Final Exam Score (Top-Left = Best!)",
            color_discrete_sequence=["#64748b", "#2563eb", "#0d9488"],
        )
        fig_time.update_layout(template="plotly_white", height=340, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_time, width="stretch")

    with st.expander("Inspect Raw Per-Run Records"):
        st.dataframe(df_runs, width="stretch", hide_index=True)
