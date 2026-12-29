"""Model — visual diagnostic scorecard, untouched test evaluation, and skops artifact export."""

from __future__ import annotations

import html
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from app.components import (
    build_classification_metrics_chart,
    build_confusion_matrix_chart,
    build_per_class_metrics_chart,
    build_single_fold_chart,
    build_test_vs_cv_chart,
    render_metric_card,
    render_page_header,
    source_tag_html,
)
from app.explainer import (
    IMBALANCE_LABELS,
    PREPROC_LABELS,
    format_score,
    friendly_model,
)
from app.ui_state import get_active_session_data, init_app_state

init_app_state()

render_page_header(
    "Model",
    "Selected on cross-validation evidence and evaluated once on the locked test split.",
)

summary, experiments, _, _ = get_active_session_data()
if summary is None or summary.best_experiment_id is None:
    st.info("No model selected yet. Complete a run in Agent Run.")
    st.stop()

best = next((e for e in experiments if e.experiment_id == summary.best_experiment_id), None)
if best is None:
    st.warning("Model record not found.")
    st.stop()

ft = summary.final_test_evaluation
st.markdown(
    f"""
    <div class="winner-bar">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <span class="wk">Selected Model · {html.escape(best.experiment_id)}</span>
        {source_tag_html(best.decision_source, best.fallback_reason)}
      </div>
      <h2>{html.escape(friendly_model(best.model_name))}</h2>
      <p>Iteration #{best.iteration} · {html.escape(PREPROC_LABELS.get(best.preprocessing_strategy.value, best.preprocessing_strategy.value))} · {html.escape(IMBALANCE_LABELS.get(best.imbalance_strategy.value, best.imbalance_strategy.value))}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_metric_card("CV Score", format_score(best.cv_score, summary.task_type), f"Baseline Δ {summary.validation_improvement:+.4f}")
with k2:
    render_metric_card("Test Score", format_score(ft.primary_metric_score, summary.task_type) if ft else "—", f"{ft.test_size_rows} rows" if ft else "")
with k3:
    if ft and ft.accuracy is not None:
        render_metric_card("Accuracy", f"{ft.accuracy * 100:.2f}%", f"{int(round(ft.accuracy * ft.test_size_rows))} / {ft.test_size_rows} correct")
    elif ft and ft.rmse is not None:
        render_metric_card("RMSE", f"{ft.rmse:.4f}", f"MAE {ft.mae:.4f}")
    else:
        render_metric_card("Fits", str(best.n_model_fits))
with k4:
    render_metric_card("Training Time", f"{best.execution_time_seconds:.2f}s", f"{best.n_model_fits} fits")

st.write("")
c_top1, c_top2 = st.columns(2)
with c_top1:
    st.plotly_chart(
        build_test_vs_cv_chart(
            baseline_cv=summary.baseline_cv_score,
            best_cv=best.cv_score,
            test_score=ft.primary_metric_score if ft else None,
            task_type_value=summary.task_type.value,
        ),
        width="stretch",
    )
with c_top2:
    if best.fold_scores:
        st.plotly_chart(build_single_fold_chart(best), width="stretch")

if ft is not None and ft.accuracy is not None and ft.confusion_matrix and ft.class_labels:
    c_m1, c_m2 = st.columns(2)
    with c_m1:
        st.plotly_chart(build_confusion_matrix_chart(ft.confusion_matrix, ft.class_labels), width="stretch")
    with c_m2:
        st.plotly_chart(build_classification_metrics_chart(ft), width="stretch")

    st.plotly_chart(build_per_class_metrics_chart(ft.confusion_matrix, ft.class_labels), width="stretch")
elif ft is not None and ft.rmse is not None:
    fig_reg = go.Figure(
        go.Bar(
            x=["MAE", "RMSE", "R²"],
            y=[ft.mae or 0.0, ft.rmse or 0.0, ft.r2 or 0.0],
            marker_color=["#0284c7", "#334155", "#0f766e"],
            text=[f"{ft.mae:.4f}", f"{ft.rmse:.4f}", f"{ft.r2:.4f}"],
            textposition="outside",
        )
    )
    fig_reg.update_layout(title="Regression Test Metrics", template="plotly_white", height=320, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_reg, width="stretch")

col_l, col_r = st.columns([1.2, 1])
with col_l:
    with st.container(border=True):
        st.markdown("**Hyperparameters**")
        st.json(best.hyperparameters)

with col_r:
    with st.container(border=True):
        st.markdown("**Model Artifact (`skops`)**")
        st.caption("Serialized with allow-listed type verification instead of raw pickle.")
        if best.model_artifact_path and Path(best.model_artifact_path).exists():
            p = Path(best.model_artifact_path)
            st.download_button(
                f"Download {p.name}",
                data=p.read_bytes(),
                file_name=p.name,
                mime="application/octet-stream",
                type="primary",
                use_container_width=True,
            )
        else:
            st.caption("No artifact saved for this session.")
