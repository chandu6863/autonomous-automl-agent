"""Page 6: Winning Model — final untouched exam results & safe model download."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from app.components import (
    build_confusion_matrix_chart,
    render_guide_box,
    render_kpi_card,
    render_page_header,
    source_badge_html,
)
from app.explainer import (
    IMBALANCE_LABELS,
    PREPROC_LABELS,
    format_score,
    friendly_model,
    friendly_model_desc,
)
from app.ui_state import get_active_session_data, init_app_state

init_app_state()

render_page_header(
    "Step 5 · The Winning Model & Final Exam",
    "We kept 20% of your data locked inside a sealed Final Exam vault during the entire search. "
    "After picking the winner using practice scores only, we opened that vault ONCE to report an honest final grade.",
)

summary, experiments, _, _ = get_active_session_data()
if summary is None or summary.best_experiment_id is None:
    render_guide_box("No winning model yet. Complete <b>Step 2: Watch Agent Live</b> first.", warning=True)
    st.stop()

best = next((e for e in experiments if e.experiment_id == summary.best_experiment_id), None)
if best is None:
    st.warning("Winning experiment record could not be loaded.")
    st.stop()

ft = summary.final_test_evaluation
final_score_txt = format_score(ft.primary_metric_score, summary.task_type) if ft else "—"

st.markdown(
    f"""
    <div class="winner-banner">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <span style="background:rgba(255,255,255,0.2);padding:3px 12px;border-radius:999px;font-size:0.74rem;font-weight:700;">🏆 FINAL CHAMPION MODEL</span>
        {source_badge_html(best.decision_source, best.fallback_reason)}
      </div>
      <h2>{html.escape(friendly_model(best.model_name))}</h2>
      <p>{html.escape(friendly_model_desc(best.model_name))}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Practice Score (CV)", format_score(best.cv_score, summary.task_type), f"Found on Try #{best.iteration}")
with k2:
    render_kpi_card("Final Exam Score", final_score_txt, f"On {ft.test_size_rows} unseen rows" if ft else "Not evaluated")
with k3:
    if ft and ft.accuracy is not None:
        right = int(round(ft.accuracy * ft.test_size_rows))
        render_kpi_card("Correct Predictions", f"{right} / {ft.test_size_rows}", f"{ft.accuracy * 100:.1f}% accuracy on new data")
    elif ft and ft.rmse is not None:
        render_kpi_card("Average Error (RMSE)", f"{ft.rmse:.3f}", "Lower error is better")
    else:
        render_kpi_card("Improvement", f"{summary.validation_improvement:+.4f}", "vs starter baseline")
with k4:
    render_kpi_card("Model Cleaning", best.preprocessing_strategy.value.title(), IMBALANCE_LABELS.get(best.imbalance_strategy.value, best.imbalance_strategy.value))

st.write("")
col_l, col_r = st.columns([1.2, 1])

with col_l:
    st.markdown("### How Did It Do on the Sealed Final Exam?")
    if ft is not None and ft.accuracy is not None and ft.confusion_matrix and ft.class_labels:
        render_guide_box(
            "<b>Reading the chart:</b> Dark squares on the diagonal (top-left to bottom-right) are <b>correct predictions</b>. "
            "Squares off the diagonal are <b>mistakes</b>. Smaller off-diagonal numbers mean a better model!"
        )
        st.plotly_chart(build_confusion_matrix_chart(ft.confusion_matrix, ft.class_labels), width="stretch")
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Precision (Trustworthiness)", f"{(ft.precision or 0)*100:.2f}%")
        mc2.metric("Recall (Caught Cases)", f"{(ft.recall or 0)*100:.2f}%")
        mc3.metric("Weighted F1", f"{(ft.f1_weighted or 0)*100:.2f}%")
    elif ft is not None and ft.rmse is not None:
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("MAE", f"{ft.mae:.4f}")
        mc2.metric("MSE", f"{ft.mse:.4f}")
        mc3.metric("RMSE", f"{ft.rmse:.4f}")
        mc4.metric("R²", f"{ft.r2:.4f}")
    else:
        st.info("No final test metrics recorded.")

with col_r:
    st.markdown("### Model Recipe (Settings Used)")
    with st.container(border=True):
        st.markdown(
            f"- **Algorithm:** `{best.model_name}`\n"
            f"- **Data Cleaning:** {PREPROC_LABELS.get(best.preprocessing_strategy.value, best.preprocessing_strategy.value)}\n"
            f"- **Class Balance:** {IMBALANCE_LABELS.get(best.imbalance_strategy.value, best.imbalance_strategy.value)}\n"
            f"- **Training Time:** `{best.execution_time_seconds:.2f}s` ({best.n_model_fits} fits)"
        )
        st.caption("Exact Hyperparameters:")
        st.json(best.hyperparameters)

    st.markdown("### 📦 Download Trained Model Safely")
    st.caption("Saved as `.skops` (safer than Python pickle — verifies allowed types before loading).")
    if best.model_artifact_path:
        p = Path(best.model_artifact_path)
        if p.exists():
            st.download_button(
                label=f"⬇️ Download {p.name}",
                data=p.read_bytes(),
                file_name=p.name,
                mime="application/octet-stream",
                type="primary",
                width="stretch",
            )
            meta_path = p.with_suffix(".meta.json")
            if meta_path.exists():
                with st.expander("View Model Metadata Card"):
                    st.code(meta_path.read_text(encoding="utf-8"), language="json")
        else:
            st.warning("Model file is no longer on disk.")
    else:
        st.info("No model file was persisted for this run.")
