"""Page 6: Best Model & Safe Artifact Download."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app.components import build_confusion_matrix_chart, render_source_badge
from app.ui_state import get_active_session_data, init_app_state

init_app_state()

st.title("Best Model & Final Untouched Test Evaluation")
st.caption(
    "Selected purely by cross-validation evidence. The held-out test set was locked inside "
    "`TestSetVault` during experimentation and evaluated exactly once at the end."
)

summary, experiments, _, _ = get_active_session_data()
if summary is None or summary.best_experiment_id is None:
    st.info("No best model selected yet. Run the agent first.")
    st.stop()

best = next((e for e in experiments if e.experiment_id == summary.best_experiment_id), None)
if best is None:
    st.warning("Best experiment record not found.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Selected Model", best.model_name)
c2.metric("CV Score", f"{best.cv_score:.4f} ± {best.cv_std:.4f}")
c3.metric("Baseline Delta", f"{summary.validation_improvement:+.4f}")
if summary.final_test_evaluation is not None:
    c4.metric(
        f"Final Test ({summary.final_test_evaluation.primary_metric_name})",
        f"{summary.final_test_evaluation.primary_metric_score:.4f}",
    )

render_source_badge(best.decision_source, best.fallback_reason)

col_l, col_r = st.columns(2)
with col_l:
    st.markdown("### Selected Configuration")
    st.json(
        {
            "experiment_id": best.experiment_id,
            "iteration": best.iteration,
            "action": best.action.value,
            "model_name": best.model_name,
            "preprocessing_strategy": best.preprocessing_strategy.value,
            "imbalance_strategy": best.imbalance_strategy.value,
            "hyperparameters": best.hyperparameters,
            "n_model_fits": best.n_model_fits,
            "execution_time_seconds": best.execution_time_seconds,
        }
    )

with col_r:
    st.markdown("### Final Untouched Test Metrics")
    ft = summary.final_test_evaluation
    if ft is not None:
        if ft.accuracy is not None:
            st.write(
                f"- **Test Rows:** `{ft.test_size_rows}`\n"
                f"- **Accuracy:** `{ft.accuracy:.4f}`\n"
                f"- **Macro Precision:** `{ft.precision:.4f}`\n"
                f"- **Macro Recall:** `{ft.recall:.4f}`\n"
                f"- **Macro F1:** `{ft.f1_macro:.4f}`\n"
                f"- **Weighted F1:** `{ft.f1_weighted:.4f}`"
            )
            if ft.confusion_matrix and ft.class_labels:
                st.plotly_chart(
                    build_confusion_matrix_chart(ft.confusion_matrix, ft.class_labels),
                    width="stretch",
                )
        elif ft.rmse is not None:
            st.write(
                f"- **Test Rows:** `{ft.test_size_rows}`\n"
                f"- **MAE:** `{ft.mae:.4f}`\n"
                f"- **MSE:** `{ft.mse:.4f}`\n"
                f"- **RMSE:** `{ft.rmse:.4f}`\n"
                f"- **R²:** `{ft.r2:.4f}`"
            )

st.divider()
st.markdown("### Safe Model Artifact Download (`skops`)")
st.caption(
    "Pipelines are serialized using `skops` (instead of unsafe raw pickle) with an allow-listed "
    "type check on load."
)
if best.model_artifact_path:
    p = Path(best.model_artifact_path)
    if p.exists():
        st.download_button(
            label=f"Download {p.name}",
            data=p.read_bytes(),
            file_name=p.name,
            mime="application/octet-stream",
        )
        meta_path = p.with_suffix(".meta.json")
        if meta_path.exists():
            with st.expander("Artifact Metadata JSON"):
                st.code(meta_path.read_text(encoding="utf-8"), language="json")
    else:
        st.warning("Model file no longer exists on disk.")
else:
    st.info("No serialized model file saved for this session.")
