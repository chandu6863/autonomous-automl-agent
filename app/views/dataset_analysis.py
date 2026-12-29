"""Page 2: Dataset Analysis."""

from __future__ import annotations

import io

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.datasets import load_breast_cancer, load_wine

from app.ui_state import get_memory, get_settings, init_app_state
from automl_agent.perception import PerceptionEngine
from automl_agent.schemas import TaskType
from automl_agent.security import SecurityValidationError, validate_csv_upload

init_app_state()
settings = get_settings()

st.title("Dataset Analysis & Perception Engine")
st.caption(
    "Upload a CSV dataset or load a built-in benchmark dataset for rapid demonstration. "
    "Only aggregate statistics are exposed to the LLM reasoning module."
)

tab_upload, tab_sample = st.tabs(["Upload CSV", "Load Public Sample Dataset"])

with tab_upload:
    uploaded = st.file_uploader("Upload tabular CSV file", type=["csv"])
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        try:
            validate_csv_upload(raw_bytes, uploaded.name, max_upload_mb=settings.max_upload_mb)
            df = pd.read_csv(io.BytesIO(raw_bytes))
            st.session_state["active_df"] = df
            st.session_state["dataset_name"] = uploaded.name.rsplit(".", 1)[0]
            st.success(f"Validated & loaded `{uploaded.name}` ({df.shape[0]} rows × {df.shape[1]} columns).")
        except SecurityValidationError as exc:
            st.error(f"Upload validation rejected: {exc}")
        except Exception as exc:
            st.error(f"Could not parse CSV: {exc}")

with tab_sample:
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Load Breast Cancer Wisconsin", width="stretch"):
            data = load_breast_cancer(as_frame=True)
            st.session_state["active_df"] = data.frame.copy()
            st.session_state["dataset_name"] = "breast_cancer_wisconsin"
            st.session_state["target_column"] = "target"
            st.rerun()
    with col2:
        if st.button("Load Wine Classification", width="stretch"):
            data = load_wine(as_frame=True)
            st.session_state["active_df"] = data.frame.copy()
            st.session_state["dataset_name"] = "wine_classification"
            st.session_state["target_column"] = "target"
            st.rerun()

df = st.session_state.get("active_df")
if df is None:
    st.info("Upload a CSV or load a sample dataset above to run the Perception Engine.")
    st.stop()

st.divider()
col_t1, col_t2, col_t3 = st.columns([2, 1, 1])
default_target = st.session_state.get("target_column")
default_idx = list(df.columns).index(default_target) if default_target in df.columns else len(df.columns) - 1
with col_t1:
    target_col = st.selectbox("Target Column", options=list(df.columns), index=default_idx)
with col_t2:
    override_label = st.selectbox("Task Override", options=["Auto-Detect", "classification", "regression"])
with col_t3:
    metric_choice = st.selectbox("Primary Metric", options=["Auto", "f1_macro", "f1_weighted", "r2", "neg_rmse"])

task_override = None if override_label == "Auto-Detect" else TaskType(override_label)
primary_metric = None if metric_choice == "Auto" else metric_choice

if st.button("Run Perception Engine", type="primary"):
    try:
        profile = PerceptionEngine().profile(
            df=df,
            target_column=target_col,
            dataset_name=st.session_state.get("dataset_name") or "uploaded_dataset",
            task_override=task_override,
            primary_metric=primary_metric,
        )
        st.session_state["target_column"] = target_col
        st.session_state["dataset_profile"] = profile
        get_memory().save_dataset_profile(profile)
        st.success(f"Profiled `{profile.dataset_name}` as **{profile.task_type.value}** (`{profile.primary_metric}`).")
    except Exception as exc:
        st.error(f"Profiling failed: {exc}")

profile = st.session_state.get("dataset_profile")
if profile is not None:
    st.divider()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Rows", profile.n_rows)
    m2.metric("Features", profile.n_features)
    m3.metric("Num / Cat", f"{len(profile.numerical_features)} / {len(profile.categorical_features)}")
    m4.metric("Missing %", f"{profile.missing_rate_overall*100:.2f}%")
    m5.metric("Duplicates", profile.duplicate_row_count)

    st.write(
        f"**Task:** `{profile.task_type.value}` | **Primary Metric:** `{profile.primary_metric}` | "
        f"**Size Category:** `{profile.size_category}` | **Est. Memory:** `{profile.estimated_memory_mb:.2f} MB` | "
        f"**Imbalanced:** `{profile.is_imbalanced}` (ratio: `{profile.imbalance_ratio}`)"
    )

    c_left, c_right = st.columns(2)
    with c_left:
        if profile.task_type == TaskType.CLASSIFICATION and profile.class_distribution:
            fig_cls = px.bar(
                x=list(profile.class_distribution.keys()),
                y=list(profile.class_distribution.values()),
                labels={"x": "Class", "y": "Count"},
                title="Target Class Distribution",
                color_discrete_sequence=["#0f766e"],
            )
            fig_cls.update_layout(template="plotly_white", height=320)
            st.plotly_chart(fig_cls, width="stretch")
        else:
            fig_hist = px.histogram(
                df, x=profile.target_column, title="Target Distribution", color_discrete_sequence=["#0f766e"]
            )
            fig_hist.update_layout(template="plotly_white", height=320)
            st.plotly_chart(fig_hist, width="stretch")

    with c_right:
        missing_rows = [
            {"Feature": f.name, "Missing Count": f.missing_count, "Missing %": round(f.missing_rate * 100, 2)}
            for f in profile.features
            if f.missing_count > 0
        ]
        if missing_rows:
            fig_miss = px.bar(
                pd.DataFrame(missing_rows),
                x="Feature",
                y="Missing %",
                title="Missing Value Rate by Feature",
                color_discrete_sequence=["#b45309"],
            )
            fig_miss.update_layout(template="plotly_white", height=320)
            st.plotly_chart(fig_miss, width="stretch")
        else:
            st.success("No missing values detected across any feature.")

    if profile.leakage_indicators:
        st.markdown("### Potential Data Leakage & Quality Indicators")
        st.dataframe(
            [ind.model_dump() for ind in profile.leakage_indicators],
            width="stretch",
        )

    with st.expander("Feature-Level Profile Table"):
        st.dataframe([f.model_dump() for f in profile.features], width="stretch")

    with st.expander("Inspect Exact Privacy-Minimized Metadata Sent to LLM"):
        st.json(profile.to_llm_summary())
        st.caption("Notice: zero raw dataset rows or sample records are included.")
