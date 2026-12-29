"""Page 2: Upload & Scan Data — plain-English dataset health & privacy check."""

from __future__ import annotations

import io

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.datasets import load_breast_cancer, load_wine

from app.components import (
    render_guide_box,
    render_kpi_card,
    render_page_header,
)
from app.explainer import summarize_dataset_plain_english
from app.ui_state import get_memory, get_settings, init_app_state
from automl_agent.perception import PerceptionEngine
from automl_agent.schemas import TaskType
from automl_agent.security import SecurityValidationError, validate_csv_upload

init_app_state()
settings = get_settings()

render_page_header(
    "Step 1 · Upload & Scan Your Data",
    "The agent first inspects your spreadsheet to spot what you want to predict, missing blanks, "
    "duplicates, and uneven groups — while keeping every personal row private.",
)

tab_sample, tab_upload = st.tabs(["⚡ Quick Demo Datasets (1-Click)", "📁 Upload Your Own CSV File"])

with tab_sample:
    st.caption("Great for testing and viva demos — no CSV download needed.")
    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown(
            """
            <div class="step-card">
              <div class="step-title">🩺 Breast Cancer Wisconsin</div>
              <div class="step-desc">569 medical rows · 30 numeric measurements.<br><b>Goal:</b> Predict benign vs. malignant tumor (2 classes).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Load Breast Cancer Dataset", type="primary", width="stretch"):
            data = load_breast_cancer(as_frame=True)
            df_s = data.frame.copy()
            st.session_state["active_df"] = df_s
            st.session_state["dataset_name"] = "breast_cancer_wisconsin"
            st.session_state["target_column"] = "target"
            prof = PerceptionEngine().profile(df_s, "target", "breast_cancer_wisconsin")
            st.session_state["dataset_profile"] = prof
            get_memory().save_dataset_profile(prof)
            st.rerun()
    with sc2:
        st.markdown(
            """
            <div class="step-card">
              <div class="step-title">🍷 Wine Classification</div>
              <div class="step-desc">178 chemical rows · 13 numeric features.<br><b>Goal:</b> Predict which of 3 wine varieties a sample belongs to.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Load Wine Dataset", width="stretch"):
            data = load_wine(as_frame=True)
            df_s = data.frame.copy()
            st.session_state["active_df"] = df_s
            st.session_state["dataset_name"] = "wine_classification"
            st.session_state["target_column"] = "target"
            prof = PerceptionEngine().profile(df_s, "target", "wine_classification")
            st.session_state["dataset_profile"] = prof
            get_memory().save_dataset_profile(prof)
            st.rerun()

with tab_upload:
    uploaded = st.file_uploader("Drop a .csv file here (max 50 MB)", type=["csv"])
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        try:
            validate_csv_upload(raw_bytes, uploaded.name, max_upload_mb=settings.max_upload_mb)
            df_u = pd.read_csv(io.BytesIO(raw_bytes))
            st.session_state["active_df"] = df_u
            st.session_state["dataset_name"] = uploaded.name.rsplit(".", 1)[0]
            st.session_state["dataset_profile"] = None
            st.success(f"Loaded `{uploaded.name}` — {df_u.shape[0]:,} rows × {df_u.shape[1]} columns.")
        except SecurityValidationError as exc:
            st.error(f"Upload blocked by safety check: {exc}")
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")

df = st.session_state.get("active_df")
if df is None:
    render_guide_box(
        "<b>Not sure where to start?</b> Click <b>Load Breast Cancer Dataset</b> above — it loads and scans instantly so you can jump straight to watching the agent work!"
    )
    st.stop()

st.write("")
with st.container(border=True):
    st.markdown("#### Choose What You Want to Predict")
    col_t1, col_t2, col_t3, col_t4 = st.columns([2, 1.3, 1.3, 1.1])
    default_target = st.session_state.get("target_column")
    default_idx = list(df.columns).index(default_target) if default_target in df.columns else len(df.columns) - 1
    with col_t1:
        target_col = st.selectbox(
            "Answer Column (Target)",
            options=list(df.columns),
            index=default_idx,
            help="The column you want the AI model to predict.",
        )
    with col_t2:
        override_label = st.selectbox(
            "Problem Type",
            options=["Auto-Detect", "classification", "regression"],
            help="Classification predicts categories (e.g., Yes/No). Regression predicts numbers (e.g., price).",
        )
    with col_t3:
        metric_choice = st.selectbox(
            "Grading Metric",
            options=["Auto", "f1_macro", "f1_weighted", "r2", "neg_rmse"],
            help="How the agent grades models. Auto picks Macro-F1 for categories and R² for numbers.",
        )
    with col_t4:
        st.write("")
        scan_btn = st.button("🔍 Scan Data", type="primary", width="stretch")

if scan_btn:
    try:
        task_override = None if override_label == "Auto-Detect" else TaskType(override_label)
        primary_metric = None if metric_choice == "Auto" else metric_choice
        prof = PerceptionEngine().profile(
            df=df,
            target_column=target_col,
            dataset_name=st.session_state.get("dataset_name") or "uploaded_dataset",
            task_override=task_override,
            primary_metric=primary_metric,
        )
        st.session_state["target_column"] = target_col
        st.session_state["dataset_profile"] = prof
        get_memory().save_dataset_profile(prof)
        st.success("Data scan complete!")
    except Exception as exc:
        st.error(f"Scan failed: {exc}")

profile = st.session_state.get("dataset_profile")
if profile is None:
    st.stop()

st.write("")
render_guide_box(f"<b>Plain-English Health Report:</b><br>{summarize_dataset_plain_english(profile)}")

m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    render_kpi_card("Total Rows", f"{profile.n_rows:,}", "Examples in table")
with m2:
    render_kpi_card("Input Columns", str(profile.n_features), f"{len(profile.numerical_features)} numeric · {len(profile.categorical_features)} text")
with m3:
    render_kpi_card(
        "Missing Blanks",
        f"{profile.missing_rate_overall * 100:.1f}%",
        "Clean!" if profile.missing_total_cells == 0 else f"{profile.missing_total_cells} blank cells",
    )
with m4:
    render_kpi_card(
        "Duplicate Rows",
        str(profile.duplicate_row_count),
        "Clean!" if profile.duplicate_row_count == 0 else "Could inflate score",
    )
with m5:
    if profile.task_type == TaskType.CLASSIFICATION:
        render_kpi_card(
            "Class Balance",
            "Even" if not profile.is_imbalanced else "Uneven",
            f"Ratio {profile.imbalance_ratio:.1f}:1" if profile.imbalance_ratio else f"{profile.n_classes} classes",
        )
    else:
        render_kpi_card("Task Type", "Number", f"Metric: {profile.primary_metric}")

st.write("")
c_left, c_right = st.columns(2)
with c_left:
    if profile.task_type == TaskType.CLASSIFICATION and profile.class_distribution:
        dist_df = pd.DataFrame(
            {
                "Class": [f"Class {k}" for k in profile.class_distribution.keys()],
                "Rows": list(profile.class_distribution.values()),
            }
        )
        fig_cls = px.bar(
            dist_df,
            x="Class",
            y="Rows",
            text="Rows",
            title="How Many Rows Belong to Each Answer Class?",
            color="Class",
            color_discrete_sequence=["#0d9488", "#2563eb", "#f59e0b", "#64748b"],
        )
        fig_cls.update_layout(template="plotly_white", showlegend=False, height=340, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_cls, width="stretch")
    else:
        fig_hist = px.histogram(
            df, x=profile.target_column, title="Distribution of the Answer Column", color_discrete_sequence=["#0d9488"]
        )
        fig_hist.update_layout(template="plotly_white", height=340, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_hist, width="stretch")

with c_right:
    fig_types = px.pie(
        names=["Numeric Columns", "Category / Text Columns"],
        values=[max(len(profile.numerical_features), 0), max(len(profile.categorical_features), 0)],
        hole=0.58,
        title="What Kinds of Input Columns Are in Your Data?",
        color_discrete_sequence=["#0d9488", "#2563eb"],
    )
    fig_types.update_layout(template="plotly_white", height=340, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_types, width="stretch")

missing_rows = [
    {"Column": f.name, "Missing Cells": f.missing_count, "Missing %": round(f.missing_rate * 100, 2)}
    for f in profile.features
    if f.missing_count > 0
]
if missing_rows:
    fig_miss = px.bar(
        pd.DataFrame(missing_rows),
        x="Column",
        y="Missing %",
        title="Columns With Missing Blanks (Auto-filled safely inside training folds)",
        color_discrete_sequence=["#d97706"],
    )
    fig_miss.update_layout(template="plotly_white", height=300, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_miss, width="stretch")

if profile.leakage_indicators:
    st.markdown("### ⚠️ Quality & Possible Cheating (Data Leakage) Warnings")
    for ind in profile.leakage_indicators:
        st.warning(f"**{ind.feature_name}** ({ind.severity}): {ind.description}")

st.markdown("### 🔒 Privacy Check: What Does the AI Brain Actually See?")
p_left, p_right = st.columns(2)
with p_left:
    st.error("🚫 **BLOCKED from AI (Stays Only on Your Computer)**\n\nActual rows, customer/patient values, names, and the sealed final test set are **never** sent to Gemini.")
    st.dataframe(df.head(5), width="stretch", hide_index=True)
with p_right:
    st.success("✅ **SENT to AI (Safe Summary Numbers Only)**\n\nOnly aggregate counts, missing rates, and imbalance ratios leave your machine.")
    st.json(profile.to_llm_summary())

st.write("")
if st.button("➡️  Next: Go to Step 2 — Watch Agent Live", type="primary", width="stretch"):
    st.switch_page("views/autonomous_agent.py")
