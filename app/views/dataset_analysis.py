"""Datasets view — CSV upload (up to 500 MB), profiling, and LLM privacy inspection."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.datasets import load_breast_cancer, load_wine

from app.components import (
    render_metric_card,
    render_note,
    render_page_header,
)
from app.ui_state import get_memory, get_settings, init_app_state
from automl_agent.perception import PerceptionEngine
from automl_agent.schemas import TaskType
from automl_agent.security import (
    SecurityValidationError,
    suggest_target_columns,
    validate_csv_upload,
)

init_app_state()
settings = get_settings()

render_page_header(
    "Datasets",
    f"Upload a CSV file (up to {int(settings.max_upload_mb)} MB) or select a public benchmark dataset.",
)

t_upload, t_sample = st.tabs(["Upload CSV", "Sample datasets"])

with t_upload:
    server_limit = st.config.get_option("server.maxUploadSize")
    effective_limit = min(float(settings.max_upload_mb), float(server_limit)) if server_limit else float(settings.max_upload_mb)
    if settings.max_upload_mb < 500:
        render_note(
            f"Your local <code>.env</code> currently overrides <code>MAX_UPLOAD_MB={int(settings.max_upload_mb)}</code>. "
            "Update it to <code>MAX_UPLOAD_MB=500</code> and restart Streamlit to enable 500 MB uploads.",
            warning=True,
        )
    uploaded = st.file_uploader(
        f"CSV file (max {int(effective_limit)} MB)",
        type=["csv"],
        help=f"Configured limit: app={int(settings.max_upload_mb)} MB, Streamlit server={server_limit} MB.",
    )
    if uploaded is not None:
        upload_sig = (uploaded.name, int(uploaded.size))
        if upload_sig != st.session_state.get("uploaded_file_sig"):
            try:
                validate_csv_upload(
                    None,
                    uploaded.name,
                    max_upload_mb=settings.max_upload_mb,
                    size_bytes=uploaded.size,
                )
                with st.spinner(f"Reading {uploaded.name} ({uploaded.size / (1024 * 1024):.1f} MB)..."):
                    uploaded.seek(0)
                    df_u = pd.read_csv(uploaded, low_memory=False)
                st.session_state["active_df"] = df_u
                st.session_state["dataset_name"] = uploaded.name.rsplit(".", 1)[0]
                st.session_state["target_column"] = None
                st.session_state["dataset_profile"] = None
                st.session_state["uploaded_file_sig"] = upload_sig
                st.session_state.pop("target_suggestions_cache", None)
                size_mb = uploaded.size / (1024 * 1024)
                st.success(f"Loaded {uploaded.name} ({size_mb:.2f} MB · {df_u.shape[0]:,} rows × {df_u.shape[1]} columns).")
            except SecurityValidationError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Failed to parse CSV: {exc}")
        elif st.session_state.get("active_df") is not None:
            df_cached = st.session_state["active_df"]
            size_mb = uploaded.size / (1024 * 1024)
            st.caption(f"Loaded: {uploaded.name} ({size_mb:.2f} MB · {df_cached.shape[0]:,} rows × {df_cached.shape[1]} columns)")

with t_sample:
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Breast Cancer Wisconsin**")
            st.caption("569 rows · 30 numeric features · Binary classification")
            if st.button("Load dataset", key="load_bc", type="primary", use_container_width=True):
                data = load_breast_cancer(as_frame=True)
                df_s = data.frame.copy()
                prof = PerceptionEngine().profile(df_s, "target", "breast_cancer_wisconsin")
                st.session_state.update(
                    active_df=df_s,
                    dataset_name="breast_cancer_wisconsin",
                    target_column="target",
                    dataset_profile=prof,
                    uploaded_file_sig=None,
                )
                st.session_state.pop("target_suggestions_cache", None)
                get_memory().save_dataset_profile(prof)
                st.rerun()
    with c2:
        with st.container(border=True):
            st.markdown("**Wine Classification**")
            st.caption("178 rows · 13 numeric features · 3-class classification")
            if st.button("Load dataset", key="load_wine", use_container_width=True):
                data = load_wine(as_frame=True)
                df_s = data.frame.copy()
                prof = PerceptionEngine().profile(df_s, "target", "wine_classification")
                st.session_state.update(
                    active_df=df_s,
                    dataset_name="wine_classification",
                    target_column="target",
                    dataset_profile=prof,
                    uploaded_file_sig=None,
                )
                st.session_state.pop("target_suggestions_cache", None)
                get_memory().save_dataset_profile(prof)
                st.rerun()

df = st.session_state.get("active_df")
if df is None:
    st.stop()

st.write("")
with st.container(border=True):
    ds_sig = (st.session_state.get("dataset_name"), df.shape)
    cached_sug = st.session_state.get("target_suggestions_cache")
    if cached_sug is None or cached_sug[0] != ds_sig:
        suggestions = suggest_target_columns(df)
        st.session_state["target_suggestions_cache"] = (ds_sig, suggestions)
    else:
        suggestions = cached_sug[1]

    col_t1, col_t2, col_t3, col_t4 = st.columns([2, 1.2, 1.2, 1])
    default_target = st.session_state.get("target_column")
    if default_target in df.columns:
        default_idx = list(df.columns).index(default_target)
    elif suggestions["classification"]:
        default_idx = list(df.columns).index(suggestions["classification"][-1])
    else:
        default_idx = len(df.columns) - 1
    target_col = col_t1.selectbox("Target column", options=list(df.columns), index=default_idx)
    override_label = col_t2.selectbox("Task", options=["Auto", "classification", "regression"])
    metric_choice = col_t3.selectbox("Primary metric", options=["Auto", "f1_macro", "f1_weighted", "r2", "neg_rmse"])
    col_t4.write("")
    profile_btn = col_t4.button("Profile", type="primary", use_container_width=True)

if profile_btn:
    try:
        with st.spinner(f"Profiling {df.shape[0]:,} rows × {df.shape[1]} columns..."):
            prof = PerceptionEngine().profile(
                df=df,
                target_column=target_col,
                dataset_name=st.session_state.get("dataset_name") or "uploaded_dataset",
                task_override=None if override_label == "Auto" else TaskType(override_label),
                primary_metric=None if metric_choice == "Auto" else metric_choice,
            )
            st.session_state["target_column"] = target_col
            st.session_state["dataset_profile"] = prof
            get_memory().save_dataset_profile(prof)
    except SecurityValidationError as exc:
        st.session_state["dataset_profile"] = None
        st.error(str(exc))
        if suggestions["classification"]:
            st.info(
                "Suggested classification target columns (2–20 unique values): "
                + ", ".join(f"`{c}`" for c in suggestions["classification"])
            )
        if suggestions["regression"]:
            st.info(
                "Suggested regression target columns (numeric): "
                + ", ".join(f"`{c}`" for c in suggestions["regression"])
            )
    except Exception as exc:
        st.session_state["dataset_profile"] = None
        st.error(f"Profiling failed: {exc}")

profile = st.session_state.get("dataset_profile")
if profile is None:
    st.stop()

st.write("")
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    render_metric_card("Rows", f"{profile.n_rows:,}", f"{profile.estimated_memory_mb:.1f} MB in memory")
with m2:
    render_metric_card("Features", str(profile.n_features), f"{len(profile.numerical_features)} num · {len(profile.categorical_features)} cat")
with m3:
    render_metric_card("Task", profile.task_type.value.title(), profile.primary_metric)
with m4:
    render_metric_card("Missing", f"{profile.missing_rate_overall * 100:.2f}%", f"{profile.missing_total_cells} cells")
with m5:
    if profile.task_type == TaskType.CLASSIFICATION and profile.imbalance_ratio:
        render_metric_card("Imbalance", f"{profile.imbalance_ratio:.2f}x", "Imbalanced" if profile.is_imbalanced else "Balanced")
    else:
        render_metric_card("Duplicates", str(profile.duplicate_row_count), f"{profile.duplicate_row_rate * 100:.2f}%")

st.write("")
c_left, c_right = st.columns(2)
with c_left:
    if profile.task_type == TaskType.CLASSIFICATION and profile.class_distribution:
        dist_df = pd.DataFrame(
            {"Class": [str(k) for k in profile.class_distribution.keys()], "Count": list(profile.class_distribution.values())}
        )
        fig_cls = px.bar(dist_df, x="Class", y="Count", text="Count", title="Target Distribution", color_discrete_sequence=["#0f766e"])
        fig_cls.update_layout(template="plotly_white", height=320, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=30, r=16, t=46, b=28))
        st.plotly_chart(fig_cls, width="stretch")
    else:
        plot_df = df[[profile.target_column]].dropna()
        if len(plot_df) > 10_000:
            plot_df = plot_df.sample(n=10_000, random_state=42)
        fig_hist = px.histogram(plot_df, x=profile.target_column, title="Target Distribution", color_discrete_sequence=["#0f766e"])
        fig_hist.update_layout(template="plotly_white", height=320, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=30, r=16, t=46, b=28))
        st.plotly_chart(fig_hist, width="stretch")

with c_right:
    missing_rows = [
        {"Feature": f.name, "Missing %": round(f.missing_rate * 100, 2)}
        for f in profile.features if f.missing_count > 0
    ]
    if missing_rows:
        fig_miss = px.bar(pd.DataFrame(missing_rows), x="Feature", y="Missing %", title="Missing Values by Feature", color_discrete_sequence=["#b45309"])
        fig_miss.update_layout(template="plotly_white", height=320, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=30, r=16, t=46, b=28))
        st.plotly_chart(fig_miss, width="stretch")
    else:
        fig_t = px.pie(
            names=["Numerical", "Categorical"],
            values=[len(profile.numerical_features), len(profile.categorical_features)],
            hole=0.6,
            title="Feature Types",
            color_discrete_sequence=["#0f766e", "#475569"],
        )
        fig_t.update_layout(template="plotly_white", height=320, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=20, r=20, t=46, b=20))
        st.plotly_chart(fig_t, width="stretch")

if profile.leakage_indicators:
    render_note(
        f"<strong>{len(profile.leakage_indicators)} data quality / leakage flag(s) detected:</strong> "
        + " · ".join(f"<code>{i.feature_name}</code> ({i.indicator_type})" for i in profile.leakage_indicators[:5]),
        warning=True,
    )

t_feat, t_priv = st.tabs(["Feature summary", "LLM metadata payload (privacy check)"])
with t_feat:
    st.dataframe(
        [
            {
                "Feature": f.name,
                "Type": f.kind,
                "Missing %": round(f.missing_rate * 100, 2),
                "Unique": f.n_unique,
                "Mean": round(f.mean, 3) if f.mean is not None else None,
                "Std": round(f.std, 3) if f.std is not None else None,
                "Skew": round(f.skewness, 2) if f.skewness is not None else None,
            }
            for f in profile.features
        ],
        width="stretch",
        hide_index=True,
    )
with t_priv:
    st.caption("Only aggregate statistics below are passed to the reasoning provider; raw rows remain local.")
    st.json(profile.to_llm_summary())

if st.button("Continue to Agent Run", type="primary"):
    st.switch_page("views/autonomous_agent.py")
