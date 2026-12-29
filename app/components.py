"""Reusable Streamlit UI components and Plotly chart builders."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from automl_agent.schemas import DecisionSource, ExperimentResult, ExperimentStatus


def render_source_badge(source: DecisionSource | str, fallback_reason: str | None = None) -> None:
    """Explicitly distinguish REAL LLM reasoning from deterministic fallback."""
    val = source.value if isinstance(source, DecisionSource) else str(source)
    if val == DecisionSource.LLM_GEMINI.value:
        st.markdown(
            "<span style='background:#0f766e;color:white;padding:3px 9px;"
            "border-radius:12px;font-size:0.8em;font-weight:600;'>"
            "REAL LLM REASONING (GEMINI)</span>",
            unsafe_allow_html=True,
        )
    elif val == DecisionSource.DETERMINISTIC_FALLBACK.value:
        suffix = f" · {fallback_reason}" if fallback_reason else ""
        st.markdown(
            f"<span style='background:#b45309;color:white;padding:3px 9px;"
            f"border-radius:12px;font-size:0.8em;font-weight:600;'>"
            f"DETERMINISTIC FALLBACK (NOT LLM){suffix}</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<span style='background:#475569;color:white;padding:3px 9px;"
            f"border-radius:12px;font-size:0.8em;font-weight:600;'>"
            f"SYSTEM ({val.upper()})</span>",
            unsafe_allow_html=True,
        )


def render_validation_badge(approved: bool) -> None:
    if approved:
        st.markdown(
            "<span style='background:#15803d;color:white;padding:3px 9px;"
            "border-radius:12px;font-size:0.8em;font-weight:600;'>"
            "RULE VALIDATOR: APPROVED</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<span style='background:#b91c1c;color:white;padding:3px 9px;"
            "border-radius:12px;font-size:0.8em;font-weight:600;'>"
            "RULE VALIDATOR: REJECTED</span>",
            unsafe_allow_html=True,
        )


def render_status_badge(status: ExperimentStatus | str | None) -> None:
    val = status.value if isinstance(status, ExperimentStatus) else str(status or "N/A")
    colors = {
        "accepted": "#15803d",
        "rejected": "#64748b",
        "invalid": "#b91c1c",
        "failed": "#991b1b",
        "skipped": "#475569",
    }
    bg = colors.get(val.lower(), "#475569")
    st.markdown(
        f"<span style='background:{bg};color:white;padding:3px 9px;"
        f"border-radius:12px;font-size:0.8em;font-weight:600;'>"
        f"{val.upper()}</span>",
        unsafe_allow_html=True,
    )


def build_cv_progression_chart(experiments: list[ExperimentResult]) -> go.Figure:
    """Line chart of Train vs CV score across experiment iterations."""
    iters = [e.iteration for e in experiments]
    cv_scores = [e.cv_score for e in experiments]
    train_scores = [e.train_score for e in experiments]
    labels = [f"Iter {e.iteration}: {e.model_name} ({e.action.value})" for e in experiments]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=cv_scores,
            error_y=dict(type="data", array=[e.cv_std for e in experiments], visible=True),
            mode="lines+markers",
            name="CV Score (± std)",
            text=labels,
            line=dict(width=3, color="#0f766e"),
            marker=dict(size=9),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=train_scores,
            mode="lines+markers",
            name="Train Score",
            text=labels,
            line=dict(width=2, dash="dash", color="#64748b"),
            marker=dict(size=7),
        )
    )
    fig.update_layout(
        title="Experiment Trajectory: Train vs Cross-Validation Score",
        xaxis_title="Iteration",
        yaxis_title=experiments[0].primary_metric_name if experiments else "Score",
        template="plotly_white",
        hovermode="x unified",
        height=380,
    )
    return fig


def build_confusion_matrix_chart(matrix: list[list[int]], labels: list[str]) -> go.Figure:
    fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Teal",
        labels=dict(x="Predicted", y="Actual", color="Count"),
        title="Confusion Matrix (Untouched Final Test Set)",
    )
    fig.update_layout(height=360, template="plotly_white")
    return fig
