"""Reusable flat, restrained UI components and Plotly chart builders."""

from __future__ import annotations

import base64
import html
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.explainer import (
    friendly_action,
    friendly_fallback_reason,
    friendly_model,
)
from automl_agent.schemas import (
    DecisionSource,
    ExperimentResult,
    ExperimentStatus,
)

LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logo.png"

PIPELINE_STAGES: list[tuple[str, str]] = [
    ("PERCEIVE", "Perceive"),
    ("BASELINE", "Baseline"),
    ("REASON", "Reason"),
    ("PLAN", "Plan"),
    ("VALIDATE", "Validate"),
    ("ACT", "Execute"),
    ("OBSERVE", "Observe"),
    ("REMEMBER", "Remember"),
    ("FINAL_EVALUATION", "Final Test"),
    ("COMPLETED", "Done"),
]
_STAGE_INDEX = {key: i for i, (key, _) in enumerate(PIPELINE_STAGES)}


def get_logo_data_uri() -> str:
    if LOGO_PATH.exists():
        return "data:image/png;base64," + base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return ""


def render_page_header(title: str, subtitle: str = "") -> None:
    sub_html = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f'<div class="pg-head"><h1>{html.escape(title)}</h1>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_note(body_html: str, warning: bool = False) -> None:
    cls = "note-bar warn" if warning else "note-bar"
    st.markdown(f'<div class="{cls}">{body_html}</div>', unsafe_allow_html=True)


def render_metric_card(
    label: str,
    value: str,
    subtitle: str = "",
    delta_text: str | None = None,
    delta_positive: bool = True,
) -> None:
    d_html = ""
    if delta_text:
        dcls = "pos" if delta_positive else "neg"
        d_html = f'<div class="metric-delta {dcls}">{html.escape(delta_text)}</div>'
    s_html = f'<div class="metric-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-lbl">{html.escape(label)}</div>
          <div class="metric-val">{html.escape(value)}</div>
          {d_html}
          {s_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_bar(active_phase: str, iteration: int = 0) -> None:
    phase_key = "COMPLETED" if active_phase in ("COMPLETED", "STOPPED", "REPORT") else active_phase
    active_idx = _STAGE_INDEX.get(phase_key, -1)
    parts: list[str] = []
    for idx, (_, label) in enumerate(PIPELINE_STAGES):
        if phase_key == "COMPLETED" or idx < active_idx:
            cls = "pipe-item done"
        elif idx == active_idx:
            cls = "pipe-item active"
        else:
            cls = "pipe-item"
        parts.append(f'<span class="{cls}">{html.escape(label)}</span>')
        if idx < len(PIPELINE_STAGES) - 1:
            parts.append('<span class="pipe-sep">/</span>')
    suffix = f" · Iteration {iteration}" if iteration > 0 and phase_key not in ("COMPLETED", "IDLE") else ""
    st.markdown(
        f"""
        <div class="pipe-bar">
          <div class="pipe-meta">Agent Loop{html.escape(suffix)}</div>
          <div class="pipe-steps">{''.join(parts)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def source_tag_html(source: DecisionSource | str, fallback_reason: str | None = None) -> str:
    val = source.value if isinstance(source, DecisionSource) else str(source)
    if val == DecisionSource.LLM_GEMINI.value:
        return '<span class="tag tag-llm">Gemini LLM</span>'
    if val == DecisionSource.DETERMINISTIC_FALLBACK.value:
        nice = friendly_fallback_reason(fallback_reason)
        extra = f" ({html.escape(nice)})" if nice else ""
        return f'<span class="tag tag-fallback">Fallback{extra}</span>'
    return '<span class="tag tag-system">Baseline</span>'


def validation_tag_html(approved: bool) -> str:
    if approved:
        return '<span class="tag tag-ok">Validated</span>'
    return '<span class="tag tag-bad">Blocked</span>'


def status_tag_html(status: ExperimentStatus | str | None) -> str:
    val = status.value if isinstance(status, ExperimentStatus) else str(status or "n/a").lower()
    if val == "accepted":
        return '<span class="tag tag-ok">Accepted</span>'
    if val == "rejected":
        return '<span class="tag tag-muted">Rejected</span>'
    if val in ("invalid", "failed"):
        return f'<span class="tag tag-bad">{html.escape(val.title())}</span>'
    return f'<span class="tag tag-muted">{html.escape(val.title())}</span>'


def build_cv_progression_chart(
    experiments: list[ExperimentResult],
    title: str = "Cross-Validation vs. Training Score",
) -> go.Figure:
    is_cls = experiments and experiments[0].primary_metric_name.startswith("f1")
    scale = 100.0 if is_cls else 1.0
    unit = "%" if is_cls else ""

    iters = [f"#{e.iteration}" for e in experiments]
    cv_vals = [e.cv_score * scale for e in experiments]
    cv_stds = [e.cv_std * scale for e in experiments]
    tr_vals = [e.train_score * scale for e in experiments]
    running = None
    best_line = []
    for v in cv_vals:
        running = v if running is None else max(running, v)
        best_line.append(running)

    hover_text = [
        f"<b>{friendly_model(e.model_name)}</b><br>"
        f"{friendly_action(e.action)}<br>"
        f"CV: {e.cv_score * scale:.2f}{unit} (±{e.cv_std * scale:.2f})<br>"
        f"Train: {e.train_score * scale:.2f}{unit}<br>"
        f"Status: {e.status.value.title()}"
        for e in experiments
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=best_line,
            mode="lines",
            name="Best CV",
            line=dict(width=1.5, color="#0f172a", dash="dot"),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=cv_vals,
            error_y=dict(type="data", array=cv_stds, visible=True, color="#0f766e", thickness=1.2),
            mode="lines+markers",
            name="CV Score",
            text=hover_text,
            hovertemplate="%{text}<extra></extra>",
            line=dict(width=2.5, color="#0f766e"),
            marker=dict(
                size=9,
                color=[
                    "#15803d" if e.status == ExperimentStatus.ACCEPTED else "#94a3b8"
                    for e in experiments
                ],
                line=dict(width=1.5, color="#ffffff"),
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=tr_vals,
            mode="lines+markers",
            name="Train Score",
            line=dict(width=1.5, dash="dash", color="#94a3b8"),
            marker=dict(size=6, color="#94a3b8"),
            hovertemplate="Train: %{y:.2f}" + unit + "<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0f172a")),
        xaxis_title="Iteration",
        yaxis_title=(
            f"{experiments[0].primary_metric_name} (%)"
            if is_cls
            else (experiments[0].primary_metric_name if experiments else "Score")
        ),
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=16, t=58, b=36),
        height=360,
    )
    return fig


def build_confusion_matrix_chart(matrix: list[list[int]], labels: list[str]) -> go.Figure:
    fig = px.imshow(
        matrix,
        x=[f"Pred: {l}" for l in labels],
        y=[f"True: {l}" for l in labels],
        text_auto=True,
        color_continuous_scale=[[0.0, "#f8fafc"], [0.5, "#14b8a6"], [1.0, "#0f172a"]],
        labels=dict(color="Count"),
        title="Confusion Matrix (Test Split)",
    )
    fig.update_layout(
        height=350,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=30, r=16, t=48, b=28),
    )
    return fig
