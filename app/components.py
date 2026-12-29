"""Reusable visual UI components and Plotly chart builders for the polished dashboard."""

from __future__ import annotations

import html

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.explainer import (
    friendly_action,
    friendly_fallback_reason,
    friendly_model,
    friendly_source_label,
)
from automl_agent.schemas import (
    DecisionSource,
    ExperimentResult,
    ExperimentStatus,
    TaskType,
)

PIPELINE_STAGES: list[tuple[str, str]] = [
    ("PERCEIVE", "1. Data Scan"),
    ("BASELINE", "2. First Try"),
    ("REASON", "3. Think"),
    ("PLAN", "4. Plan"),
    ("VALIDATE", "5. Safety Check"),
    ("ACT", "6. Train Model"),
    ("OBSERVE", "7. Check Score"),
    ("REMEMBER", "8. Save"),
    ("FINAL_EVALUATION", "9. Final Exam"),
    ("COMPLETED", "Done"),
]
_STAGE_INDEX = {key: i for i, (key, _) in enumerate(PIPELINE_STAGES)}


def render_hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
          <span class="eyebrow">{html.escape(eyebrow)}</span>
          <h1>{html.escape(title)}</h1>
          <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-header">
          <h1>{html.escape(title)}</h1>
          <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_guide_box(html_body: str, warning: bool = False) -> None:
    cls = "warn-box" if warning else "guide-box"
    st.markdown(f'<div class="{cls}">{html_body}</div>', unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    delta_text: str | None = None,
    delta_positive: bool = True,
) -> None:
    delta_html = ""
    if delta_text:
        dcls = "kpi-delta-pos" if delta_positive else "kpi-delta-neg"
        delta_html = f'<div class="{dcls}">{html.escape(delta_text)}</div>'
    sub_html = f'<div class="kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{html.escape(label)}</div>
          <div class="kpi-value">{html.escape(value)}</div>
          {delta_html}
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_stepper(active_phase: str, iteration: int = 0) -> None:
    """Render an animated horizontal live pipeline tracker."""
    phase_key = "COMPLETED" if active_phase in ("COMPLETED", "STOPPED", "REPORT") else active_phase
    active_idx = _STAGE_INDEX.get(phase_key, -1)

    pills: list[str] = []
    for idx, (key, label) in enumerate(PIPELINE_STAGES):
        if phase_key == "COMPLETED":
            cls = "stage-pill done"
            icon = "✓"
        elif idx < active_idx:
            cls = "stage-pill done"
            icon = "✓"
        elif idx == active_idx:
            cls = "stage-pill active"
            icon = "●"
        else:
            cls = "stage-pill"
            icon = "○"
        pills.append(f'<span class="{cls}">{icon} {html.escape(label)}</span>')
        if idx < len(PIPELINE_STAGES) - 1:
            pills.append('<span class="stage-arrow">›</span>')

    iter_note = f" — Iteration {iteration}" if iteration > 0 and phase_key not in ("COMPLETED", "IDLE") else ""
    st.markdown(
        f"""
        <div class="pipeline-wrap">
          <div class="pipeline-title">Live Agent Workflow{html.escape(iter_note)}</div>
          <div class="pipeline-row">{''.join(pills)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def source_badge_html(source: DecisionSource | str, fallback_reason: str | None = None) -> str:
    label, _ = friendly_source_label(source)
    val = source.value if isinstance(source, DecisionSource) else str(source)
    if val == DecisionSource.LLM_GEMINI.value:
        return f'<span class="pill pill-llm">✨ {html.escape(label)}</span>'
    if val == DecisionSource.DETERMINISTIC_FALLBACK.value:
        nice = friendly_fallback_reason(fallback_reason)
        extra = f" · {html.escape(nice)}" if nice else ""
        return f'<span class="pill pill-fallback">⚙ {html.escape(label)}{extra}</span>'
    return f'<span class="pill pill-system">● {html.escape(label)}</span>'


def validation_badge_html(approved: bool) -> str:
    if approved:
        return '<span class="pill pill-ok">✓ Safety Check Passed</span>'
    return '<span class="pill pill-bad">✕ Blocked by Safety Rules</span>'


def status_badge_html(status: ExperimentStatus | str | None) -> str:
    val = status.value if isinstance(status, ExperimentStatus) else str(status or "N/A").lower()
    if val == "accepted":
        return '<span class="pill pill-ok">★ Kept as Best</span>'
    if val == "rejected":
        return '<span class="pill pill-muted">Not Kept</span>'
    if val == "invalid":
        return '<span class="pill pill-bad">Blocked</span>'
    if val == "failed":
        return '<span class="pill pill-bad">Error</span>'
    return f'<span class="pill pill-muted">{html.escape(val.title())}</span>'


def render_source_badge(source: DecisionSource | str, fallback_reason: str | None = None) -> None:
    st.markdown(source_badge_html(source, fallback_reason), unsafe_allow_html=True)


def render_validation_badge(approved: bool) -> None:
    st.markdown(validation_badge_html(approved), unsafe_allow_html=True)


def render_status_badge(status: ExperimentStatus | str | None) -> None:
    st.markdown(status_badge_html(status), unsafe_allow_html=True)


def build_cv_progression_chart(
    experiments: list[ExperimentResult],
    title: str = "Is the Agent Improving? Practice Score vs. Study Score",
) -> go.Figure:
    """Clean, readable Plotly chart comparing CV (practice test) vs Train (study) scores."""
    is_cls = experiments and experiments[0].primary_metric_name.startswith("f1")
    scale = 100.0 if is_cls else 1.0
    unit = "%" if is_cls else ""

    iters = [f"Try {e.iteration}" for e in experiments]
    cv_vals = [e.cv_score * scale for e in experiments]
    cv_stds = [e.cv_std * scale for e in experiments]
    tr_vals = [e.train_score * scale for e in experiments]
    best_so_far = []
    running = None
    for v in cv_vals:
        running = v if running is None else max(running, v)
        best_so_far.append(running)

    hover_text = [
        f"<b>{friendly_model(e.model_name)}</b><br>"
        f"Move: {friendly_action(e.action)}<br>"
        f"Practice (CV): {e.cv_score*scale:.2f}{unit} (±{e.cv_std*scale:.2f})<br>"
        f"Study (Train): {e.train_score*scale:.2f}{unit}<br>"
        f"Result: {'Kept as Best' if e.status == ExperimentStatus.ACCEPTED else 'Not Kept'}"
        for e in experiments
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=best_so_far,
            mode="lines",
            name="Best Score So Far",
            line=dict(width=2.5, color="#2563eb", dash="dot"),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=cv_vals,
            error_y=dict(type="data", array=cv_stds, visible=True, color="#0d9488", thickness=1.5),
            mode="lines+markers",
            name="Practice Test Score (CV)",
            text=hover_text,
            hovertemplate="%{text}<extra></extra>",
            line=dict(width=3.5, color="#0d9488"),
            marker=dict(
                size=11,
                color=[
                    "#16a34a" if e.status == ExperimentStatus.ACCEPTED else "#94a3b8"
                    for e in experiments
                ],
                line=dict(width=2, color="#ffffff"),
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=tr_vals,
            mode="lines+markers",
            name="Study Score (Training)",
            line=dict(width=2, dash="dash", color="#94a3b8"),
            marker=dict(size=7, color="#94a3b8"),
            hovertemplate="Study (Train): %{y:.2f}" + unit + "<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0f172a")),
        xaxis_title="Experiment Attempt",
        yaxis_title=(
            f"Score ({experiments[0].primary_metric_name} %)"
            if is_cls
            else (experiments[0].primary_metric_name if experiments else "Score")
        ),
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=65, b=40),
        height=390,
    )
    return fig


def build_confusion_matrix_chart(matrix: list[list[int]], labels: list[str]) -> go.Figure:
    fig = px.imshow(
        matrix,
        x=[f"Predicted: {l}" for l in labels],
        y=[f"Actual: {l}" for l in labels],
        text_auto=True,
        color_continuous_scale=[[0.0, "#f0fdfa"], [0.5, "#14b8a6"], [1.0, "#0f172a"]],
        labels=dict(color="Cases"),
        title="Correct Predictions (Diagonal) vs. Mistakes (Off-Diagonal)",
    )
    fig.update_layout(
        height=370,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=30, r=20, t=55, b=30),
    )
    return fig


def fmt_metric_value(val: float, task_type: TaskType | str) -> str:
    t = task_type.value if isinstance(task_type, TaskType) else str(task_type)
    return f"{val * 100:.2f}%" if t == TaskType.CLASSIFICATION.value else f"{val:.4f}"
