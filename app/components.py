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
GEMINI_LOGO_PATH = Path(__file__).resolve().parent / "assets" / "gemini_logo.png"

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


def get_gemini_logo_data_uri() -> str:
    if GEMINI_LOGO_PATH.exists():
        return "data:image/png;base64," + base64.b64encode(GEMINI_LOGO_PATH.read_bytes()).decode("ascii")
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
        g_uri = get_gemini_logo_data_uri()
        if g_uri:
            return (
                '<span class="tag tag-llm" title="Powered by Google Gemini" '
                'style="display:inline-flex;align-items:center;padding:2px 6px;vertical-align:middle;">'
                f'<img src="{g_uri}" alt="Gemini" style="width:15px;height:15px;display:block;" /></span>'
            )
        return '<span class="tag tag-llm" title="Powered by Google Gemini">✦</span>'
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


def param_changes_html(
    changes: list[str],
    after_rejected: bool = False,
    triggered_after: str | None = None,
) -> str:
    """Render compact flat diff pills showing exact before->after adaptations."""
    if not changes and not after_rejected:
        return ""
    pills: list[str] = []
    if after_rejected and triggered_after:
        pills.append(f'<span class="tag tag-fallback">{html.escape(triggered_after)}</span>')
    for c in changes:
        pills.append(f'<span class="tag tag-system mono">{html.escape(c)}</span>')
    return f'<div class="ev-row">{"".join(pills)}</div>'


def optuna_trials_to_dataframe(trials: list[dict]):
    """Format recorded Optuna trials into a display-ready DataFrame."""
    import pandas as pd

    rows = []
    for t in trials:
        params = t.get("params") or {}
        p_str = ", ".join(
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in sorted(params.items())
        )
        rows.append(
            {
                "Trial": t.get("trial"),
                "CV Score": round(float(t.get("cv_score", 0.0)), 4),
                "Hyperparameters": p_str or "default",
                "Selected": "BEST" if t.get("is_best") else "",
            }
        )
    return pd.DataFrame(rows)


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


def _align_matrix_labels(
    matrix: list[list[int]], labels: list[str]
) -> tuple[list[list[int]], list[str]]:
    """Ensure confusion matrix dimensions match label length (guards legacy saved sessions)."""
    n_rows = len(matrix)
    n_cols = len(matrix[0]) if n_rows > 0 else 0
    n = min(n_rows, n_cols)
    if n == 0:
        return [], []
    aligned_matrix = [row[:n] for row in matrix[:n]]
    if len(labels) == n:
        aligned_labels = [str(l) for l in labels]
    elif len(labels) > n:
        aligned_labels = [str(l) for l in labels[:n]]
    else:
        aligned_labels = [str(l) for l in labels] + [
            f"class_{i}" for i in range(len(labels), n)
        ]
    return aligned_matrix, aligned_labels


def build_confusion_matrix_chart(matrix: list[list[int]], labels: list[str]) -> go.Figure:
    aligned_matrix, aligned_labels = _align_matrix_labels(matrix, labels)
    fig = px.imshow(
        aligned_matrix,
        x=[f"Pred: {l}" for l in aligned_labels],
        y=[f"True: {l}" for l in aligned_labels],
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


def _base_layout(fig: go.Figure, title: str, height: int = 340, **extra) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0f172a")),
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        height=height,
        margin=dict(l=40, r=20, t=54, b=36),
        **extra,
    )
    return fig


def build_overfit_gap_chart(experiments: list[ExperimentResult]) -> go.Figure:
    """Horizontal bar chart of Train − CV gap colored by overfitting risk threshold."""
    is_cls = experiments and experiments[0].primary_metric_name.startswith("f1")
    scale = 100.0 if is_cls else 1.0
    unit = "%" if is_cls else ""
    warn_thr = 5.0 if is_cls else 0.05
    high_thr = 10.0 if is_cls else 0.10

    labels = [f"#{e.iteration} · {friendly_model(e.model_name)}" for e in experiments]
    gaps = [round((e.train_score - e.cv_score) * scale, 2) for e in experiments]
    colors = [
        "#b91c1c" if g >= high_thr else "#b45309" if g >= warn_thr else "#0f766e"
        for g in gaps
    ]

    fig = go.Figure(
        go.Bar(
            x=gaps,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{g:+.2f}{unit}" for g in gaps],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Train − CV Gap: %{x:+.2f}" + unit + "<extra></extra>",
        )
    )
    fig.add_vline(x=warn_thr, line_dash="dash", line_color="#b45309", line_width=1.2)
    fig.add_vline(x=high_thr, line_dash="dash", line_color="#b91c1c", line_width=1.2)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title=f"Train − CV Gap ({unit or 'score'})")
    return _base_layout(fig, "Generalization Gap (Train − CV)", height=max(300, 44 * len(experiments) + 90))


def build_fold_boxplot_chart(experiments: list[ExperimentResult]) -> go.Figure:
    """Fold-by-fold CV score distribution showing model variance and stability."""
    is_cls = experiments and experiments[0].primary_metric_name.startswith("f1")
    scale = 100.0 if is_cls else 1.0
    unit = "%" if is_cls else ""

    fig = go.Figure()
    for e in experiments:
        if not e.fold_scores:
            continue
        color = "#15803d" if e.status == ExperimentStatus.ACCEPTED else "#475569"
        fig.add_trace(
            go.Box(
                y=[s * scale for s in e.fold_scores],
                name=f"#{e.iteration} {friendly_model(e.model_name)[:14]}",
                boxpoints="all",
                jitter=0.35,
                pointpos=0,
                marker=dict(size=6, color=color, opacity=0.85),
                line=dict(color=color, width=1.6),
                fillcolor="rgba(15,118,110,0.08)" if e.status == ExperimentStatus.ACCEPTED else "rgba(100,116,139,0.08)",
                hovertemplate="<b>%{fullData.name}</b><br>Fold score: %{y:.2f}" + unit + "<extra></extra>",
            )
        )
    fig.update_yaxes(title=f"Fold Score ({unit or 'score'})")
    return _base_layout(fig, "CV Fold Score Spread (Stability)", height=350, showlegend=False)


def build_budget_curve_chart(experiments: list[ExperimentResult]) -> go.Figure:
    """Cumulative model fits consumed vs. best CV score achieved."""
    is_cls = experiments and experiments[0].primary_metric_name.startswith("f1")
    scale = 100.0 if is_cls else 1.0
    unit = "%" if is_cls else ""

    cum_fits: list[int] = []
    best_so_far: list[float] = []
    actual_cv: list[float] = []
    labels: list[str] = []
    total = 0
    running = None
    for e in experiments:
        total += e.n_model_fits
        val = e.cv_score * scale
        running = val if running is None else max(running, val)
        cum_fits.append(total)
        best_so_far.append(running)
        actual_cv.append(val)
        labels.append(f"#{e.iteration} · {friendly_model(e.model_name)}")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cum_fits,
            y=best_so_far,
            mode="lines+markers",
            name="Best CV So Far",
            line=dict(width=2.8, color="#0f766e", shape="hv"),
            fill="tozeroy",
            fillcolor="rgba(15,118,110,0.08)",
            text=labels,
            hovertemplate="<b>%{text}</b><br>Total fits: %{x}<br>Best CV: %{y:.2f}" + unit + "<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cum_fits,
            y=actual_cv,
            mode="markers",
            name="Attempt CV",
            marker=dict(size=8, color="#334155"),
            text=labels,
            hovertemplate="<b>%{text}</b><br>Fits: %{x}<br>CV: %{y:.2f}" + unit + "<extra></extra>",
        )
    )
    y_min = max(0.0, min(actual_cv) - (3.0 if is_cls else 0.05))
    y_max = min(101.0, max(best_so_far) + (1.5 if is_cls else 0.03)) if is_cls else max(best_so_far) + 0.05
    fig.update_yaxes(title=f"Score ({unit or 'score'})", range=[y_min, y_max])
    fig.update_xaxes(title="Cumulative Model Fits")
    return _base_layout(
        fig,
        "Compute Efficiency Curve (Fits vs. Best Score)",
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )


def build_model_family_chart(experiments: list[ExperimentResult]) -> go.Figure:
    """Compare best and mean CV score per model family."""
    is_cls = experiments and experiments[0].primary_metric_name.startswith("f1")
    scale = 100.0 if is_cls else 1.0
    unit = "%" if is_cls else ""

    grouped: dict[str, list[float]] = {}
    for e in experiments:
        grouped.setdefault(friendly_model(e.model_name), []).append(e.cv_score * scale)

    names = sorted(grouped.keys(), key=lambda n: max(grouped[n]))
    bests = [max(grouped[n]) for n in names]
    means = [sum(grouped[n]) / len(grouped[n]) for n in names]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Mean CV",
            y=names,
            x=means,
            orientation="h",
            marker_color="#94a3b8",
            text=[f"{v:.2f}{unit}" for v in means],
            textposition="inside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Best CV",
            y=names,
            x=bests,
            orientation="h",
            marker_color="#0f766e",
            text=[f"{v:.2f}{unit}" for v in bests],
            textposition="outside",
        )
    )
    fig.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    x_min = max(0.0, min(means) - (5.0 if is_cls else 0.1))
    x_max = min(104.0, max(bests) + (3.0 if is_cls else 0.05)) if is_cls else max(bests) + 0.1
    fig.update_xaxes(title=f"CV Score ({unit or 'score'})", range=[x_min, x_max])
    return _base_layout(fig, "Model Family Comparison (Mean vs. Best)", height=340)


def build_test_vs_cv_chart(
    baseline_cv: float | None,
    best_cv: float | None,
    test_score: float | None,
    task_type_value: str,
) -> go.Figure:
    """Side-by-side Baseline CV vs. Selected CV vs. Untouched Final Test score."""
    is_cls = task_type_value == "classification"
    scale = 100.0 if is_cls else 1.0
    unit = "%" if is_cls else ""

    labels, values, colors = [], [], []
    if baseline_cv is not None:
        labels.append("Baseline CV")
        values.append(baseline_cv * scale)
        colors.append("#64748b")
    if best_cv is not None:
        labels.append("Selected Model CV")
        values.append(best_cv * scale)
        colors.append("#0f766e")
    if test_score is not None:
        labels.append("Untouched Test")
        values.append(test_score * scale)
        colors.append("#0f172a")

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f"{v:.2f}{unit}" for v in values],
            textposition="outside",
            width=0.52,
        )
    )
    if values:
        y_min = max(0.0, min(values) - (6.0 if is_cls else 0.1))
        y_max = min(104.0, max(values) + (3.0 if is_cls else 0.08)) if is_cls else max(values) + 0.1
        fig.update_yaxes(title=f"Score ({unit or 'score'})", range=[y_min, y_max])
    return _base_layout(fig, "Generalization Check: Baseline → Best CV → Final Test", height=320)


def build_classification_metrics_chart(final_eval) -> go.Figure:
    """Horizontal bar profile of all final test classification metrics."""
    labels = ["Weighted F1", "Macro F1", "Macro Recall", "Macro Precision", "Accuracy"]
    vals = [
        (final_eval.f1_weighted or 0.0) * 100.0,
        (final_eval.f1_macro or 0.0) * 100.0,
        (final_eval.recall or 0.0) * 100.0,
        (final_eval.precision or 0.0) * 100.0,
        (final_eval.accuracy or 0.0) * 100.0,
    ]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=["#0f766e", "#0d9488", "#0284c7", "#334155", "#0f172a"],
            text=[f"{v:.2f}%" for v in vals],
            textposition="outside",
        )
    )
    fig.update_xaxes(range=[0, 108], title="Score (%)")
    return _base_layout(fig, "Final Test Metric Profile", height=320)


def build_per_class_metrics_chart(matrix: list[list[int]], labels: list[str]) -> go.Figure:
    """Per-class Precision, Recall, and F1 derived from the confusion matrix."""
    matrix, labels = _align_matrix_labels(matrix, labels)
    n = len(labels)
    prec_list, rec_list, f1_list = [], [], []
    for i in range(n):
        tp = float(matrix[i][i])
        fp = float(sum(matrix[r][i] for r in range(n) if r != i))
        fn = float(sum(matrix[i][c] for c in range(n) if c != i))
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        prec_list.append(prec)
        rec_list.append(rec)
        f1_list.append(f1)

    fig = go.Figure()
    for name, vals, color in (
        ("Precision", prec_list, "#334155"),
        ("Recall", rec_list, "#0284c7"),
        ("F1", f1_list, "#0f766e"),
    ):
        fig.add_trace(
            go.Bar(
                name=name,
                x=[f"Class {l}" for l in labels],
                y=vals,
                marker_color=color,
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
            )
        )
    fig.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    fig.update_yaxes(range=[0, 112], title="Score (%)")
    return _base_layout(fig, "Per-Class Performance Breakdown", height=320)


def build_single_fold_chart(exp: ExperimentResult) -> go.Figure:
    """Bar chart of each individual CV fold score for the winning model."""
    is_cls = exp.primary_metric_name.startswith("f1")
    scale = 100.0 if is_cls else 1.0
    unit = "%" if is_cls else ""
    folds = [f"Fold {i + 1}" for i in range(len(exp.fold_scores))]
    vals = [s * scale for s in exp.fold_scores]
    mean_v = exp.cv_score * scale

    fig = go.Figure(
        go.Bar(
            x=folds,
            y=vals,
            marker_color="#0f766e",
            text=[f"{v:.2f}{unit}" for v in vals],
            textposition="outside",
        )
    )
    fig.add_hline(
        y=mean_v,
        line_dash="dash",
        line_color="#0f172a",
        line_width=1.6,
        annotation_text=f"Mean {mean_v:.2f}{unit}",
        annotation_position="top right",
    )
    if vals:
        y_min = max(0.0, min(vals) - (6.0 if is_cls else 0.1))
        y_max = min(104.0, max(vals) + (3.0 if is_cls else 0.08)) if is_cls else max(vals) + 0.1
        fig.update_yaxes(range=[y_min, y_max], title=f"Score ({unit or 'score'})")
    return _base_layout(fig, "Winning Model Fold Consistency", height=320)


def build_benchmark_delta_chart(df_sum) -> go.Figure:
    """Diverging bar chart showing Test & CV F1 delta (percentage points) vs. Baseline ML."""
    rows = []
    for ds_name, grp in df_sum.groupby("dataset", sort=False):
        base_rows = grp[grp["method"].str.contains("Baseline", case=False)]
        if base_rows.empty:
            continue
        base_cv = float(base_rows["best_cv_f1_mean"].iloc[0]) * 100.0
        base_test = float(base_rows["test_f1_mean"].iloc[0]) * 100.0
        for _, r in grp.iterrows():
            if "Baseline" in str(r["method"]):
                continue
            rows.append(
                {
                    "Dataset": str(ds_name),
                    "Method": str(r["method"]),
                    "CV Δ (pp)": round(float(r["best_cv_f1_mean"]) * 100.0 - base_cv, 2),
                    "Test Δ (pp)": round(float(r["test_f1_mean"]) * 100.0 - base_test, 2),
                }
            )
    if not rows:
        return go.Figure()

    import pandas as pd

    d = pd.DataFrame(rows)
    fig = go.Figure()
    for method, color in (("Optuna-Only", "#0284c7"),):
        sub = d[d["Method"] == method]
        if not sub.empty:
            fig.add_trace(go.Bar(name=f"{method} · CV Δ", x=sub["Dataset"], y=sub["CV Δ (pp)"], marker_color="#7dd3fc", text=[f"{v:+.2f}" for v in sub["CV Δ (pp)"]], textposition="outside"))
            fig.add_trace(go.Bar(name=f"{method} · Test Δ", x=sub["Dataset"], y=sub["Test Δ (pp)"], marker_color=color, text=[f"{v:+.2f}" for v in sub["Test Δ (pp)"]], textposition="outside"))
    agent_sub = d[d["Method"].str.contains("Agent", case=False)]
    if not agent_sub.empty:
        label = str(agent_sub["Method"].iloc[0])
        fig.add_trace(go.Bar(name=f"{label} · CV Δ", x=agent_sub["Dataset"], y=agent_sub["CV Δ (pp)"], marker_color="#5eead4", text=[f"{v:+.2f}" for v in agent_sub["CV Δ (pp)"]], textposition="outside"))
        fig.add_trace(go.Bar(name=f"{label} · Test Δ", x=agent_sub["Dataset"], y=agent_sub["Test Δ (pp)"], marker_color="#0f766e", text=[f"{v:+.2f}" for v in agent_sub["Test Δ (pp)"]], textposition="outside"))

    fig.add_hline(y=0, line_color="#0f172a", line_width=1.2)
    fig.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    fig.update_yaxes(title="Macro-F1 Δ vs. Baseline (pp)")
    return _base_layout(fig, "Improvement vs. Baseline ML (Percentage Points)", height=360)


def build_benchmark_efficiency_chart(df_runs) -> go.Figure:
    """Efficiency frontier scatter: wall-clock runtime vs. Test Macro-F1 (size = fits)."""
    fig = px.scatter(
        df_runs,
        x="total_runtime_seconds",
        y="Test (%)",
        size="n_model_fits",
        color="method",
        symbol="dataset",
        hover_data=["seed", "best_model", "n_model_fits", "n_llm_calls", "n_fallback_calls"],
        color_discrete_sequence=["#64748b", "#0284c7", "#0f766e"],
        labels={"total_runtime_seconds": "Runtime (s)", "Test (%)": "Final Test Macro-F1 (%)"},
    )
    return _base_layout(
        fig,
        "Efficiency Frontier: Runtime vs. Final Test F1 (Bubble = Model Fits)",
        height=370,
        legend=dict(orientation="h", yanchor="bottom", y=-0.30, xanchor="center", x=0.5),
    )
