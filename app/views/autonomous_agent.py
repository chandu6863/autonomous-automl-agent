"""Page 3: Autonomous Agent Execution Console."""

from __future__ import annotations

import streamlit as st

from app.components import (
    render_source_badge,
    render_status_badge,
    render_validation_badge,
)
from app.ui_state import get_memory, get_provider_status_text, get_settings, init_app_state
from automl_agent.controller import AgentController
from automl_agent.schemas import ExperimentBudget

init_app_state()
settings = get_settings()
mem = get_memory()

st.title("Autonomous Agent Console")
st.caption(
    "Runs the closed-loop cycle live: PERCEIVE → BASELINE → REASON → PLAN → VALIDATE → ACT → OBSERVE → REMEMBER → REPEAT. "
    "No fabricated thoughts or simulated progress."
)

df = st.session_state.get("active_df")
target_col = st.session_state.get("target_column")
profile = st.session_state.get("dataset_profile")

if df is None or target_col is None:
    st.warning("Load and profile a dataset on the **Dataset Analysis** page first.")
    st.stop()

llm_ok, provider_label = get_provider_status_text()
if llm_ok:
    st.success(f"Reasoning Engine: **Real LLM ({provider_label})**")
else:
    st.info(
        "Reasoning Engine: **Transparent Deterministic Fallback** (no `GEMINI_API_KEY` set). "
        "Every decision will be explicitly tagged as fallback, never as LLM output."
    )

with st.expander("Agent Budget & Experimental Controls", expanded=True):
    c1, c2, c3, c4 = st.columns(4)
    max_exps = c1.number_input("Max Experiments", min_value=2, max_value=30, value=6)
    max_fits = c2.number_input("Max Model Fits", min_value=10, max_value=300, value=60, step=5)
    max_wall = c3.number_input("Max Wall-Clock (s)", min_value=15, max_value=600, value=180, step=15)
    cv_folds = c4.number_input("CV Folds", min_value=2, max_value=10, value=5)

    c5, c6, c7 = st.columns(3)
    seed = c5.number_input("Random Seed", min_value=0, max_value=99999, value=42)
    min_delta = c6.number_input("Min Improvement Delta", min_value=0.0, max_value=0.1, value=0.002, format="%.4f")
    force_fallback = c7.checkbox("Force Deterministic Fallback", value=not llm_ok)

col_btn1, col_btn2 = st.columns([1, 1])
start_clicked = col_btn1.button("Start Autonomous Agent", type="primary", width="stretch")
stop_clicked = col_btn2.button("Request Stop", width="stretch")

if stop_clicked:
    ctrl = st.session_state.get("agent_controller")
    if ctrl is not None:
        ctrl.request_stop()
        st.warning("Stop signal sent to agent controller.")
    else:
        st.info("No active running agent instance to stop.")

phase_box = st.empty()
live_container = st.container()

if start_clicked:
    run_settings = settings.model_copy(
        update={"llm_provider": "fallback" if force_fallback else settings.llm_provider}
    )
    controller = AgentController(
        settings=run_settings,
        memory=mem,
        random_seed=int(seed),
    )
    st.session_state["agent_controller"] = controller
    events: list[tuple[str, dict]] = []
    st.session_state["live_events"] = events

    def on_step(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))
        if event_type == "phase":
            phase_box.info(
                f"**Current Agent Phase:** `{payload.get('phase')}`"
                + (f" (Iteration {payload['iteration']})" if "iteration" in payload else "")
            )
        elif event_type == "plan":
            plan = payload["plan"]
            with live_container.expander(
                f"Iter {plan.iteration} · Proposed Plan: {plan.action.value} → {plan.model_name or 'STOP'}",
                expanded=True,
            ):
                render_source_badge(plan.decision_source, plan.fallback_reason)
                st.write(f"**Analysis:** {plan.analysis_summary}")
                st.write(f"**Objective:** {plan.objective}")
                st.write(f"**Reason:** {plan.reason}")
                st.write(f"**Expected Benefit:** {plan.expected_benefit}")
                st.write(f"**Estimated Cost:** `{plan.estimated_cost_fits}` fits | **Preproc:** `{plan.preprocessing_strategy.value}` | **Imbalance:** `{plan.imbalance_strategy.value}`")
        elif event_type == "validation":
            val = payload["validation"]
            with live_container.container():
                render_validation_badge(val.approved)
                if not val.approved:
                    for r in val.rejection_reasons:
                        st.error(r)
        elif event_type == "experiment":
            exp = payload["experiment"]
            obs = payload["observation"]
            with live_container.container():
                col_s1, col_s2, col_s3, col_s4 = st.columns([2, 1, 1, 1])
                col_s1.write(
                    f"**Executed Iter {exp.iteration}:** `{exp.model_name}` via `{exp.tool_used}` "
                    f"({exp.n_model_fits} fits, {exp.execution_time_seconds:.2f}s)"
                )
                col_s2.metric("CV Score", f"{exp.cv_score:.4f}", delta=f"{obs.delta_vs_best:+.4f}")
                col_s3.metric("Train Score", f"{exp.train_score:.4f}")
                with col_s4:
                    render_status_badge(exp.status)
                st.caption(obs.acceptance_reason)
                for h in obs.hypotheses:
                    st.caption(f"• {h.statement}")
                st.divider()

    budget = ExperimentBudget(
        max_experiments=int(max_exps),
        max_model_fits=int(max_fits),
        max_wall_clock_seconds=float(max_wall),
        min_improvement_delta=float(min_delta),
    )

    with st.spinner("Autonomous agent executing closed-loop experiments..."):
        summary = controller.run(
            df=df,
            target_column=target_col,
            dataset_name=st.session_state.get("dataset_name") or "uploaded_dataset",
            budget=budget,
            task_override=profile.task_type if profile else None,
            primary_metric=profile.primary_metric if profile else None,
            n_splits=int(cv_folds),
            step_callback=on_step,
        )

    st.session_state["active_session_id"] = summary.session_id
    st.session_state["last_summary"] = summary
    st.session_state["agent_controller"] = None
    phase_box.success(f"**Finished ({summary.phase.value}):** {summary.stop_reason}")
    st.balloons()
    st.json(
        {
            "session_id": summary.session_id,
            "best_model": summary.best_model_name,
            "baseline_cv": summary.baseline_cv_score,
            "best_cv": summary.best_cv_score,
            "improvement": summary.validation_improvement,
            "real_llm_calls": summary.n_llm_calls,
            "fallback_calls": summary.n_fallback_calls,
            "total_model_fits": summary.n_model_fits_used,
            "final_test_score": (
                summary.final_test_evaluation.primary_metric_score
                if summary.final_test_evaluation
                else None
            ),
        }
    )
elif st.session_state.get("last_summary") is not None:
    s = st.session_state["last_summary"]
    st.success(
        f"Latest completed session: `{s.session_id}` | Best model: `{s.best_model_name}` | "
        f"CV: `{s.best_cv_score:.4f}` | Real LLM calls: `{s.n_llm_calls}` | Fallback calls: `{s.n_fallback_calls}`"
    )
