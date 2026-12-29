"""Page 3: Real-Time Autonomous Agent Live Command Center."""

from __future__ import annotations

import html
import time

import streamlit as st

from app.components import (
    build_cv_progression_chart,
    render_guide_box,
    render_kpi_card,
    render_page_header,
    render_pipeline_stepper,
    source_badge_html,
    status_badge_html,
    validation_badge_html,
)
from app.explainer import (
    IMBALANCE_LABELS,
    PREPROC_LABELS,
    format_score,
    friendly_action,
    friendly_action_desc,
    friendly_model,
    friendly_model_desc,
    friendly_phase,
    summarize_experiment_takeaway,
)
from app.ui_state import get_memory, get_provider_status_text, get_settings, init_app_state
from automl_agent.controller import AgentController
from automl_agent.schemas import ExperimentBudget, ExperimentResult

init_app_state()
settings = get_settings()
mem = get_memory()

render_page_header(
    "Step 2 · Watch the AI Agent Work Live",
    "Click Start below and watch every step happen in real time — from inspecting data, thinking of an idea, "
    "checking safety rules, training the model in Python, to comparing the score and deciding what to try next.",
)

df = st.session_state.get("active_df")
target_col = st.session_state.get("target_column")
profile = st.session_state.get("dataset_profile")

if df is None or target_col is None:
    render_guide_box(
        "<b>First load a dataset!</b> Head to <b>1. Upload & Scan Data</b> in the left sidebar and pick a sample or upload a CSV.",
        warning=True,
    )
    if st.button("📊  Go to Step 1: Upload & Scan Data", type="primary"):
        st.switch_page("views/dataset_analysis.py")
    st.stop()

llm_ok, provider_label = get_provider_status_text()
if llm_ok:
    render_guide_box(
        f"<b>AI Brain Ready:</b> Connected to live <b>{html.escape(provider_label)}</b>. "
        "Gemini proposes each next experiment; our Python safety rules check it before running."
    )
else:
    render_guide_box(
        "<b>Running in Transparent Backup Rules Mode:</b> No <code>GEMINI_API_KEY</code> is set in <code>.env</code> yet. "
        "The full autonomous loop still runs live, and every step is honestly labeled <b>Backup Rules (Not LLM)</b>.",
        warning=True,
    )

with st.expander("⚙️ Run Settings (Beginners can keep the defaults)", expanded=True):
    c1, c2, c3, c4 = st.columns(4)
    max_exps = c1.number_input("Max Models to Try", min_value=2, max_value=20, value=6, help="How many experiments the agent may run (including the starter baseline).")
    max_fits = c2.number_input("Max Training Budget", min_value=15, max_value=300, value=60, step=5, help="Total number of individual model fits allowed across all CV folds.")
    cv_folds = c3.number_input("Practice Folds (CV)", min_value=2, max_value=10, value=5, help="Splits the study data into rotating chunks for fairer scoring.")
    pace_s = c4.slider("Live Demo Speed (sec/step)", min_value=0.0, max_value=1.2, value=0.35, step=0.05, help="Tiny pause between REAL backend phases so your team can read each glowing step live. Set 0.0 for maximum speed.")

    with st.expander("Advanced Options"):
        a1, a2, a3 = st.columns(3)
        max_wall = a1.number_input("Time Limit (seconds)", min_value=20, max_value=600, value=180, step=15)
        seed = a2.number_input("Random Seed (reproducibility)", min_value=0, max_value=99999, value=42)
        force_fallback = a3.checkbox("Force Backup Rules Mode", value=not llm_ok)
        min_delta = st.number_input("Min Improvement to Replace Winner", min_value=0.0, max_value=0.1, value=0.002, format="%.4f")

btn1, btn2 = st.columns([2, 1])
start_clicked = btn1.button("🚀 Start Autonomous Agent", type="primary", width="stretch")
stop_clicked = btn2.button("⏹ Stop Safely", width="stretch")

if stop_clicked:
    ctrl = st.session_state.get("agent_controller")
    if ctrl is not None:
        ctrl.request_stop()
        st.warning("Stop signal sent — wrapping up safely.")
    else:
        st.info("No run is currently active.")

# Live placeholders
stepper_slot = st.empty()
now_slot = st.empty()
progress_slot = st.empty()
kpi_slot = st.empty()
chart_slot = st.empty()
feed_header_slot = st.empty()
feed_container = st.container()


def _render_live_kpis(exps: list[ExperimentResult], best_exp: ExperimentResult | None, task_type_val: str) -> None:
    base_score = exps[0].cv_score if exps else None
    best_score = best_exp.cv_score if best_exp else None
    delta = (best_score - base_score) if (best_score is not None and base_score is not None) else 0.0
    delta_txt = (
        f"{delta * 100:+.2f}% vs starter" if task_type_val == "classification" else f"{delta:+.4f} vs starter"
    )
    with kpi_slot.container():
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Current Best Model", friendly_model(best_exp.model_name) if best_exp else "—", "Chosen by practice score")
        with k2:
            render_kpi_card(
                "Best Practice Score",
                format_score(best_score, task_type_val),
                f"Started at {format_score(base_score, task_type_val)}" if base_score is not None else "Waiting for baseline",
                delta_text=delta_txt if len(exps) > 1 else None,
                delta_positive=delta >= 0,
            )
        with k3:
            fits_used = sum(e.n_model_fits for e in exps)
            render_kpi_card("Models Tested", f"{len(exps)} / {int(max_exps)}", f"{fits_used} total trainings used")
        with k4:
            kept = sum(1 for e in exps if e.status.value == "accepted")
            render_kpi_card("Improvements Kept", str(max(0, kept - 1)), "Times a new model beat the best")


if start_clicked:
    task_val = profile.task_type.value if profile else "classification"
    run_settings = settings.model_copy(
        update={"llm_provider": "fallback" if force_fallback else settings.llm_provider}
    )
    controller = AgentController(
        settings=run_settings,
        memory=mem,
        random_seed=int(seed),
    )
    st.session_state["agent_controller"] = controller

    live_exps: list[ExperimentResult] = []
    run_ctx: dict = {
        "best": None,
        "pending_plan": {},
        "pending_val": {},
        "current_iter": 0,
    }

    feed_header_slot.markdown("### 📖 Live Experiment Diary (Plain-English Story of Every Try)")

    def on_step(event_type: str, payload: dict) -> None:
        if event_type == "phase":
            phase = str(payload.get("phase", "IDLE"))
            if "iteration" in payload:
                run_ctx["current_iter"] = int(payload["iteration"])
            p_title, p_desc = friendly_phase(phase)
            with stepper_slot.container():
                render_pipeline_stepper(phase, iteration=run_ctx["current_iter"])
            now_slot.markdown(
                f"""
                <div class="story-card active" style="padding:14px 18px;">
                  <div class="story-head" style="margin-bottom:4px;">
                    <div class="story-title">⚡ RIGHT NOW: {html.escape(p_title)}</div>
                    <span class="pill pill-blue">{html.escape(phase)}</span>
                  </div>
                  <div style="font-size:0.90rem;color:#334155;">{html.escape(p_desc)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if pace_s > 0:
                time.sleep(pace_s)

        elif event_type == "plan":
            plan = payload["plan"]
            run_ctx["pending_plan"][plan.iteration] = plan
            with stepper_slot.container():
                render_pipeline_stepper("PLAN", iteration=plan.iteration)
            now_slot.markdown(
                f"""
                <div class="story-card active" style="padding:14px 18px;">
                  <div class="story-head" style="margin-bottom:4px;">
                    <div class="story-title">📝 Planned Move #{plan.iteration}: {html.escape(friendly_action(plan.action))} → {html.escape(friendly_model(plan.model_name))}</div>
                    {source_badge_html(plan.decision_source, plan.fallback_reason)}
                  </div>
                  <div style="font-size:0.89rem;color:#334155;"><b>Why:</b> {html.escape(plan.reason)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if pace_s > 0:
                time.sleep(pace_s)

        elif event_type == "validation":
            plan = payload["plan"]
            val = payload["validation"]
            run_ctx["pending_val"][plan.iteration] = val
            with stepper_slot.container():
                render_pipeline_stepper("VALIDATE", iteration=plan.iteration)
            if not val.approved:
                with feed_container.container():
                    st.markdown(
                        f"""
                        <div class="story-card invalid">
                          <div class="story-head">
                            <div class="story-title">Try #{plan.iteration}: {html.escape(friendly_action(plan.action))} ({html.escape(friendly_model(plan.model_name))})</div>
                            <div>{source_badge_html(plan.decision_source, plan.fallback_reason)} {validation_badge_html(False)}</div>
                          </div>
                          <div style="font-size:0.90rem;color:#7f1d1d;">
                            <b>Blocked before running!</b> Our safety rules stopped this move:<br>
                            {'<br>'.join('• ' + html.escape(r) for r in val.rejection_reasons)}
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            if pace_s > 0:
                time.sleep(pace_s * 0.6)

        elif event_type == "experiment":
            exp: ExperimentResult = payload["experiment"]
            obs = payload["observation"]
            live_exps.append(exp)
            if obs.accepted:
                run_ctx["best"] = exp

            with stepper_slot.container():
                render_pipeline_stepper("OBSERVE", iteration=exp.iteration)

            pct = min(1.0, len(live_exps) / max(int(max_exps), 1))
            progress_slot.progress(pct, text=f"Progress: {len(live_exps)} of {int(max_exps)} max experiments completed")
            _render_live_kpis(live_exps, run_ctx["best"], task_val)
            chart_slot.plotly_chart(
                build_cv_progression_chart(live_exps, title="Live Score Climb (Updates After Every Experiment)"),
                width="stretch",
            )

            plan = run_ctx["pending_plan"].get(exp.iteration)
            val = run_ctx["pending_val"].get(exp.iteration)
            card_cls = "accepted" if obs.accepted else "rejected"
            takeaway = summarize_experiment_takeaway(exp, obs, task_val)

            if exp.iteration == 0:
                header_title = f"Starter Try (Baseline) · {friendly_model(exp.model_name)}"
                think_html = "We always start with one simple, fair model to set the score to beat."
                plan_html = f"<b>{html.escape(friendly_model(exp.model_name))}</b><br>{html.escape(friendly_model_desc(exp.model_name))}"
                val_badge = '<span class="pill pill-ok">✓ Starter Approved</span>'
                rules_txt = "Fixed safe baseline configuration"
            else:
                header_title = f"Try #{exp.iteration} · {friendly_action(exp.action)} → {friendly_model(exp.model_name)}"
                think_html = html.escape(plan.reason if plan else "Evidence-based move.")
                plan_html = (
                    f"<b>{html.escape(friendly_action(exp.action))}</b><br>{html.escape(friendly_action_desc(exp.action))}<br>"
                    f"<span style='color:#64748b;font-size:0.79rem;'>Cleaning: {html.escape(PREPROC_LABELS.get(exp.preprocessing_strategy.value, exp.preprocessing_strategy.value))} · "
                    f"Balance: {html.escape(IMBALANCE_LABELS.get(exp.imbalance_strategy.value, exp.imbalance_strategy.value))}</span>"
                )
                val_badge = validation_badge_html(val.approved if val else True)
                n_checks = len(val.checks) if val else 0
                rules_txt = f"Checked {n_checks} safety rules — all passed! Hidden test vault stayed locked."

            hyp_lines = "".join(f"<li>{html.escape(h.statement)}</li>" for h in obs.hypotheses)

            std_str = (
                f" (±{exp.cv_std * 100:.2f}%)"
                if task_val == "classification"
                else f" (±{exp.cv_std:.4f})"
            )

            with feed_container.container():
                st.markdown(
                    f"""
                    <div class="story-card {card_cls}">
                      <div class="story-head">
                        <div class="story-title">{html.escape(header_title)}</div>
                        <div>{source_badge_html(exp.decision_source, exp.fallback_reason)} {val_badge} {status_badge_html(exp.status)}</div>
                      </div>
                      <div style="font-size:0.93rem;color:#0f172a;margin-bottom:8px;">{takeaway}</div>
                      <div class="story-grid">
                        <div class="story-sub"><div class="lbl">1. Why the Agent Picked This</div>{think_html}</div>
                        <div class="story-sub"><div class="lbl">2. What It Tried</div>{plan_html}</div>
                        <div class="story-sub"><div class="lbl">3. Safety Officer Check</div>{html.escape(rules_txt)}</div>
                        <div class="story-sub">
                          <div class="lbl">4. Actual Score</div>
                          Practice (CV): <b>{format_score(exp.cv_score, task_val)}</b>{std_str}<br>
                          Study (Train): <b>{format_score(exp.train_score, task_val)}</b><br>
                          Trained <b>{exp.n_model_fits}</b> times in <b>{exp.execution_time_seconds:.2f}s</b>
                        </div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander(f"🔎 Technical details for Try #{exp.iteration} (for professors/reviewers)"):
                    st.write(f"**Tool called:** `{exp.tool_used}` | **Plan signature:** `{exp.plan_signature}`")
                    st.write("**Hyperparameters used:**")
                    st.json(exp.hyperparameters)
                    if obs.hypotheses:
                        st.markdown(f"**Agent observations:**<ul>{hyp_lines}</ul>", unsafe_allow_html=True)

            if pace_s > 0:
                time.sleep(pace_s)

    budget = ExperimentBudget(
        max_experiments=int(max_exps),
        max_model_fits=int(max_fits),
        max_wall_clock_seconds=float(max_wall),
        min_improvement_delta=float(min_delta),
    )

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

    with stepper_slot.container():
        render_pipeline_stepper("COMPLETED")
    progress_slot.progress(1.0, text="Complete! Final exam finished on unseen test data.")

    ft = summary.final_test_evaluation
    final_txt = format_score(ft.primary_metric_score, summary.task_type) if ft else "—"
    now_slot.markdown(
        f"""
        <div class="winner-banner">
          <span class="eyebrow" style="background:rgba(255,255,255,0.2);padding:3px 10px;border-radius:999px;font-size:0.72rem;font-weight:700;">RUN COMPLETE</span>
          <h2>🏆 Winning Model: {html.escape(friendly_model(summary.best_model_name))}</h2>
          <p>
            Started at <b>{format_score(summary.baseline_cv_score, summary.task_type)}</b> →
            Best practice score <b>{format_score(summary.best_cv_score, summary.task_type)}</b> →
            Final Exam on brand-new unseen data: <b>{final_txt}</b>.<br>
            <span style="opacity:0.9;">Stopped because: {html.escape(summary.stop_reason or 'Finished')}</span>
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.balloons()
    nc1, nc2 = st.columns(2)
    with nc1:
        if st.button("🧠  See Why It Made Every Decision", width="stretch"):
            st.switch_page("views/agent_decisions.py")
    with nc2:
        if st.button("🏆  Open Winning Model & Final Exam", type="primary", width="stretch"):
            st.switch_page("views/best_model.py")

else:
    prev = st.session_state.get("last_summary")
    if prev is not None:
        render_pipeline_stepper(prev.phase.value)
        render_guide_box(
            f"<b>Previous Run Ready:</b> Session <code>{prev.session_id}</code> ({prev.dataset_name}) "
            f"finished with winner <b>{friendly_model(prev.best_model_name)}</b> "
            f"(Practice Score: <b>{format_score(prev.best_cv_score, prev.task_type)}</b>). "
            "Press <b>🚀 Start Autonomous Agent</b> above to watch a brand-new run live!"
        )
    else:
        render_pipeline_stepper("IDLE")
        render_guide_box(
            "<b>Ready to launch!</b> Click <b>🚀 Start Autonomous Agent</b> above. "
            "You will see every step light up in real time with a plain-English diary explaining exactly what the agent is doing and why."
        )
