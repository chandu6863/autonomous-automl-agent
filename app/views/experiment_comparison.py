"""Page 5: Experiment Comparison Dashboard."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from app.components import build_cv_progression_chart
from app.ui_state import get_active_session_data, init_app_state
from automl_agent.reporting import experiments_to_dataframe

init_app_state()

st.title("Experiment Comparison Dashboard")
st.caption("Compare cross-validation scores, fold stability, runtime, and model-fit efficiency.")

summary, experiments, _, observations = get_active_session_data()
if summary is None or not experiments:
    st.info("No completed experiments found yet. Run the agent first.")
    st.stop()

df_exp = experiments_to_dataframe(experiments)
st.dataframe(df_exp, width="stretch")

st.plotly_chart(build_cv_progression_chart(experiments), width="stretch")

c1, c2 = st.columns(2)
with c1:
    fig_bar = px.bar(
        df_exp,
        x="Iteration",
        y="CV Score",
        color="Model",
        hover_data=["Action", "Preprocessing", "Imbalance", "Status"],
        title="CV Score by Iteration & Model Family",
    )
    fig_bar.update_layout(template="plotly_white", height=340)
    st.plotly_chart(fig_bar, width="stretch")

with c2:
    fig_rt = px.scatter(
        df_exp,
        x="Time (s)",
        y="CV Score",
        size="Model Fits",
        color="Status",
        hover_data=["Iteration", "Model", "Action"],
        title="Runtime vs CV Score (bubble size = model fits)",
    )
    fig_rt.update_layout(template="plotly_white", height=340)
    st.plotly_chart(fig_rt, width="stretch")

if observations:
    st.markdown("### Diagnostic Observations per Iteration")
    for o in observations:
        with st.expander(f"Iter {o.iteration} — Δ={o.delta_vs_best:+.4f} — {'ACCEPTED' if o.accepted else 'REJECTED'}"):
            st.write(o.summary)
            for h in o.hypotheses:
                st.caption(f"• [{h.hypothesis_type} | {h.severity}] {h.statement}")
