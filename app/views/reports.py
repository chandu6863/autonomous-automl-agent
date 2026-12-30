"""Reports — structured exports and local SQLite data deletion."""

from __future__ import annotations

import streamlit as st

from app.components import render_page_header
from app.ui_state import get_active_session_data, get_memory, init_app_state
from automl_agent.reporting import (
    adaptation_log_to_dataframe,
    decisions_to_dataframe,
    experiments_to_dataframe,
    generate_json_export,
    generate_markdown_report,
)

init_app_state()
mem = get_memory()

render_page_header(
    "Reports",
    "Export session audit artifacts or clear local experiment data.",
)

summary, experiments, decisions, observations = get_active_session_data()
profile = st.session_state.get("dataset_profile")

if summary is None:
    st.info("No session available yet.")
else:
    md_report = generate_markdown_report(summary, profile, experiments, decisions, observations)
    json_export = generate_json_export(summary, profile, experiments, decisions, observations)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.download_button("Report (.md)", data=md_report, file_name=f"{summary.session_id}_report.md", mime="text/markdown", use_container_width=True)
    c2.download_button("Audit (.json)", data=json_export, file_name=f"{summary.session_id}_export.json", mime="application/json", use_container_width=True)
    c3.download_button("Experiments (.csv)", data=experiments_to_dataframe(experiments).to_csv(index=False), file_name=f"{summary.session_id}_experiments.csv", mime="text/csv", use_container_width=True)
    c4.download_button("Decisions (.csv)", data=decisions_to_dataframe(decisions).to_csv(index=False), file_name=f"{summary.session_id}_decisions.csv", mime="text/csv", use_container_width=True)
    c5.download_button("Adaptations (.csv)", data=adaptation_log_to_dataframe(experiments).to_csv(index=False), file_name=f"{summary.session_id}_adaptation_log.csv", mime="text/csv", use_container_width=True)

    st.write("")
    with st.expander("Preview Markdown report", expanded=True):
        st.markdown(md_report)

st.divider()
st.markdown("#### Data Deletion")
d1, d2 = st.columns(2)
with d1:
    if summary is not None and st.button(f"Delete session {summary.session_id}", use_container_width=True):
        mem.delete_session(summary.session_id)
        st.session_state["active_session_id"] = None
        st.session_state["last_summary"] = None
        st.rerun()
with d2:
    confirm = st.checkbox("Confirm delete all local runs")
    if st.button("Delete all data", disabled=not confirm, use_container_width=True):
        mem.delete_all_data()
        st.session_state["active_session_id"] = None
        st.session_state["last_summary"] = None
        st.session_state["active_df"] = None
        st.session_state["dataset_profile"] = None
        st.rerun()
