"""Page 8: Reports, Research Export, and Data Deletion."""

from __future__ import annotations

import streamlit as st

from app.ui_state import get_active_session_data, get_memory, init_app_state
from automl_agent.reporting import (
    decisions_to_dataframe,
    experiments_to_dataframe,
    generate_json_export,
    generate_markdown_report,
)

init_app_state()
mem = get_memory()

st.title("Reports, Exports & Data Privacy Controls")

summary, experiments, decisions, observations = get_active_session_data()
profile = st.session_state.get("dataset_profile")

if summary is None:
    st.info("No session recorded yet. Run the autonomous agent to generate reports.")
else:
    md_report = generate_markdown_report(summary, profile, experiments, decisions, observations)
    json_export = generate_json_export(summary, profile, experiments, decisions, observations)

    c1, c2, c3, c4 = st.columns(4)
    c1.download_button(
        "Download Markdown Report",
        data=md_report,
        file_name=f"{summary.session_id}_report.md",
        mime="text/markdown",
        width="stretch",
    )
    c2.download_button(
        "Download JSON Export",
        data=json_export,
        file_name=f"{summary.session_id}_export.json",
        mime="application/json",
        width="stretch",
    )
    c3.download_button(
        "Download Experiments CSV",
        data=experiments_to_dataframe(experiments).to_csv(index=False),
        file_name=f"{summary.session_id}_experiments.csv",
        mime="text/csv",
        width="stretch",
    )
    c4.download_button(
        "Download Decisions CSV",
        data=decisions_to_dataframe(decisions).to_csv(index=False),
        file_name=f"{summary.session_id}_decisions.csv",
        mime="text/csv",
        width="stretch",
    )

    st.divider()
    st.markdown("### Report Preview")
    st.markdown(md_report)

st.divider()
st.markdown("### Data Deletion & Privacy Management")
st.caption(
    "Remove persisted sessions, experiment logs, and dataset profiles from local SQLite memory. "
    "Note: This deletes local application state only."
)

col_d1, col_d2 = st.columns(2)
with col_d1:
    if summary is not None and st.button(f"Delete Active Session (`{summary.session_id}`)", width="stretch"):
        mem.delete_session(summary.session_id)
        st.session_state["active_session_id"] = None
        st.session_state["last_summary"] = None
        st.success("Active session deleted from SQLite memory.")
        st.rerun()

with col_d2:
    confirm_all = st.checkbox("Confirm permanent deletion of ALL local SQLite data")
    if st.button("Delete All Stored Data", disabled=not confirm_all, width="stretch"):
        mem.delete_all_data()
        st.session_state["active_session_id"] = None
        st.session_state["last_summary"] = None
        st.session_state["active_df"] = None
        st.session_state["dataset_profile"] = None
        st.success("All stored sessions, experiments, decisions, and profiles deleted.")
        st.rerun()
