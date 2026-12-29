"""Page 8: Download Reports & Privacy Controls."""

from __future__ import annotations

import streamlit as st

from app.components import (
    render_guide_box,
    render_page_header,
)
from app.ui_state import get_active_session_data, get_memory, init_app_state
from automl_agent.reporting import (
    decisions_to_dataframe,
    experiments_to_dataframe,
    generate_json_export,
    generate_markdown_report,
)

init_app_state()
mem = get_memory()

render_page_header(
    "Download Reports & Privacy Controls",
    "Export clean project-ready summaries for your final-year report, presentation slides, or Excel analysis — "
    "and wipe stored local experiment data anytime.",
)

summary, experiments, decisions, observations = get_active_session_data()
profile = st.session_state.get("dataset_profile")

if summary is None:
    render_guide_box("No completed run found yet. Finish <b>Step 2: Watch Agent Live</b> to generate downloadable reports.", warning=True)
else:
    md_report = generate_markdown_report(summary, profile, experiments, decisions, observations)
    json_export = generate_json_export(summary, profile, experiments, decisions, observations)

    st.markdown("### Export Package for Your Active Run")
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "📄 Full Report (.md)", "Best for pasting directly into your B.Tech report or README.", md_report, f"{summary.session_id}_report.md", "text/markdown"),
        (c2, "🧩 Complete Audit (.json)", "Machine-readable log of every rule, score, and setting.", json_export, f"{summary.session_id}_export.json", "application/json"),
        (c3, "📊 All Tries (.csv)", "Open in Excel to plot custom charts for slides.", experiments_to_dataframe(experiments).to_csv(index=False), f"{summary.session_id}_experiments.csv", "text/csv"),
        (c4, "🧠 Decision Log (.csv)", "Every AI/backup decision, safety verdict & outcome.", decisions_to_dataframe(decisions).to_csv(index=False), f"{summary.session_id}_decisions.csv", "text/csv"),
    ]
    for col, title, desc, data, fname, mime in cards:
        with col:
            st.markdown(
                f"""
                <div class="step-card" style="margin-bottom:8px;">
                  <div class="step-title">{title}</div>
                  <div class="step-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.download_button(
                "Download",
                data=data,
                file_name=fname,
                mime=mime,
                width="stretch",
            )

    st.write("")
    with st.expander("👀 Preview Full Markdown Report", expanded=True):
        st.markdown(md_report)

st.write("")
st.markdown("### 🗑️ Delete Local Experiment Data (Privacy Control)")
render_guide_box(
    "All sessions and scores stay in a local SQLite file on your computer. Use the buttons below to delete one run or reset everything cleanly."
)
col_d1, col_d2 = st.columns(2)
with col_d1:
    if summary is not None and st.button(f"Delete Current Run ({summary.session_id})", width="stretch"):
        mem.delete_session(summary.session_id)
        st.session_state["active_session_id"] = None
        st.session_state["last_summary"] = None
        st.success("Current run deleted.")
        st.rerun()
with col_d2:
    confirm_all = st.checkbox("Yes, permanently delete ALL saved local runs")
    if st.button("Delete All Saved Data", disabled=not confirm_all, width="stretch"):
        mem.delete_all_data()
        st.session_state["active_session_id"] = None
        st.session_state["last_summary"] = None
        st.session_state["active_df"] = None
        st.session_state["dataset_profile"] = None
        st.success("All local experiment history deleted.")
        st.rerun()
