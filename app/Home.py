"""Main Streamlit entrypoint routing across the 8-page Autonomous AutoML Agent dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

st.set_page_config(
    page_title="Autonomous AutoML Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

from app.ui_state import get_provider_status_text, init_app_state  # noqa: E402

init_app_state()

llm_ok, provider_label = get_provider_status_text()
with st.sidebar:
    st.markdown("### Autonomous AutoML Agent")
    st.caption("Evidence-Based Experiment Selection")
    if llm_ok:
        st.success(f"LLM Ready: {provider_label}")
    else:
        st.warning("No Gemini API key detected.\n\nRuns will use **transparent deterministic fallback** (labeled clearly).")
    st.divider()

pages = [
    st.Page("views/home_dashboard.py", title="Home Dashboard", icon="🏠", default=True),
    st.Page("views/dataset_analysis.py", title="Dataset Analysis", icon="📊"),
    st.Page("views/autonomous_agent.py", title="Autonomous Agent", icon="🤖"),
    st.Page("views/agent_decisions.py", title="Agent Decisions", icon="🧠"),
    st.Page("views/experiment_comparison.py", title="Experiment Comparison", icon="📈"),
    st.Page("views/best_model.py", title="Best Model", icon="🏆"),
    st.Page("views/research_evaluation.py", title="Research Evaluation", icon="🔬"),
    st.Page("views/reports.py", title="Reports", icon="📝"),
]

pg = st.navigation(pages)
pg.run()
