"""Main Streamlit entrypoint routing across the 8-page Autonomous AutoML Agent web app."""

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
    page_title="AutoML Agent — Autonomous ML Lab",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

from app.theme import inject_theme  # noqa: E402
from app.ui_state import get_provider_status_text, init_app_state  # noqa: E402

inject_theme()
init_app_state()

llm_ok, provider_label = get_provider_status_text()
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <div class="brand-name">🤖 AutoML Agent</div>
          <div class="brand-tag">Autonomous ML Experiment Lab</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if llm_ok:
        st.markdown(
            f'<div class="sidebar-status llm"><b>✨ Live AI Brain Active</b><br>{provider_label}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sidebar-status fb"><b>⚙ Backup Rules Mode</b><br>'
            'No Gemini API key detected.<br>Agent runs using transparent rule-based decisions (never fakes AI).</div>',
            unsafe_allow_html=True,
        )

pages = [
    st.Page("views/home_dashboard.py", title="Start Here (Overview)", icon="🏠", default=True),
    st.Page("views/dataset_analysis.py", title="1. Upload & Scan Data", icon="📊"),
    st.Page("views/autonomous_agent.py", title="2. Watch Agent Live", icon="🤖"),
    st.Page("views/agent_decisions.py", title="3. Why It Decided That", icon="🧠"),
    st.Page("views/experiment_comparison.py", title="4. Compare All Tries", icon="📈"),
    st.Page("views/best_model.py", title="5. Winning Model", icon="🏆"),
    st.Page("views/research_evaluation.py", title="Research Benchmarks", icon="🔬"),
    st.Page("views/reports.py", title="Download Reports", icon="📝"),
]

pg = st.navigation(pages)
pg.run()
