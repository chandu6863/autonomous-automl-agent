"""Streamlit entrypoint with authentication gate, custom logo, and clean navigation."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

LOGO_FILE = Path(__file__).resolve().parent / "assets" / "logo.png"

st.set_page_config(
    page_title="AutoML Agent",
    page_icon=str(LOGO_FILE) if LOGO_FILE.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

from app.components import get_gemini_logo_data_uri, get_logo_data_uri  # noqa: E402
from app.theme import inject_theme  # noqa: E402
from app.ui_state import (  # noqa: E402
    get_auth_store,
    get_provider_status_text,
    init_app_state,
)
from app.views.login import render_login_page  # noqa: E402

inject_theme()
init_app_state()

auth_user = st.session_state.get("auth_user")
if auth_user is None:
    render_login_page(get_auth_store())
    st.stop()

llm_ok, provider_label = get_provider_status_text()
logo_uri = get_logo_data_uri()
gemini_uri = get_gemini_logo_data_uri()
logo_img = f'<img src="{logo_uri}" alt="AutoML Agent" />' if logo_uri else ""

with st.sidebar:
    st.markdown(
        f"""
        <div class="sb-brand">
          {logo_img}
          <div>
            <div class="sb-brand-name">AutoML Agent</div>
            <div class="sb-brand-ver">Tabular Experimentation · v0.1</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if llm_ok:
        g_img = (
            f'<img src="{gemini_uri}" alt="Gemini" style="width:18px;height:18px;display:block;" />'
            if gemini_uri
            else "✦"
        )
        st.markdown(
            f'<div class="sb-status" title="{html.escape(provider_label)}" style="justify-content:space-between;">'
            f'<span style="display:inline-flex;align-items:center;gap:7px;">'
            f'<span class="sb-dot on"></span>{g_img}</span>'
            f'<span style="font-size:0.74rem;color:#64748b;">Connected</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sb-status"><span class="sb-dot fb"></span><span>Fallback mode (no API key)</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        f"""
        <div class="sb-user">
          <div class="sb-user-name">{html.escape(auth_user.full_name)}</div>
          <div class="sb-user-mail">{html.escape(auth_user.email)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Sign out", use_container_width=True):
        st.session_state["auth_user"] = None
        st.rerun()

pages = [
    st.Page("views/home_dashboard.py", title="Overview", default=True),
    st.Page("views/dataset_analysis.py", title="Datasets"),
    st.Page("views/autonomous_agent.py", title="Agent Run"),
    st.Page("views/agent_decisions.py", title="Decisions"),
    st.Page("views/experiment_comparison.py", title="Experiments"),
    st.Page("views/best_model.py", title="Model"),
    st.Page("views/research_evaluation.py", title="Benchmarks"),
    st.Page("views/reports.py", title="Reports"),
]

pg = st.navigation(pages)
pg.run()
