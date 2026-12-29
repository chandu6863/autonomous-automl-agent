"""Shared Streamlit session state and backend access helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from automl_agent.auth import AuthStore
from automl_agent.config import Settings, load_settings
from automl_agent.memory import ExperimentMemory
from automl_agent.reasoning import ReasoningEngine


def init_app_state() -> None:
    if "settings" not in st.session_state:
        settings: Settings = load_settings()
        settings.ensure_directories()
        st.session_state["settings"] = settings
    if "memory" not in st.session_state:
        st.session_state["memory"] = ExperimentMemory(
            st.session_state["settings"].sqlite_db_path
        )
    if "auth_store" not in st.session_state:
        st.session_state["auth_store"] = AuthStore(
            st.session_state["settings"].sqlite_db_path
        )
    if "auth_user" not in st.session_state:
        st.session_state["auth_user"] = None
    if "active_df" not in st.session_state:
        st.session_state["active_df"] = None
    if "dataset_name" not in st.session_state:
        st.session_state["dataset_name"] = None
    if "target_column" not in st.session_state:
        st.session_state["target_column"] = None
    if "dataset_profile" not in st.session_state:
        st.session_state["dataset_profile"] = None
    if "active_session_id" not in st.session_state:
        st.session_state["active_session_id"] = None
    if "last_summary" not in st.session_state:
        st.session_state["last_summary"] = None
    if "agent_controller" not in st.session_state:
        st.session_state["agent_controller"] = None


def get_settings() -> Settings:
    init_app_state()
    return st.session_state["settings"]


def get_memory() -> ExperimentMemory:
    init_app_state()
    return st.session_state["memory"]


def get_auth_store() -> AuthStore:
    init_app_state()
    return st.session_state["auth_store"]


def get_provider_status_text() -> tuple[bool, str]:
    settings = get_settings()
    engine = ReasoningEngine(settings=settings)
    return engine.is_llm_configured, engine.active_provider_label


def get_active_session_data():
    mem = get_memory()
    summary = st.session_state.get("last_summary")
    session_id = st.session_state.get("active_session_id")
    if summary is not None:
        session_id = summary.session_id
    elif session_id is None:
        sessions = mem.list_sessions(limit=1)
        if sessions:
            summary = sessions[0]
            session_id = summary.session_id
            st.session_state["active_session_id"] = session_id
            st.session_state["last_summary"] = summary
    if session_id is None:
        return None, [], [], []
    exps = mem.get_session_experiments(session_id)
    decs = mem.get_session_decisions(session_id)
    obs = mem.get_session_observations(session_id)
    return summary, exps, decs, obs


def load_active_df() -> pd.DataFrame | None:
    init_app_state()
    return st.session_state.get("active_df")
