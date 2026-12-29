"""Clean, restrained Sign In / Create Account screen."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from automl_agent.auth import AuthError, AuthStore

LOGO_PATH = Path(__file__).resolve().parent.parent / "assets" / "logo.png"


def _logo_data_uri() -> str:
    if LOGO_PATH.exists():
        b64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    return ""


def render_login_page(auth_store: AuthStore) -> None:
    """Render minimal centered authentication view hiding main sidebar."""
    st.markdown(
        """
        <style>
          section[data-testid="stSidebar"] { display: none !important; }
          button[data-testid="stSidebarCollapseButton"] { display: none !important; }
          [data-testid="collapsedControl"] { display: none !important; }
          .block-container { max-width: 460px !important; padding-top: 5.5vh !important; }
          .auth-head { text-align: center; margin-bottom: 22px; }
          .auth-head img {
            width: 56px; height: 56px; border-radius: 14px;
            border: 1px solid #e2e8f0; background: #fff; padding: 4px;
            box-shadow: 0 2px 10px rgba(15,23,42,0.06);
          }
          .auth-title {
            font-size: 1.45rem; font-weight: 700; color: #0f172a;
            margin: 12px 0 4px 0; letter-spacing: -0.02em;
          }
          .auth-sub { font-size: 0.90rem; color: #64748b; margin: 0; }
          .auth-foot {
            text-align: center; font-size: 0.78rem; color: #94a3b8; margin-top: 16px;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )

    logo_src = _logo_data_uri()
    logo_html = f'<img src="{logo_src}" alt="AutoML Agent logo" />' if logo_src else ""
    st.markdown(
        f"""
        <div class="auth-head">
          {logo_html}
          <div class="auth-title">AutoML Agent</div>
          <p class="auth-sub">Evidence-based tabular experimentation workspace</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    has_users = auth_store.user_count() > 0
    with st.container(border=True):
        tab_labels = ["Sign in", "Create account"] if has_users else ["Create account", "Sign in"]
        t1, t2 = st.tabs(tab_labels)
        tab_signin = t1 if has_users else t2
        tab_signup = t2 if has_users else t1

        with tab_signin:
            with st.form("signin_form", clear_on_submit=False):
                email = st.text_input("Email", placeholder="name@example.com")
                password = st.text_input("Password", type="password", placeholder="Enter password")
                submit_in = st.form_submit_button("Sign in", type="primary", use_container_width=True)
            if submit_in:
                try:
                    user = auth_store.authenticate(email=email, password=password)
                    st.session_state["auth_user"] = user
                    st.rerun()
                except AuthError as exc:
                    st.error(str(exc))

        with tab_signup:
            if not has_users:
                st.caption("No local accounts yet. Create the first workspace account to continue.")
            with st.form("signup_form", clear_on_submit=False):
                full_name = st.text_input("Full name", placeholder="Jane Doe")
                new_email = st.text_input("Email", placeholder="name@example.com", key="signup_email")
                new_pw = st.text_input("Password", type="password", placeholder="Minimum 8 characters", key="signup_pw")
                confirm_pw = st.text_input("Confirm password", type="password", placeholder="Re-enter password", key="signup_pw2")
                submit_up = st.form_submit_button("Create account", type="primary", use_container_width=True)
            if submit_up:
                if new_pw != confirm_pw:
                    st.error("Passwords do not match.")
                else:
                    try:
                        user = auth_store.register_user(
                            full_name=full_name,
                            email=new_email,
                            password=new_pw,
                        )
                        st.session_state["auth_user"] = user
                        st.rerun()
                    except AuthError as exc:
                        st.error(str(exc))

    st.markdown(
        '<div class="auth-foot">Local authentication · Passwords stored with salted scrypt hashing</div>',
        unsafe_allow_html=True,
    )
