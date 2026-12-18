"""Login & Initial Administrator Setup page for Voice-of-Store Engine."""
from __future__ import annotations

import streamlit as st

from FULL_CODE.auth.auth import (
    authenticate_user,
    has_configured_users,
    save_local_user,
)
from dashboard.components.ui import render_notice


def render() -> None:
    """Render enterprise SaaS login card strictly in #172B4D, #FFFFFF, #159A91."""
    # Hide sidebar on login view so unauthenticated users cannot interact with app navigation
    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"] { display: none; }
        button[data-testid="stSidebarCollapsedControl"] { display: none; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True, key="vos_login_box"):
        st.markdown(
            """
            <div class="vos-login-header">
                <div class="vos-login-brand">
                    <svg width="40" height="40" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                        <rect width="36" height="36" rx="8" fill="#172B4D"/>
                        <path d="M9 12L14.5 24L18 16L21.5 24L27 12" stroke="#159A91" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                    <div>
                        <div class="vos-login-title">Voice-of-Store Engine</div>
                        <div class="vos-login-org">Saffron Retail Group &middot; Retail Operations Intelligence</div>
                    </div>
                </div>
                <div class="vos-login-sub">
                    Welcome back. Sign in with your authorised operations account to access feedback intelligence,
                    causal store alerts, regional briefs, and action routing.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        users_ready = has_configured_users()

        if not users_ready:
            render_notice(
                "<strong>Initial Administrator Setup Required:</strong> No authentication credentials are configured yet. "
                "Create your initial administrator account below (hashed with PBKDF2-HMAC-SHA256 in external <code>.vos_auth.json</code>), "
                "or configure <code>.streamlit/secrets.toml</code> / environment variables."
            )
            setup_user = st.text_input("Admin Username", value="admin", key="vos_setup_user")
            setup_email = st.text_input("Admin Email", value="admin@saffronretail.example", key="vos_setup_email")
            show_setup_pw = bool(st.session_state.get("vos_setup_show_pw", False))
            setup_pw = st.text_input(
                "Set Password (min 6 characters)",
                type="default" if show_setup_pw else "password",
                key="vos_setup_pw",
            )
            setup_pw2 = st.text_input(
                "Confirm Password",
                type="default" if show_setup_pw else "password",
                key="vos_setup_pw2",
            )
            st.checkbox("Show Password", value=False, key="vos_setup_show_pw")
            if st.button("Create Administrator & Sign In", width="stretch", key="vos_setup_submit"):
                if not setup_user.strip() or not setup_email.strip() or not setup_pw:
                    st.error("All administrator setup fields are required.")
                elif len(setup_pw) < 6:
                    st.error("Password must be at least 6 characters long.")
                elif setup_pw != setup_pw2:
                    st.error("Passwords do not match.")
                else:
                    try:
                        created = save_local_user(setup_user, setup_email, setup_pw, role="Operations Admin")
                        st.session_state["authenticated"] = True
                        st.session_state["auth_user"] = created
                        st.session_state["current_page"] = "Executive Overview"
                        st.rerun()
                    except ValueError as err:
                        st.error(str(err))
            return

        identifier = st.text_input(
            "Username or Email",
            placeholder="admin or admin@saffronretail.example",
            key="vos_login_identifier",
        )
        show_pw = bool(st.session_state.get("vos_login_show_pw", False))
        password = st.text_input(
            "Password",
            type="default" if show_pw else "password",
            placeholder="Enter your password",
            key="vos_login_password",
        )
        st.checkbox("Show Password", value=False, key="vos_login_show_pw")

        if st.button("Login", width="stretch", key="vos_login_submit"):
            if not identifier.strip():
                st.error("Please enter your username or email address.")
            elif not password:
                st.error("Please enter your password.")
            else:
                user = authenticate_user(identifier, password)
                if user is None:
                    st.error("Invalid username/email or password.")
                else:
                    st.session_state["authenticated"] = True
                    st.session_state["auth_user"] = user
                    st.session_state["current_page"] = "Executive Overview"
                    st.rerun()
