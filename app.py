"""Voice-of-Store Engine (R5) — Enterprise SaaS Operations Intelligence Dashboard.

Run locally:
    streamlit run app.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from FULL_CODE.classifier.classifier import load_bundle, predict_dataframe
from FULL_CODE.detector.emerging_detector import detect_emerging_issues
from FULL_CODE.routing.routing_engine import build_routed_records, deduplicate_action_tickets
from FULL_CODE.utils.config import REGIONS, REPORTS_DIR
from FULL_CODE.utils.data_loader import load_feedback, load_reference_tables
from dashboard.components.ui import render_footer, render_sidebar_brand
from dashboard.pages import (
    action_centre,
    emerging_issues,
    executive_overview,
    feedback_intelligence,
    login_page,
    model_performance,
    regional_intelligence,
)
from dashboard.styles.theme import inject_theme_css

NAV_PAGES = [
    "Executive Overview",
    "Feedback Intelligence",
    "Emerging Issues",
    "Regional Intelligence",
    "Action Centre",
    "Model Performance",
]

st.set_page_config(
    page_title="Voice-of-Store Engine | Saffron Retail Group",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme_css()


@st.cache_data(show_spinner="Loading Saffron Retail feedback stream & ML intelligence...")
def load_pipeline_state() -> dict:
    refs = load_reference_tables()
    fb = load_feedback()
    cache_path = REPORTS_DIR / "enriched_predictions.parquet"
    preds = None
    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        if len(cached) == len(fb) and cached["feedback_id"].equals(fb["feedback_id"]):
            preds = cached
    if preds is None:
        bundle = load_bundle()
        preds = predict_dataframe(fb, bundle, refs["taxonomy"], refs["stores"])
    fb_enriched = fb.merge(
        preds[["feedback_id", "issue_type_id", "severity", "actionable", "issue_confidence", "effective_store_id"]],
        on="feedback_id",
        how="left",
    )
    weeks_ordered = refs["weeks"]["week_start"].tolist()
    flags_df, diag_flags = detect_emerging_issues(
        fb_enriched,
        stores=refs["stores"],
        taxonomy=refs["taxonomy"],
        weeks=weeks_ordered,
        emit_weeks=weeks_ordered,
        return_diagnostics=True,
    )
    routed_df = build_routed_records(fb_enriched, refs["taxonomy"], refs["stores"], emerging_flags=flags_df)
    tickets_df = deduplicate_action_tickets(routed_df)
    return {
        "taxonomy": refs["taxonomy"],
        "stores": refs["stores"],
        "weeks": weeks_ordered,
        "routed_df": routed_df,
        "emerging_flags": flags_df,
        "diag_flags": diag_flags,
        "tickets_df": tickets_df,
    }


def _logout() -> None:
    """Clear authenticated session state and return user to the login page."""
    for key in [
        "authenticated",
        "auth_user",
        "current_page",
        "vos_nav_page",
    ]:
        st.session_state.pop(key, None)


def main() -> None:
    sidebar_slot = st.sidebar.empty()
    auth_slot = st.empty()
    main_slot = st.empty()

    # Enforce authentication before loading or rendering any dashboard pages
    if not st.session_state.get("authenticated", False):
        sidebar_slot.empty()
        main_slot.empty()
        with auth_slot.container():
            login_page.render()
        return

    auth_slot.empty()

    if st.session_state.get("vos_nav_page") not in NAV_PAGES:
        st.session_state["vos_nav_page"] = st.session_state.get("current_page", "Executive Overview")
        if st.session_state["vos_nav_page"] not in NAV_PAGES:
            st.session_state["vos_nav_page"] = "Executive Overview"

    user_info = st.session_state.get("auth_user", {})
    with sidebar_slot.container():
        render_sidebar_brand()
        st.markdown(
            f"""
            <div class="vos-user-chip">
                <strong>{html.escape(str(user_info.get('username', 'User')))}</strong><br/>
                <span style="color:rgba(255,255,255,0.75);">{html.escape(str(user_info.get('role', 'Operations User')))}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            NAV_PAGES,
            key="vos_nav_page",
        )
        st.session_state["current_page"] = page

        try:
            state = load_pipeline_state()
        except Exception as exc:
            st.error(f"Failed to load Voice-of-Store pipeline: {exc}")
            st.stop()

        st.markdown("---")
        selected_region = st.selectbox("Global Region Filter", ["All Regions"] + REGIONS)
        selected_week = st.selectbox("Reporting Week", ["All Weeks"] + state["weeks"])
        st.markdown("---")
        if st.button("Refresh / Reload Data", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        if st.button("Log Out", key="vos_logout_btn", width="stretch"):
            _logout()
            st.rerun()
        st.caption("Saffron Retail Group · 60 Stores · 26 Weeks · 39,769 Records")

    with main_slot.container():
        if page == "Executive Overview":
            executive_overview.render(
                state["routed_df"], state["emerging_flags"], state["stores"], selected_region, selected_week
            )
        elif page == "Feedback Intelligence":
            feedback_intelligence.render(state["routed_df"], state["taxonomy"])
        elif page == "Emerging Issues":
            emerging_issues.render(
                state["routed_df"],
                state["diag_flags"],
                state["taxonomy"],
                state["stores"],
                selected_region,
                selected_week,
            )
        elif page == "Regional Intelligence":
            default_reg = selected_region if selected_region in REGIONS else REGIONS[0]
            regional_intelligence.render(
                state["routed_df"],
                state["emerging_flags"],
                state["stores"],
                state["weeks"],
                default_reg,
                selected_week,
            )
        elif page == "Action Centre":
            action_centre.render(state["tickets_df"], selected_region, selected_week)
        elif page == "Model Performance":
            model_performance.render()

        render_footer(
            n_records=len(state["routed_df"]),
            n_stores=len(state["stores"]),
            n_weeks=len(state["weeks"]),
        )


if __name__ == "__main__":
    main()
