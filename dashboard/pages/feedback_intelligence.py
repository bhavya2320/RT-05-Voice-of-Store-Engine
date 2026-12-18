"""Page 2: Feedback Intelligence — search, multi-facet filters, table, and prediction inspector."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from dashboard.components.ui import (
    badge_html,
    priority_badge,
    render_empty_state,
    render_page_header,
    render_section_title,
    severity_badge,
)
from dashboard.styles.theme import NAVY, TEAL, WHITE


def render(routed_df: pd.DataFrame, taxonomy: pd.DataFrame) -> None:
    render_page_header(
        "Feedback Intelligence",
        f"Search and filter {len(routed_df):,} omnichannel records alongside ML classifications, policy floors, and routing details.",
    )

    render_section_title("Search & Filter Feedback")
    s1, s2, s3 = st.columns([1.8, 1.0, 1.0])
    with s1:
        query = st.text_input(
            "Search feedback text or ID",
            placeholder="e.g. keeda, freezer, POS, Kankarbagh, FB-...",
        )
    with s2:
        issue_opts = ["All Categories"] + sorted(
            (taxonomy["issue_type_id"] + " · " + taxonomy["issue_type"]).tolist()
        )
        sel_issue = st.selectbox("Issue Category", issue_opts)
    with s3:
        sel_sev = st.selectbox("Severity", ["All Severities", "critical", "high", "medium", "low"])

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        sel_act = st.selectbox("Actionability", ["All", "Actionable (1)", "Non-Actionable (0)"])
    with f2:
        regions = ["All Regions"] + sorted(routed_df["region"].unique().tolist())
        sel_reg = st.selectbox("Region", regions)
    with f3:
        store_opts = ["All Stores"] + sorted(routed_df["store_name"].unique().tolist())
        sel_store = st.selectbox("Store", store_opts)
    with f4:
        channels = ["All Channels"] + sorted(routed_df["channel"].unique().tolist())
        sel_ch = st.selectbox("Channel", channels)

    df = routed_df
    if query.strip():
        q = query.strip().lower()
        df = df[
            df["text"].str.lower().str.contains(q, regex=False, na=False)
            | df["feedback_id"].str.lower().str.contains(q, regex=False, na=False)
        ]
    if sel_issue != "All Categories":
        df = df[df["issue_type_id"] == sel_issue.split(" · ")[0]]
    if sel_sev != "All Severities":
        df = df[df["severity"] == sel_sev]
    if sel_act == "Actionable (1)":
        df = df[df["actionable"] == 1]
    elif sel_act == "Non-Actionable (0)":
        df = df[df["actionable"] == 0]
    if sel_reg != "All Regions":
        df = df[df["region"] == sel_reg]
    if sel_store != "All Stores":
        df = df[df["store_name"] == sel_store]
    if sel_ch != "All Channels":
        df = df[df["channel"] == sel_ch]

    st.caption(f"Showing **{len(df):,}** matching records out of **{len(routed_df):,}** total.")

    if len(df) == 0:
        render_empty_state("No feedback records match the selected filters. Adjust your query or filters above.")
        return

    page_size = 50
    max_pages = max(1, (len(df) - 1) // page_size + 1)
    pcol, dcol = st.columns([1.0, 1.0])
    with pcol:
        page_num = st.number_input("Page", min_value=1, max_value=max_pages, value=1, step=1)
    with dcol:
        st.download_button(
            "Download Filtered CSV",
            data=df[
                [
                    "feedback_id",
                    "week_start",
                    "channel",
                    "store_name",
                    "region",
                    "issue_type_id",
                    "issue_type",
                    "severity",
                    "actionable",
                    "responsible_department",
                    "issue_confidence",
                    "text",
                ]
            ].to_csv(index=False),
            file_name="voice_of_store_filtered_feedback.csv",
            mime="text/csv",
            width="stretch",
        )

    start_i = (page_num - 1) * page_size
    page_df = df.iloc[start_i : start_i + page_size].copy()

    render_section_title("Feedback Table")
    display_cols = [
        "feedback_id",
        "week_start",
        "channel",
        "store_name",
        "issue_type_id",
        "issue_type",
        "severity",
        "actionable",
        "issue_confidence",
        "responsible_department",
        "text",
    ]
    st.dataframe(page_df[display_cols], width="stretch", hide_index=True)

    render_section_title("Feedback Detail & Model Predictions")
    inspect_id = st.selectbox("Select Feedback ID to inspect", page_df["feedback_id"].tolist())
    rec = page_df[page_df["feedback_id"] == inspect_id].iloc[0]
    tax_row = taxonomy[taxonomy["issue_type_id"] == rec["issue_type_id"]].iloc[0]

    act_badge = (
        badge_html("ACTIONABLE (1)", TEAL, WHITE, TEAL)
        if int(rec["actionable"]) == 1
        else badge_html("NON-ACTIONABLE (0)", WHITE, NAVY, NAVY)
    )

    c1, c2 = st.columns([1.25, 1.0])
    with c1:
        st.markdown(
            f"""
            <div class="vos-card vos-card-navy">
                <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.06em; color:rgba(23,43,77,0.65); font-weight:600;">
                    Original Feedback Record &middot; {html.escape(rec['feedback_id'])}
                </div>
                <div style="margin:0.55rem 0; font-size:0.95rem; line-height:1.5; color:#172B4D;">
                    &ldquo;{html.escape(str(rec['text']))}&rdquo;
                </div>
                <div style="font-size:0.82rem; color:rgba(23,43,77,0.75); border-top:1px solid rgba(23,43,77,0.10); padding-top:0.5rem;">
                    <strong>Channel:</strong> {html.escape(rec['channel'])} &nbsp;|&nbsp;
                    <strong>Timestamp:</strong> {html.escape(str(rec['created_at']))} &nbsp;|&nbsp;
                    <strong>Rating:</strong> {html.escape(str(rec['rating'] or 'N/A'))}<br/>
                    <strong>Store Attribution:</strong> {html.escape(rec['store_name'])}
                    (<code>{html.escape(rec['effective_store_id'] or 'None')}</code> &middot;
                    explicit ID: <code>{html.escape(rec['store_id'] or 'missing -> locality matched')}</code>)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="vos-card vos-card-accent">
                <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.06em; color:rgba(23,43,77,0.65); font-weight:600; margin-bottom:0.45rem;">
                    Model Predictions &amp; Policy Rules
                </div>
                <div style="margin-bottom:0.55rem;">
                    {severity_badge(rec['severity'])} {priority_badge(rec['priority'])} {act_badge}
                </div>
                <div style="font-size:0.86rem; line-height:1.6; color:#172B4D;">
                    <strong>Issue Category:</strong> <code>{html.escape(rec['issue_type_id'])}</code> &mdash; {html.escape(rec['issue_type'])}<br/>
                    <strong>Model Confidence:</strong> {float(rec['issue_confidence']):.1%}<br/>
                    <strong>Policy Floor:</strong> <code>{html.escape(tax_row['policy_severity_floor'])}</code>
                    ({html.escape(tax_row['policy_reason'] or 'impact-driven')})<br/>
                    <strong>Owning Department:</strong> {html.escape(rec['responsible_department'])}<br/>
                    <strong>Recommended Action:</strong> {html.escape(rec['recommended_action'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
