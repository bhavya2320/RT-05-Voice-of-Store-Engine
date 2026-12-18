"""Page 5: Action Centre — department routing, ownership, priority SLAs, and simulated workflow."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from FULL_CODE.routing.routing_engine import ESCALATION_POLICY_TEXT
from dashboard.components.ui import (
    render_empty_state,
    render_kpi_card,
    render_notice,
    render_page_header,
    render_section_title,
)
from dashboard.styles.theme import NAVY, TEAL, apply_chart_theme

OWNING_DEPTS = ["Store Ops", "HR", "Supply Chain", "Merchandising", "Digital"]


def render(tickets_df: pd.DataFrame, selected_region: str, selected_week: str) -> None:
    render_page_header(
        "Action Centre",
        "Cross-channel deduplicated operational tickets routed to owning departments with priority SLAs.",
        scope_region=selected_region,
        scope_week=selected_week,
    )

    render_notice(
        "<strong>Prototype Workflow Notice:</strong> Ticket statuses (<code>Open</code>, <code>Under Review</code>, <code>Resolved</code>) "
        "are simulated locally for operational demonstration. No external ticketing systems or notifications are triggered."
    )

    if "ticket_status_overrides" not in st.session_state:
        st.session_state["ticket_status_overrides"] = {}

    df = tickets_df.copy()
    if len(df) and st.session_state["ticket_status_overrides"]:
        df["status"] = df.apply(
            lambda r: st.session_state["ticket_status_overrides"].get(r["ticket_id"], r["status"]),
            axis=1,
        )

    if selected_region != "All Regions":
        df = df[df["region"] == selected_region]
    if selected_week != "All Weeks":
        df = df[df["week_start"] == selected_week]

    # Department Routing Summary
    render_section_title("Department Routing & Issue Ownership")
    dept_rows = []
    for dept in OWNING_DEPTS:
        sub = df[df["responsible_department"] == dept] if len(df) else pd.DataFrame()
        tot = int(len(sub))
        urgent = int(sub["priority"].isin(["P0", "P1"]).sum()) if tot else 0
        reports = int(sub["report_count"].sum()) if tot else 0
        dept_rows.append({"Department": dept, "Tickets": tot, "Urgent (P0/P1)": urgent, "Underlying Reports": reports})
    dept_summary = pd.DataFrame(dept_rows)

    d_kpi, d_chart = st.columns([1.1, 1.3])
    with d_kpi:
        st.dataframe(dept_summary, width="stretch", hide_index=True)
    with d_chart:
        fig_dep = go.Figure()
        fig_dep.add_trace(go.Bar(x=dept_summary["Department"], y=dept_summary["Tickets"], name="All Routed Tickets", marker_color=TEAL))
        fig_dep.add_trace(go.Bar(x=dept_summary["Department"], y=dept_summary["Urgent (P0/P1)"], name="Urgent (P0/P1)", marker_color=NAVY))
        fig_dep.update_layout(barmode="group")
        apply_chart_theme(fig_dep, height=240, show_legend=True)
        fig_dep.update_xaxes(title_text="Owning Department")
        fig_dep.update_yaxes(title_text="Action Tickets")
        st.plotly_chart(fig_dep, width="stretch")

    # Filters
    render_section_title("Action Queue Filters")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        prio_sel = st.multiselect("Priority Indicator", ["P0", "P1", "P2", "P3"], default=["P0", "P1", "P2", "P3"])
    with f2:
        avail_depts = [d for d in OWNING_DEPTS if len(df) and (df["responsible_department"] == d).any()] or OWNING_DEPTS
        dept_sel = st.multiselect("Department Owner", avail_depts, default=avail_depts)
    with f3:
        sevs = ["critical", "high", "medium", "low"]
        sev_sel = st.multiselect("Severity", sevs, default=sevs)
    with f4:
        stat_sel = st.multiselect("Action Status", ["Open", "Under Review", "Resolved"], default=["Open", "Under Review", "Resolved"])

    if len(df):
        df = df[
            df["priority"].isin(prio_sel)
            & df["responsible_department"].isin(dept_sel)
            & df["severity"].isin(sev_sel)
            & df["status"].isin(stat_sel)
        ]

    # Top KPI summary for filtered queue
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Routed Tickets", f"{len(df):,}", "Deduplicated incidents", emphasis="teal")
    with k2:
        p01 = int(df["priority"].isin(["P0", "P1"]).sum()) if len(df) else 0
        render_kpi_card("Urgent P0 / P1", f"{p01:,}", "2h–24h SLA response", emphasis="navy")
    with k3:
        rep_sum = int(df["report_count"].sum()) if len(df) else 0
        render_kpi_card("Consolidated Reports", f"{rep_sum:,}", "Multi-channel evidence", emphasis="teal")
    with k4:
        open_cnt = int((df["status"] == "Open").sum()) if len(df) else 0
        render_kpi_card("Open Tickets", f"{open_cnt:,}", "Simulated queue state", emphasis="navy")

    if len(df) == 0:
        render_empty_state("No action tickets match the selected filters.")
        return

    render_section_title("Prioritised Action Table")
    st.download_button(
        "Download Action Queue CSV",
        data=df.to_csv(index=False),
        file_name="voice_of_store_action_centre.csv",
        mime="text/csv",
    )

    cols = [
        "ticket_id",
        "priority",
        "week_start",
        "issue_type_id",
        "issue_type",
        "store_name",
        "region",
        "severity",
        "responsible_department",
        "report_count",
        "channels",
        "evidence_feedback_ids",
        "recommended_action",
        "status",
    ]
    st.dataframe(df[cols].head(300), width="stretch", hide_index=True)

    with st.expander("View Escalation Policy & Ownership Matrix", expanded=False):
        for title, desc in ESCALATION_POLICY_TEXT:
            st.markdown(f"- **{title}:** {desc}")

    render_section_title("Update Simulated Ticket Status")
    u1, u2, u3 = st.columns([1.4, 1.0, 0.8])
    with u1:
        tid = st.selectbox("Select Ticket ID", df["ticket_id"].head(100).tolist())
    with u2:
        new_st = st.selectbox("Action Status", ["Open", "Under Review", "Resolved"])
    with u3:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        if st.button("Update Status", width="stretch"):
            st.session_state["ticket_status_overrides"][tid] = new_st
            st.success(f"Updated simulated status for {tid} to {new_st}.")
            st.rerun()
