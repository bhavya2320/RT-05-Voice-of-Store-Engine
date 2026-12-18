"""Page 4: Regional Intelligence — 5-region comparison, store trends, insights, and weekly brief."""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from FULL_CODE.analytics.metrics import compute_regional_health_table
from FULL_CODE.reporting.regional_reports import (
    build_regional_summary,
    format_regional_brief_markdown,
)
from FULL_CODE.utils.config import REGIONS
from dashboard.components.ui import (
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_quote_box,
    render_section_title,
)
from dashboard.styles.theme import NAVY, TEAL, apply_chart_theme


def render(
    routed_df: pd.DataFrame,
    emerging_flags: pd.DataFrame,
    stores: pd.DataFrame,
    weeks_ordered: list[str],
    default_region: str,
    selected_week: str,
) -> None:
    render_page_header(
        "Regional Intelligence",
        "Cross-region performance comparison, issue distributions, store-level trends, and weekly management briefs.",
        scope_region=default_region,
        scope_week=selected_week,
    )

    c_sel1, c_sel2 = st.columns([1.0, 1.0])
    with c_sel1:
        reg_idx = REGIONS.index(default_region) if default_region in REGIONS else 0
        region = st.selectbox("Select Focus Region", REGIONS, index=reg_idx)
    with c_sel2:
        wk_opts = ["All Weeks"] + weeks_ordered
        wk_idx = wk_opts.index(selected_week) if selected_week in wk_opts else 0
        wk_choice = st.selectbox("Reporting Week", wk_opts, index=wk_idx)

    wk_arg = None if wk_choice == "All Weeks" else wk_choice

    # Cross-Region Comparison across all 5 official regions
    render_section_title("Regional Performance Comparison (North, South, East, West, Central)")
    health_all = compute_regional_health_table(
        routed_df if wk_arg is None else routed_df[routed_df["week_start"] == wk_arg],
        emerging_flags if wk_arg is None else emerging_flags[emerging_flags["as_of_week_start"] == wk_arg],
        stores,
    )
    cmp_c1, cmp_c2 = st.columns([1.05, 1.35])
    with cmp_c1:
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(x=health_all["Region"], y=health_all["Actionable"], name="Actionable", marker_color=TEAL))
        fig_cmp.add_trace(go.Bar(x=health_all["Region"], y=health_all["High / Critical"], name="High & Critical", marker_color=NAVY))
        fig_cmp.update_layout(barmode="group")
        apply_chart_theme(fig_cmp, height=270, show_legend=True)
        fig_cmp.update_xaxes(title_text="Region")
        fig_cmp.update_yaxes(title_text="Issues")
        st.plotly_chart(fig_cmp, width="stretch")
    with cmp_c2:
        st.dataframe(health_all, width="stretch", hide_index=True)

    # Focus Region Deep-Dive
    summary = build_regional_summary(
        routed_df=routed_df,
        region=region,
        week_start=wk_arg,
        weeks_ordered=weeks_ordered,
        emerging_flags=emerging_flags,
        stores=stores,
    )

    render_section_title(f"{region} Region Snapshot ({summary['week_start']})")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Regional Feedback",
            f"{summary['total_feedback']:,}",
            f"{summary['total_trend_arrow']} {summary['total_wow']}",
            emphasis="navy",
        )
    with k2:
        render_kpi_card(
            "Actionable Issues",
            f"{summary['actionable_feedback']:,}",
            f"{summary['actionable_trend_arrow']} {summary['actionable_wow']}",
            emphasis="teal",
        )
    with k3:
        render_kpi_card(
            "High & Critical",
            f"{summary['high_critical_feedback']:,}",
            "Immediate & 24h SLA",
            emphasis="navy",
        )
    with k4:
        render_kpi_card(
            "Emerging Alerts",
            f"{len(summary['emerging_issues'])}",
            f"Active in {region}",
            emphasis="teal",
        )

    # Issue Distribution, Department Mix & Weekly Trend
    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        render_section_title("Issue Distribution (Top 6)")
        idist = summary["issue_distribution"].head(6)
        if len(idist):
            idist_s = idist.sort_values("count", ascending=True)
            fig_id = go.Figure(
                go.Bar(
                    x=idist_s["count"],
                    y=idist_s["issue_type_id"] + " · " + idist_s["issue_type"].str.slice(0, 22),
                    orientation="h",
                    marker_color=NAVY,
                    text=idist_s["count"],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            apply_chart_theme(fig_id, height=280, show_legend=False)
            fig_id.update_xaxes(title_text="Volume")
            st.plotly_chart(fig_id, width="stretch")
        else:
            render_empty_state("No operational issues in this selection.")

    with ch2:
        render_section_title("Department Load & Severity")
        dept_df = summary["department_distribution"]
        if len(dept_df):
            dept_s = dept_df.sort_values("count", ascending=True)
            fig_d = go.Figure(
                go.Bar(
                    x=dept_s["count"],
                    y=dept_s["responsible_department"],
                    orientation="h",
                    marker_color=TEAL,
                    text=dept_s["count"],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            apply_chart_theme(fig_d, height=280, show_legend=False)
            fig_d.update_xaxes(title_text="Issues Routed")
            st.plotly_chart(fig_d, width="stretch")
        else:
            render_empty_state("No department records.")

    with ch3:
        render_section_title("Regional Weekly Trend")
        reg_hist = (
            routed_df[routed_df["region"] == region]
            .groupby("week_start")
            .agg(Actionable=("actionable", "sum"), Total=("feedback_id", "count"))
            .reset_index()
            .sort_values("week_start")
        )
        if len(reg_hist):
            fig_t = go.Figure()
            fig_t.add_trace(
                go.Scatter(x=reg_hist["week_start"], y=reg_hist["Total"], mode="lines+markers", name="Total", line=dict(color=NAVY, width=2.2))
            )
            fig_t.add_trace(
                go.Scatter(x=reg_hist["week_start"], y=reg_hist["Actionable"], mode="lines+markers", name="Actionable", line=dict(color=TEAL, width=2.2))
            )
            apply_chart_theme(fig_t, height=280, show_legend=True)
            fig_t.update_xaxes(title_text="Week Start")
            fig_t.update_yaxes(title_text="Records")
            st.plotly_chart(fig_t, width="stretch")
        else:
            render_empty_state("No trend data.")

    # Store-level trends & Regional insights
    col_st, col_in = st.columns([1.25, 1.0])
    with col_st:
        render_section_title("Store-Level Performance & Trends")
        if len(summary["affected_stores"]):
            st.dataframe(summary["affected_stores"], width="stretch", hide_index=True)
        else:
            render_empty_state("No store-level issues in this selection.")

    with col_in:
        render_section_title("Regional Insights")
        top_st = (
            summary["affected_stores"].iloc[0]["store_name"] + f" ({int(summary['affected_stores'].iloc[0]['actionable_issues'])} actionable)"
            if len(summary["affected_stores"])
            else "N/A"
        )
        top_dept = (
            summary["department_distribution"].iloc[0]["responsible_department"]
            + f" ({int(summary['department_distribution'].iloc[0]['count'])} records)"
            if len(summary["department_distribution"])
            else "N/A"
        )
        top_it = (
            f"{summary['top_five_issues'][0]['issue_type']} ({summary['top_five_issues'][0]['trend_arrow']} {summary['top_five_issues'][0]['wow_delta']})"
            if summary["top_five_issues"]
            else "None"
        )
        for lbl, val in [
            ("Leading Priority Issue", top_it),
            ("Highest-Volume Store", top_st),
            ("Primary Owning Department", top_dept),
            ("Severity Mix", f"Critical: {summary['severity_distribution']['critical']} · High: {summary['severity_distribution']['high']} · Medium: {summary['severity_distribution']['medium']} · Low: {summary['severity_distribution']['low']}"),
        ]:
            st.markdown(
                f"""
                <div class="vos-card vos-card-navy" style="padding:0.7rem 0.95rem; margin-bottom:0.55rem;">
                    <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.05em; color:rgba(23,43,77,0.65); font-weight:600;">{html.escape(lbl)}</div>
                    <div style="font-size:0.9rem; font-weight:600; color:#172B4D; margin-top:0.15rem;">{html.escape(val)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Top 5 Issues with Verbatim Evidence
    render_section_title(f"Top 5 Priority Issues & Evidence — {region}")
    if not summary["top_five_issues"]:
        render_empty_state("No operational issues found for this region & week.")
    else:
        for idx, item in enumerate(summary["top_five_issues"], start=1):
            with st.expander(
                f"#{idx} [{item['issue_type_id']}] {item['issue_type']} — {item['count']} reports "
                f"({item['trend_arrow']} {item['wow_delta']}) · Owner: {item['responsible_department']}",
                expanded=(idx == 1),
            ):
                st.markdown(
                    f"- **Actionable:** `{item['actionable_count']}` &nbsp;|&nbsp; "
                    f"**High/Critical:** `{item['high_crit_count']}` &nbsp;|&nbsp; "
                    f"**Stores Affected ({item['stores_affected']}):** {', '.join(item['affected_store_names']) or 'Digital / Pan-Chain'}\n"
                    f"- **Recommended Action:** {item['recommended_action']}"
                )
                for q in item["evidence_quotes"]:
                    render_quote_box(
                        q["feedback_id"], q["channel"], q["store_name"], q["severity"], q["text"]
                    )

    # Weekly Regional Report
    render_section_title("Weekly Regional Report")
    brief_md = format_regional_brief_markdown(summary)
    st.download_button(
        f"Download {region} Weekly Report (.md)",
        data=brief_md,
        file_name=f"regional_brief_{region.lower()}_{(wk_arg or 'all_weeks')}.md",
        mime="text/markdown",
    )
    st.markdown(f'<div class="vos-card vos-card-accent">', unsafe_allow_html=True)
    st.markdown(brief_md)
    st.markdown("</div>", unsafe_allow_html=True)
