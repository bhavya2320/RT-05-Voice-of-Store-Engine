"""Page 1: Executive Overview — strict 3-color enterprise SaaS layout."""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from FULL_CODE.analytics.metrics import compute_executive_kpis, compute_regional_health_table
from FULL_CODE.utils.config import NON_ISSUE_TYPES
from dashboard.components.ui import (
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_section_title,
    severity_badge,
)
from dashboard.styles.theme import NAVY, NAVY_20, NAVY_45, TEAL, TEAL_45, apply_chart_theme


def render(
    routed_df: pd.DataFrame,
    emerging_flags: pd.DataFrame,
    stores: pd.DataFrame,
    selected_region: str,
    selected_week: str,
) -> None:
    render_page_header(
        "Executive Overview",
        "",
        scope_region=selected_region,
        scope_week=selected_week,
    )

    df = routed_df.copy()
    fl = emerging_flags.copy()
    if selected_region != "All Regions":
        reg_stores = set(stores[stores["region"] == selected_region]["store_id"].str.upper())
        df = df[df["region"] == selected_region]
        fl = fl[fl["store_id"].str.upper().isin(reg_stores)]
    if selected_week != "All Weeks":
        df = df[df["week_start"] == selected_week]
        fl = fl[fl["as_of_week_start"] == selected_week]

    if len(df) == 0:
        render_empty_state("No feedback records match the current Region and Reporting Week filters.")
        return

    kpis = compute_executive_kpis(df, fl)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Feedback Volume",
            f"{kpis['total_feedback']:,}",
            f"{kpis['affected_stores']} of {len(stores)} stores active",
            emphasis="navy",
        )
    with c2:
        render_kpi_card(
            "Critical & High Issues",
            f"{kpis['high_critical_issues']:,}",
            f"{kpis['critical_issues']:,} critical harm alerts",
            emphasis="navy",
        )
    with c3:
        render_kpi_card(
            "Emerging Incidents",
            f"{kpis['emerging_alerts']:,}",
            "Causal store-level flags",
            emphasis="teal",
        )
    with c4:
        render_kpi_card(
            "Actionable Feedback",
            f"{kpis['actionable_rate']:.1%}",
            f"{kpis['actionable_feedback']:,} routable issues",
            emphasis="teal",
        )

    # Row 1: Issue Trends & Severity Distribution
    col_t, col_s = st.columns([1.45, 1.0])
    with col_t:
        render_section_title("Weekly Issue Trends")
        trend = (
            df.groupby("week_start")
            .agg(
                Total=("feedback_id", "count"),
                Actionable=("actionable", "sum"),
                High_Critical=("severity", lambda s: int(s.isin(["high", "critical"]).sum())),
            )
            .reset_index()
            .sort_values("week_start")
        )
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=trend["week_start"],
                y=trend["Total"],
                mode="lines+markers",
                name="Total Feedback",
                line=dict(color=NAVY, width=2.4),
                marker=dict(color=NAVY, size=5),
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=trend["week_start"],
                y=trend["Actionable"],
                mode="lines+markers",
                name="Actionable",
                line=dict(color=TEAL, width=2.4),
                marker=dict(color=TEAL, size=5),
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=trend["week_start"],
                y=trend["High_Critical"],
                mode="lines+markers",
                name="High & Critical",
                line=dict(color=NAVY_45, width=2, dash="dot"),
                marker=dict(color=NAVY_45, size=5),
            )
        )
        apply_chart_theme(fig_trend, height=310, show_legend=True)
        fig_trend.update_xaxes(title_text="Week Start")
        fig_trend.update_yaxes(title_text="Records")
        st.plotly_chart(fig_trend, width="stretch")

    with col_s:
        render_section_title("Severity Distribution")
        sev_order = ["critical", "high", "medium", "low"]
        sev_counts = [int((df["severity"] == s).sum()) for s in sev_order]
        sev_labels = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
        sev_colors = [NAVY, TEAL, TEAL_45, NAVY_20]
        fig_sev = go.Figure(
            go.Bar(
                x=sev_counts[::-1],
                y=sev_labels[::-1],
                orientation="h",
                marker_color=sev_colors[::-1],
                text=[f"{v:,}" for v in sev_counts[::-1]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        apply_chart_theme(fig_sev, height=310, show_legend=False)
        fig_sev.update_xaxes(title_text="Feedback Count")
        fig_sev.update_yaxes(title_text="")
        st.plotly_chart(fig_sev, width="stretch")

    # Row 2: Regional Performance Comparison & Table
    render_section_title("Regional Performance")
    health = compute_regional_health_table(
        routed_df if selected_week == "All Weeks" else routed_df[routed_df["week_start"] == selected_week],
        emerging_flags if selected_week == "All Weeks" else emerging_flags[emerging_flags["as_of_week_start"] == selected_week],
        stores,
    )
    r_chart, r_table = st.columns([1.05, 1.35])
    with r_chart:
        fig_reg = go.Figure()
        fig_reg.add_trace(
            go.Bar(
                x=health["Region"],
                y=health["Total Feedback"],
                name="Total Feedback",
                marker_color=NAVY,
            )
        )
        fig_reg.add_trace(
            go.Bar(
                x=health["Region"],
                y=health["Actionable"],
                name="Actionable",
                marker_color=TEAL,
            )
        )
        fig_reg.update_layout(barmode="group")
        apply_chart_theme(fig_reg, height=290, show_legend=True)
        fig_reg.update_xaxes(title_text="Region")
        fig_reg.update_yaxes(title_text="Volume")
        st.plotly_chart(fig_reg, width="stretch")

    with r_table:
        st.dataframe(health, width="stretch", hide_index=True)

    # Row 3: Important Insights & Recent Activity
    col_in, col_act = st.columns([1.0, 1.2])
    with col_in:
        render_section_title("Important Insights")
        issues_only = df[~df["issue_type_id"].isin(NON_ISSUE_TYPES)]
        top_issue_str = "No operational issues in selection"
        if len(issues_only):
            ti = issues_only["issue_type"].value_counts().head(1)
            top_issue_str = f"{ti.index[0]} ({int(ti.iloc[0]):,} reports)"

        top_ch = df["channel"].value_counts().head(1)
        top_ch_str = f"{top_ch.index[0]} ({int(top_ch.iloc[0]):,} records)" if len(top_ch) else "N/A"
        top_reg_row = health.sort_values("Actionable", ascending=False).iloc[0]

        insights = [
            ("Top Operational Driver", top_issue_str),
            ("Highest Actionable Volume Region", f"{top_reg_row['Region']} ({int(top_reg_row['Actionable']):,} actionable · {int(top_reg_row['Emerging Alerts'])} alerts)"),
            ("Dominant Feedback Channel", top_ch_str),
            ("Critical Safety & Harm Share", f"{kpis['critical_issues']:,} critical records requiring immediate escalation"),
        ]
        for lbl, val in insights:
            st.markdown(
                f"""
                <div class="vos-card vos-card-accent" style="padding:0.75rem 1rem; margin-bottom:0.6rem;">
                    <div style="font-size:0.74rem; text-transform:uppercase; letter-spacing:0.05em; color:rgba(23,43,77,0.65); font-weight:600;">{html.escape(lbl)}</div>
                    <div style="font-size:0.93rem; font-weight:600; color:#172B4D; margin-top:0.15rem;">{html.escape(val)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_act:
        render_section_title("Recent High-Priority Activity")
        recent = (
            df[df["actionable"] == 1]
            .sort_values(["created_dt", "feedback_id"], ascending=[False, True])
            .head(5)
        )
        if len(recent) == 0:
            render_empty_state("No recent actionable activity in this selection.")
        else:
            for r in recent.itertuples(index=False):
                snippet = str(r.text)[:150] + ("..." if len(str(r.text)) > 150 else "")
                st.markdown(
                    f"""
                    <div class="vos-card" style="padding:0.72rem 0.95rem; margin-bottom:0.55rem;">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem;">
                            <div>
                                {severity_badge(r.severity)}
                                <strong>{html.escape(r.issue_type_id)} · {html.escape(r.issue_type)}</strong>
                            </div>
                            <span style="font-size:0.76rem; color:rgba(23,43,77,0.65);">{html.escape(str(r.created_at)[:10])} &middot; {html.escape(r.store_name)}</span>
                        </div>
                        <div style="font-size:0.84rem; color:rgba(23,43,77,0.82); margin-top:0.3rem;">
                            <code>{html.escape(r.feedback_id)}</code> ({html.escape(r.responsible_department)}): &ldquo;{html.escape(snippet)}&rdquo;
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
