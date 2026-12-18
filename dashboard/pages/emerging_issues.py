"""Page 3: Emerging Issues — causal store-level detection, history, and evidence inspection."""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.ui import (
    badge_html,
    render_empty_state,
    render_kpi_card,
    render_notice,
    render_page_header,
    render_quote_box,
    render_section_title,
)
from dashboard.styles.theme import NAVY, TEAL, WHITE, apply_chart_theme


def render(
    routed_df: pd.DataFrame,
    diag_flags: pd.DataFrame,
    taxonomy: pd.DataFrame,
    stores: pd.DataFrame,
    selected_region: str,
    selected_week: str,
) -> None:
    render_page_header(
        "Emerging Issues",
        "Causal store-level anomaly detector surfacing localized operational spikes before chain-wide escalation.",
        scope_region=selected_region,
        scope_week=selected_week,
    )

    if len(diag_flags) == 0:
        render_empty_state("No emerging issue flags detected.")
        return

    sm_map = stores.set_index("store_id").to_dict("index")
    tax_map = taxonomy.set_index("issue_type_id").to_dict("index")

    df_fl = diag_flags.copy()
    df_fl["region"] = df_fl["store_id"].map(lambda s: sm_map.get(s, {}).get("region", "Unknown"))
    df_fl["issue_type"] = df_fl["issue_type_id"].map(lambda t: tax_map.get(t, {}).get("issue_type", t))
    df_fl["policy_floor"] = df_fl["issue_type_id"].map(lambda t: tax_map.get(t, {}).get("policy_severity_floor", "low"))
    df_fl["owner"] = df_fl["issue_type_id"].map(lambda t: tax_map.get(t, {}).get("owner_function", ""))

    timeline_src = df_fl.copy()
    if selected_region != "All Regions":
        df_fl = df_fl[df_fl["region"] == selected_region]
        timeline_src = timeline_src[timeline_src["region"] == selected_region]
    if selected_week != "All Weeks":
        df_fl = df_fl[df_fl["as_of_week_start"] == selected_week]

    # Overview KPIs
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Detected Incidents", f"{len(df_fl):,}", "Within 3 flags/wk budget", emphasis="teal")
    with k2:
        n_stores = int(df_fl["store_id"].nunique()) if len(df_fl) else 0
        render_kpi_card("Stores Flagged", f"{n_stores:,}", "Store-level attribution", emphasis="navy")
    with k3:
        hi_fl = int((df_fl["policy_floor"] == "high").sum()) if len(df_fl) else 0
        render_kpi_card("High-Floor Alerts", f"{hi_fl:,}", "Safety, hygiene, contamination", emphasis="navy")
    with k4:
        avg_conf = f"{df_fl['confidence'].mean():.1%}" if len(df_fl) else "N/A"
        render_kpi_card("Mean Confidence", avg_conf, "2+ verified evidence IDs", emphasis="teal")

    with st.expander("How Causal Detection Works (No Future Data Leakage)", expanded=False):
        st.markdown(
            "1. **Causal Cutoff:** Each week `w` uses only feedback created on or before Sunday `23:59:59`.\n"
            "2. **Locality Attribution:** Reviews missing `store_id` are mapped via unique store locality names.\n"
            "3. **Uncontaminated Baseline:** Store expectations blend footfall-normalised peer rates with the store's median/trimmed history (excluding peak week).\n"
            "4. **Chain-Surge Control:** Trimmed chain-wide weekly ratios suppress chain-wide/seasonal spikes.\n"
            "5. **Evidence Gate:** Every flag cites at least 2 distinct feedback IDs from that store, week, and issue type."
        )

    # Incident History Timeline
    render_section_title("Incident History Timeline")
    tl = (
        timeline_src.groupby("as_of_week_start")
        .agg(
            Total_Flags=("store_id", "count"),
            High_Floor=("policy_floor", lambda s: int((s == "high").sum())),
        )
        .reset_index()
        .sort_values("as_of_week_start")
    )
    if len(tl):
        tl["Standard_Floor"] = tl["Total_Flags"] - tl["High_Floor"]
        fig_tl = go.Figure()
        fig_tl.add_trace(
            go.Bar(x=tl["as_of_week_start"], y=tl["High_Floor"], name="High-Floor Policy Alert", marker_color=NAVY)
        )
        fig_tl.add_trace(
            go.Bar(x=tl["as_of_week_start"], y=tl["Standard_Floor"], name="Operational Spike", marker_color=TEAL)
        )
        fig_tl.update_layout(barmode="stack")
        apply_chart_theme(fig_tl, height=260, show_legend=True)
        fig_tl.update_xaxes(title_text="Detection Week (Monday)")
        fig_tl.update_yaxes(title_text="Flags Raised")
        st.plotly_chart(fig_tl, width="stretch")

    if len(df_fl) == 0:
        render_empty_state("No emerging alerts match the selected Region / Week filter.")
        return

    df_fl_sorted = df_fl.sort_values(["as_of_week_start", "priority_score"], ascending=[False, False]).reset_index(drop=True)

    render_section_title("Store-Level Detection Table")
    d_col1, d_col2 = st.columns([2.2, 1.0])
    with d_col2:
        st.download_button(
            "Download Emerging Flags CSV",
            data=df_fl_sorted[
                [
                    "as_of_week_start",
                    "store_id",
                    "store_name",
                    "region",
                    "issue_type_id",
                    "issue_type",
                    "current_count",
                    "expected_baseline",
                    "growth_ratio",
                    "confidence",
                    "evidence_feedback_ids",
                ]
            ].to_csv(index=False),
            file_name="emerging_alerts_report.csv",
            mime="text/csv",
            width="stretch",
        )

    table_view = df_fl_sorted[
        [
            "as_of_week_start",
            "store_id",
            "store_name",
            "region",
            "issue_type_id",
            "issue_type",
            "current_count",
            "expected_baseline",
            "growth_ratio",
            "confidence",
            "evidence_feedback_ids",
        ]
    ].rename(
        columns={
            "as_of_week_start": "Detection Week",
            "store_id": "Store ID",
            "store_name": "Store",
            "region": "Region",
            "issue_type_id": "Code",
            "issue_type": "Issue Category",
            "current_count": "Count",
            "expected_baseline": "Baseline",
            "growth_ratio": "Growth (x)",
            "confidence": "Confidence",
            "evidence_feedback_ids": "Evidence IDs",
        }
    )
    st.dataframe(table_view, width="stretch", hide_index=True)

    # Clear Incident Detail View
    render_section_title("Incident Detail & Evidence View")
    df_fl_sorted["_label"] = (
        df_fl_sorted["as_of_week_start"]
        + " · "
        + df_fl_sorted["store_name"]
        + " ("
        + df_fl_sorted["store_id"]
        + ") — "
        + df_fl_sorted["issue_type_id"]
        + " "
        + df_fl_sorted["issue_type"]
    )
    sel_lbl = st.selectbox("Select Incident to inspect", df_fl_sorted["_label"].tolist())
    r = df_fl_sorted[df_fl_sorted["_label"] == sel_lbl].iloc[0]

    tier_badge = (
        badge_html(f"{r['issue_type_id']} · HIGH FLOOR", NAVY, WHITE, NAVY)
        if r["policy_floor"] == "high"
        else badge_html(f"{r['issue_type_id']} · STANDARD", TEAL, WHITE, TEAL)
    )
    st.markdown(
        f"""
        <div class="vos-card vos-card-accent">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    {tier_badge}
                    <strong style="font-size:1.05rem;">{html.escape(r['store_name'])}</strong>
                    <span style="color:rgba(23,43,77,0.68);">({html.escape(r['store_id'])} &middot; {html.escape(r['region'])} Region)</span>
                </div>
                <div style="font-size:0.84rem; color:#172B4D;">
                    <strong>Detection Week:</strong> {html.escape(r['as_of_week_start'])} &nbsp;|&nbsp;
                    <strong>Owner:</strong> {html.escape(r['owner'])}
                </div>
            </div>
            <div style="margin-top:0.55rem; font-size:0.9rem; color:#172B4D;">
                <strong>{html.escape(r['issue_type'])}</strong> &mdash;
                Weekly Count: <strong>{int(r['current_count'])}</strong> vs Expected Baseline: <strong>{float(r['expected_baseline']):.2f}</strong>
                (<strong>{float(r['growth_ratio']):.1f}&times;</strong> growth &middot;
                Confidence: <strong>{float(r['confidence']):.1%}</strong> &middot;
                Poisson Surprisal: <code>{float(r['surprisal']):.2f}</code> &middot;
                Channels: <strong>{int(r['channels'])}</strong>)
            </div>
            <div style="margin-top:0.45rem; font-size:0.82rem; color:rgba(23,43,77,0.75);">
                <strong>Evidence Feedback IDs:</strong> <code>{html.escape(str(r['evidence_feedback_ids']))}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fb_lookup = routed_df.set_index("feedback_id")
    ev_ids = [x.strip() for x in str(r["evidence_feedback_ids"]).split(";") if x.strip()]
    rec_action = ""
    for fid in ev_ids:
        if fid in fb_lookup.index:
            row_ev = fb_lookup.loc[fid]
            if isinstance(row_ev, pd.DataFrame):
                row_ev = row_ev.iloc[0]
            if not rec_action:
                rec_action = str(row_ev["recommended_action"])
            render_quote_box(
                fid,
                str(row_ev["channel"]),
                str(row_ev["store_name"]),
                str(row_ev["severity"]),
                str(row_ev["text"])[:280],
            )
    if rec_action:
        render_notice(f"<strong>Recommended Action ({html.escape(r['owner'])}):</strong> {html.escape(rec_action)}")
