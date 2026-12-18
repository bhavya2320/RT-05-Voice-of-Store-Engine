"""Regional weekly aggregation engine and one-page management brief generator."""
from __future__ import annotations

from typing import Optional

import pandas as pd

from FULL_CODE.routing.routing_engine import RECOMMENDED_ACTIONS
from FULL_CODE.utils.config import NON_ISSUE_TYPES, REGIONS, SEVERITIES


def _trend_arrow(cur: int, prev: Optional[int]) -> tuple[str, str]:
    if prev is None:
        return "—", "First week (no prior baseline)"
    diff = cur - prev
    if prev == 0:
        if cur == 0:
            return "→", "0 (flat)"
        return "↑", f"+{cur} vs 0 prior"
    pct = (diff / prev) * 100.0
    if pct >= 15.0:
        return "↑", f"+{diff} ({pct:+.0f}%)"
    if pct <= -15.0:
        return "↓", f"{diff} ({pct:+.0f}%)"
    return "→", f"{diff:+d} ({pct:+.0f}%)"


def build_regional_summary(
    routed_df: pd.DataFrame,
    region: str,
    week_start: Optional[str] = None,
    weeks_ordered: Optional[list[str]] = None,
    emerging_flags: Optional[pd.DataFrame] = None,
    stores: Optional[pd.DataFrame] = None,
) -> dict:
    """Compute genuine regional metrics, WoW trends, top 5 issues, and verbatim evidence quotes."""
    reg_df = routed_df[routed_df["region"] == region].copy()
    if week_start is not None:
        cur_df = reg_df[reg_df["week_start"] == week_start].copy()
        prev_week = None
        if weeks_ordered and week_start in weeks_ordered:
            idx = weeks_ordered.index(week_start)
            if idx > 0:
                prev_week = weeks_ordered[idx - 1]
        prev_df = reg_df[reg_df["week_start"] == prev_week].copy() if prev_week else pd.DataFrame(columns=reg_df.columns)
    else:
        cur_df = reg_df
        prev_week = None
        prev_df = pd.DataFrame(columns=reg_df.columns)

    total_fb = int(len(cur_df))
    actionable_fb = int((cur_df["actionable"] == 1).sum())
    non_actionable_fb = total_fb - actionable_fb
    hi_crit_fb = int(cur_df["severity"].isin(["high", "critical"]).sum())

    issues_only = cur_df[~cur_df["issue_type_id"].isin(NON_ISSUE_TYPES)].copy()
    prev_issues = prev_df[~prev_df["issue_type_id"].isin(NON_ISSUE_TYPES)].copy() if len(prev_df) else pd.DataFrame(columns=cur_df.columns)

    issue_dist = (
        issues_only.groupby(["issue_type_id", "issue_type", "responsible_department"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    sev_dist = {s: int((cur_df["severity"] == s).sum()) for s in SEVERITIES}
    dept_dist = (
        issues_only.groupby("responsible_department")
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    # Top 5 operational issues ranked by impact-weighted score (critical=4, high=3, medium=2, low=1)
    sev_weights = {"low": 1, "medium": 2, "high": 3, "critical": 4}
    top_issues: list[dict] = []
    if len(issues_only):
        issues_only["sev_w"] = issues_only["severity"].map(sev_weights).fillna(1)
        grp_top = (
            issues_only.groupby(["issue_type_id", "issue_type", "responsible_department"])
            .agg(
                count=("feedback_id", "count"),
                actionable_count=("actionable", "sum"),
                high_crit_count=("severity", lambda s: int(s.isin(["high", "critical"]).sum())),
                impact_score=("sev_w", "sum"),
                stores_affected=("effective_store_id", lambda s: len([x for x in set(s) if x])),
            )
            .reset_index()
            .sort_values(["impact_score", "high_crit_count", "count"], ascending=[False, False, False])
            .head(5)
        )
        for r in grp_top.itertuples(index=False):
            prev_cnt = int((prev_issues["issue_type_id"] == r.issue_type_id).sum()) if prev_week else None
            arrow, delta_str = _trend_arrow(int(r.count), prev_cnt)

            sub_rows = issues_only[issues_only["issue_type_id"] == r.issue_type_id].copy()
            sub_rows["sev_w"] = sub_rows["severity"].map(sev_weights).fillna(1)
            sub_rows = sub_rows.sort_values(["sev_w", "actionable", "feedback_id"], ascending=[False, False, True])
            quotes = [
                {
                    "feedback_id": qr.feedback_id,
                    "channel": qr.channel,
                    "store_name": qr.store_name,
                    "severity": qr.severity,
                    "text": str(qr.text)[:240],
                }
                for qr in sub_rows.head(2).itertuples(index=False)
            ]
            affected_store_names = sorted(
                {str(x) for x in sub_rows["store_name"].tolist() if x and "Unattributed" not in str(x)}
            )
            top_issues.append(
                {
                    "issue_type_id": r.issue_type_id,
                    "issue_type": r.issue_type,
                    "responsible_department": r.responsible_department,
                    "count": int(r.count),
                    "actionable_count": int(r.actionable_count),
                    "high_crit_count": int(r.high_crit_count),
                    "stores_affected": int(r.stores_affected),
                    "affected_store_names": affected_store_names[:6],
                    "trend_arrow": arrow,
                    "wow_delta": delta_str,
                    "recommended_action": RECOMMENDED_ACTIONS.get(r.issue_type_id, ""),
                    "evidence_quotes": quotes,
                }
            )

    # Affected stores table
    affected_stores_df = (
        issues_only[issues_only["effective_store_id"] != ""]
        .groupby(["effective_store_id", "store_name"])
        .agg(
            total_issues=("feedback_id", "count"),
            actionable_issues=("actionable", "sum"),
            high_critical=("severity", lambda s: int(s.isin(["high", "critical"]).sum())),
        )
        .reset_index()
        .sort_values(["high_critical", "actionable_issues", "total_issues"], ascending=[False, False, False])
    )

    # Emerging flags in this region
    reg_flags = pd.DataFrame()
    if emerging_flags is not None and len(emerging_flags) and stores is not None:
        sm_reg = stores[stores["region"] == region][["store_id", "store_name"]]
        reg_flags = emerging_flags.merge(sm_reg, on="store_id", how="inner")
        if week_start is not None:
            reg_flags = reg_flags[reg_flags["as_of_week_start"] == week_start]

    prev_total = int(len(prev_df)) if prev_week else None
    total_arrow, total_wow = _trend_arrow(total_fb, prev_total)
    prev_act = int((prev_df["actionable"] == 1).sum()) if prev_week else None
    act_arrow, act_wow = _trend_arrow(actionable_fb, prev_act)

    return {
        "region": region,
        "week_start": week_start or "All Weeks (26-week aggregate)",
        "prev_week_start": prev_week,
        "total_feedback": total_fb,
        "actionable_feedback": actionable_fb,
        "non_actionable_feedback": non_actionable_fb,
        "high_critical_feedback": hi_crit_fb,
        "total_trend_arrow": total_arrow,
        "total_wow": total_wow,
        "actionable_trend_arrow": act_arrow,
        "actionable_wow": act_wow,
        "issue_distribution": issue_dist,
        "severity_distribution": sev_dist,
        "department_distribution": dept_dist,
        "top_five_issues": top_issues,
        "affected_stores": affected_stores_df,
        "emerging_issues": reg_flags,
    }


def format_regional_brief_markdown(summary: dict) -> str:
    """Format a one-page weekly management brief in crisp Markdown for download or display."""
    lines = [
        f"# VOICE OF STORE — WEEKLY REGIONAL OPERATIONS BRIEF",
        f"**Region:** {summary['region']}  |  **Reporting Period:** {summary['week_start']}",
        "",
        "## Executive Snapshot",
        f"- **Total Feedback:** {summary['total_feedback']:,} ({summary['total_trend_arrow']} {summary['total_wow']})",
        f"- **Actionable Issues:** {summary['actionable_feedback']:,} ({summary['actionable_trend_arrow']} {summary['actionable_wow']})",
        f"- **Non-Actionable / Praise / Noise:** {summary['non_actionable_feedback']:,}",
        f"- **High & Critical Severity Records:** {summary['high_critical_feedback']:,}",
        f"- **Active Store-Level Emerging Alerts:** {len(summary['emerging_issues'])}",
        "",
        "## Top 5 Priority Operational Issues",
    ]

    if not summary["top_five_issues"]:
        lines.append("_No operational issues recorded for this selection._")
    else:
        for idx, item in enumerate(summary["top_five_issues"], start=1):
            stores_str = ", ".join(item["affected_store_names"]) or "Multiple / Digital"
            lines.extend(
                [
                    f"### {idx}. [{item['issue_type_id']}] {item['issue_type']} — {item['trend_arrow']} {item['wow_delta']}",
                    f"- **Responsible Owner:** {item['responsible_department']}  |  **Volume:** {item['count']} ({item['actionable_count']} actionable, {item['high_crit_count']} high/critical)",
                    f"- **Affected Stores ({item['stores_affected']}):** {stores_str}",
                    f"- **Recommended Action:** {item['recommended_action']}",
                    "- **Evidence Quotes:**",
                ]
            )
            for q in item["evidence_quotes"]:
                lines.append(f"  - `{q['feedback_id']}` ({q['channel']}, {q['store_name']}, **{q['severity']}**): \"{q['text']}\"")
            lines.append("")

    if len(summary["emerging_issues"]):
        lines.append("## Store-Level Emerging Alerts")
        for er in summary["emerging_issues"].itertuples(index=False):
            lines.append(
                f"- **{er.store_name}** (`{er.store_id}`) — `{er.issue_type_id}` | Confidence: {float(er.confidence):.0%} | Evidence: `{er.evidence_feedback_ids}`"
            )
        lines.append("")

    lines.append("---")
    lines.append("_Generated automatically by the R5 Voice-of-Store Engine from verified dataset records._")
    return "\n".join(lines)


def build_all_regional_summaries(
    routed_df: pd.DataFrame,
    week_start: Optional[str],
    weeks_ordered: list[str],
    emerging_flags: pd.DataFrame,
    stores: pd.DataFrame,
) -> dict[str, dict]:
    """Generate summaries for all 5 official regions."""
    return {
        reg: build_regional_summary(
            routed_df=routed_df,
            region=reg,
            week_start=week_start,
            weeks_ordered=weeks_ordered,
            emerging_flags=emerging_flags,
            stores=stores,
        )
        for reg in REGIONS
    }
