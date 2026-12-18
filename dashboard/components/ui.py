"""Reusable, strictly 3-color UI components for Voice-of-Store Engine."""
from __future__ import annotations

import html
from typing import Optional

import streamlit as st

from dashboard.styles.theme import NAVY, PRIORITY_STYLES, SEVERITY_STYLES, TEAL


def render_sidebar_brand() -> None:
    """Render minimal SVG logo and Voice-of-Store Engine brand block."""
    st.markdown(
        """
        <div class="vos-brand">
            <svg width="34" height="34" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                <rect width="36" height="36" rx="8" fill="#159A91"/>
                <path d="M9 12L14.5 24L18 16L21.5 24L27 12" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
            <div>
                <div class="vos-brand-title">Voice-of-Store Engine</div>
                <div class="vos-brand-sub">Saffron Retail Group &middot; R5</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str = "",
    scope_region: Optional[str] = None,
    scope_week: Optional[str] = None,
) -> None:
    """Render clean SaaS top header with optional subtitle and active scope pills."""
    pills = ""
    if scope_region or scope_week:
        pill_items = []
        if scope_region:
            pill_items.append(f'<span class="vos-scope-pill">Region: {html.escape(scope_region)}</span>')
        if scope_week:
            pill_items.append(f'<span class="vos-scope-pill">Window: {html.escape(scope_week)}</span>')
        pills = f'<div class="vos-scope-pills">{"".join(pill_items)}</div>'

    desc_html = (
        f'<div class="vos-page-desc">{html.escape(subtitle)}</div>' if subtitle and subtitle.strip() else ""
    )

    st.markdown(
        f'<div class="vos-top-header"><div><div class="vos-page-title">{html.escape(title)}</div>{desc_html}</div>{pills}</div>',
        unsafe_allow_html=True,
    )


def render_section_title(title: str) -> None:
    st.markdown(f'<div class="vos-section-title">{html.escape(title)}</div>', unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtext: str = "", emphasis: str = "teal") -> None:
    """Render a minimal KPI card using only #172B4D, #FFFFFF, and #159A91."""
    card_cls = "vos-kpi-card vos-kpi-card-navy" if emphasis == "navy" else "vos-kpi-card"
    sub_color = NAVY if emphasis == "navy" else TEAL
    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="vos-kpi-label">{html.escape(label)}</div>
            <div class="vos-kpi-value">{html.escape(value)}</div>
            <div class="vos-kpi-sub" style="color:{sub_color};">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge_html(label: str, bg: str, fg: str, border: str) -> str:
    return (
        f'<span class="vos-badge" style="background-color:{bg}; color:{fg}; border:1px solid {border};">'
        f"{html.escape(label)}</span>"
    )


def severity_badge(severity: str) -> str:
    s = str(severity).lower()
    st_cfg = SEVERITY_STYLES.get(s, SEVERITY_STYLES["low"])
    return badge_html(st_cfg["label"], st_cfg["bg"], st_cfg["fg"], st_cfg["border"])


def priority_badge(priority: str) -> str:
    p_cfg = PRIORITY_STYLES.get(str(priority), PRIORITY_STYLES["Monitor"])
    return badge_html(p_cfg["label"], p_cfg["bg"], p_cfg["fg"], p_cfg["border"])


def render_notice(text: str) -> None:
    st.markdown(f'<div class="vos-notice">{text}</div>', unsafe_allow_html=True)


def render_quote_box(feedback_id: str, channel: str, store_name: str, severity: str, text: str) -> None:
    st.markdown(
        f"""
        <div class="vos-quote-box">
            <strong>{html.escape(feedback_id)}</strong> &middot;
            <span>{html.escape(channel)}</span> &middot;
            <span>{html.escape(store_name)}</span> &middot;
            {severity_badge(severity)}<br/>
            <span style="color:#172B4D;">&ldquo;{html.escape(text)}&rdquo;</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(message: str) -> None:
    st.markdown(
        f"""
        <div class="vos-card vos-card-navy">
            <strong>No matching records</strong><br/>
            <span style="font-size:0.88rem; color:rgba(23,43,77,0.72);">{html.escape(message)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer(n_records: int, n_stores: int, n_weeks: int) -> None:
    st.markdown(
        f"""
        <div class="vos-footer">
            <span><strong>Voice-of-Store Engine</strong> &middot; Saffron Retail Group (RT-05)</span>
            <span>{n_records:,} feedback records &middot; {n_stores} stores &middot; {n_weeks} causal weeks &middot; Local ML inference</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
