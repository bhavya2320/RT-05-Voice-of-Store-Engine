"""Strict 3-color enterprise SaaS design system for Voice-of-Store Engine.

Approved palette ONLY:
- Primary Navy: #172B4D
- White:        #FFFFFF
- Accent Teal:  #159A91
All tints, borders, and chart secondary fills are strictly opacity variations
of these three colors. No other hues or gradients are permitted.
"""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

NAVY = "#172B4D"
WHITE = "#FFFFFF"
TEAL = "#159A91"

NAVY_80 = "rgba(23, 43, 77, 0.80)"
NAVY_65 = "rgba(23, 43, 77, 0.65)"
NAVY_45 = "rgba(23, 43, 77, 0.45)"
NAVY_20 = "rgba(23, 43, 77, 0.20)"
NAVY_12 = "rgba(23, 43, 77, 0.12)"
NAVY_05 = "rgba(23, 43, 77, 0.05)"

TEAL_70 = "rgba(21, 154, 145, 0.70)"
TEAL_45 = "rgba(21, 154, 145, 0.45)"
TEAL_15 = "rgba(21, 154, 145, 0.15)"
TEAL_08 = "rgba(21, 154, 145, 0.08)"

PALETTE = {
    "navy": NAVY,
    "white": WHITE,
    "teal": TEAL,
    "navy_soft": NAVY_45,
    "teal_soft": TEAL_45,
    "border": NAVY_12,
    "surface_tint": NAVY_05,
}

# Strict 3-color semantic mapping (distinguished by shade/opacity + explicit text labels)
SEVERITY_STYLES = {
    "critical": {"bg": NAVY, "fg": WHITE, "border": NAVY, "label": "CRITICAL [!]"},
    "high": {"bg": TEAL, "fg": WHITE, "border": TEAL, "label": "HIGH"},
    "medium": {"bg": TEAL_15, "fg": NAVY, "border": TEAL, "label": "MEDIUM"},
    "low": {"bg": NAVY_05, "fg": NAVY, "border": NAVY_20, "label": "LOW"},
}

PRIORITY_STYLES = {
    "P0": {"bg": NAVY, "fg": WHITE, "border": NAVY, "label": "P0 · IMMEDIATE"},
    "P1": {"bg": TEAL, "fg": WHITE, "border": TEAL, "label": "P1 · URGENT"},
    "P2": {"bg": TEAL_15, "fg": NAVY, "border": TEAL, "label": "P2 · STANDARD"},
    "P3": {"bg": NAVY_05, "fg": NAVY, "border": NAVY_20, "label": "P3 · DIGEST"},
    "Monitor": {"bg": WHITE, "fg": NAVY_65, "border": NAVY_20, "label": "MONITOR"},
}


def apply_chart_theme(fig: go.Figure, height: int = 320, show_legend: bool = True) -> go.Figure:
    """Apply strict 3-color (#172B4D, #FFFFFF, #159A91) SaaS styling to any Plotly figure."""
    fig.update_layout(
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", color=NAVY, size=12),
        height=height,
        margin=dict(l=12, r=12, t=28, b=12),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor=WHITE,
            font=dict(color=NAVY, size=11),
        ),
        hoverlabel=dict(bgcolor=NAVY, font_color=WHITE, bordercolor=TEAL),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=NAVY_20,
        tickfont=dict(color=NAVY, size=11),
        title_font=dict(color=NAVY, size=12),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(23, 43, 77, 0.08)",
        linecolor=NAVY_20,
        tickfont=dict(color=NAVY, size=11),
        title_font=dict(color=NAVY, size=12),
    )
    return fig


def inject_theme_css() -> None:
    """Inject responsive, strictly 3-color enterprise SaaS CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --vos-navy: #172B4D;
            --vos-white: #FFFFFF;
            --vos-teal: #159A91;
            --vos-border: rgba(23, 43, 77, 0.12);
            --vos-tint: rgba(23, 43, 77, 0.04);
            --vos-teal-tint: rgba(21, 154, 145, 0.09);
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: #172B4D;
        }

        .stApp {
            background-color: #FFFFFF;
            color: #172B4D;
            overflow-x: hidden;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.25rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1440px;
        }

        /* Sidebar: solid Primary Navy (#172B4D), White text, Accent Teal (#159A91) active items */
        section[data-testid="stSidebar"] {
            background-color: #172B4D !important;
            color: #FFFFFF !important;
            border-right: 1px solid rgba(255, 255, 255, 0.12);
        }

        section[data-testid="stSidebar"] * {
            color: #FFFFFF;
        }

        section[data-testid="stSidebar"] hr {
            border-color: rgba(255, 255, 255, 0.16) !important;
            margin: 0.9rem 0;
        }

        section[data-testid="stSidebar"] .stRadio > label,
        section[data-testid="stSidebar"] .stSelectbox > label {
            color: rgba(255, 255, 255, 0.72) !important;
            font-size: 0.72rem !important;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            font-weight: 600 !important;
            margin-bottom: 0.35rem;
        }

        /* Sidebar navigation radio pill styling */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.25rem;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background-color: transparent;
            border-radius: 8px;
            padding: 0.52rem 0.75rem;
            margin: 0 !important;
            cursor: pointer;
            transition: background-color 0.15s ease;
            border: 1px solid transparent;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background-color: rgba(255, 255, 255, 0.08);
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background-color: #159A91 !important;
            border-color: #159A91 !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) * {
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }

        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
            background-color: rgba(255, 255, 255, 0.08) !important;
            border: 1px solid rgba(255, 255, 255, 0.20) !important;
            color: #FFFFFF !important;
            border-radius: 8px;
        }

        section[data-testid="stSidebar"] button {
            background-color: #159A91 !important;
            color: #FFFFFF !important;
            border: 1px solid #159A91 !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            min-height: 40px;
        }

        section[data-testid="stSidebar"] button:hover {
            background-color: rgba(21, 154, 145, 0.85) !important;
        }

        /* Main canvas buttons & inputs */
        .stButton > button,
        .stDownloadButton > button {
            background-color: #159A91 !important;
            color: #FFFFFF !important;
            border: 1px solid #159A91 !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            min-height: 40px;
            padding: 0.45rem 1rem !important;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            background-color: #172B4D !important;
            border-color: #172B4D !important;
            color: #FFFFFF !important;
        }

        div[data-baseweb="select"] > div,
        .stTextInput input,
        .stNumberInput input {
            border-radius: 8px !important;
            border-color: rgba(23, 43, 77, 0.20) !important;
            color: #172B4D !important;
            background-color: #FFFFFF !important;
        }

        /* Multiselect tags strictly Teal */
        span[data-baseweb="tag"] {
            background-color: #159A91 !important;
            color: #FFFFFF !important;
            border-radius: 6px !important;
        }

        /* Brand block in sidebar */
        .vos-brand {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.25rem 0 1rem 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.16);
            margin-bottom: 1rem;
        }

        .vos-brand-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #FFFFFF !important;
            line-height: 1.2;
            letter-spacing: -0.01em;
        }

        .vos-brand-sub {
            font-size: 0.72rem;
            color: rgba(255, 255, 255, 0.72) !important;
            margin-top: 0.15rem;
            font-weight: 500;
        }

        /* Top Page Header */
        .vos-top-header {
            background-color: #FFFFFF;
            border: 1px solid rgba(23, 43, 77, 0.12);
            border-left: 4px solid #159A91;
            border-radius: 10px;
            padding: 1rem 1.3rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 2px 6px rgba(23, 43, 77, 0.04);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
        }

        .vos-page-title {
            font-size: 1.35rem;
            font-weight: 700;
            color: #172B4D;
            margin: 0;
            letter-spacing: -0.015em;
        }

        .vos-page-desc {
            font-size: 0.88rem;
            color: rgba(23, 43, 77, 0.72);
            margin: 0.2rem 0 0 0;
        }

        .vos-scope-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
        }

        .vos-scope-pill {
            font-size: 0.75rem;
            font-weight: 600;
            color: #172B4D;
            background-color: rgba(21, 154, 145, 0.10);
            border: 1px solid rgba(21, 154, 145, 0.35);
            border-radius: 9999px;
            padding: 0.25rem 0.65rem;
        }

        /* Section titles */
        .vos-section-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #172B4D;
            margin: 0.85rem 0 0.5rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid rgba(23, 43, 77, 0.10);
        }

        /* KPI Cards */
        .vos-kpi-card {
            background-color: #FFFFFF;
            border: 1px solid rgba(23, 43, 77, 0.12);
            border-top: 3px solid #159A91;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 2px 6px rgba(23, 43, 77, 0.04);
            height: 100%;
            margin-bottom: 0.5rem;
        }

        .vos-kpi-card-navy {
            border-top-color: #172B4D;
        }

        .vos-kpi-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: rgba(23, 43, 77, 0.65);
            font-weight: 600;
            margin-bottom: 0.3rem;
        }

        .vos-kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #172B4D;
            line-height: 1.15;
        }

        .vos-kpi-sub {
            font-size: 0.78rem;
            color: #159A91;
            margin-top: 0.3rem;
            font-weight: 600;
        }

        /* Surface Cards (Insights, Incidents, Detail Panels) */
        .vos-card {
            background-color: #FFFFFF;
            border: 1px solid rgba(23, 43, 77, 0.12);
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 2px 6px rgba(23, 43, 77, 0.04);
        }

        .vos-card-accent {
            border-left: 4px solid #159A91;
        }

        .vos-card-navy {
            border-left: 4px solid #172B4D;
        }

        .vos-quote-box {
            background-color: rgba(23, 43, 77, 0.03);
            border: 1px solid rgba(23, 43, 77, 0.10);
            border-left: 3px solid #159A91;
            border-radius: 8px;
            padding: 0.65rem 0.9rem;
            margin: 0.4rem 0;
            font-size: 0.86rem;
            color: #172B4D;
        }

        .vos-badge {
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 9999px;
            font-size: 0.71rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            margin-right: 0.35rem;
        }

        .vos-notice {
            background-color: rgba(21, 154, 145, 0.08);
            border: 1px solid rgba(21, 154, 145, 0.30);
            border-left: 4px solid #159A91;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            font-size: 0.86rem;
            color: #172B4D;
            margin-bottom: 0.9rem;
        }

        .vos-footer {
            margin-top: 2rem;
            padding-top: 0.85rem;
            border-top: 1px solid rgba(23, 43, 77, 0.12);
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            font-size: 0.76rem;
            color: rgba(23, 43, 77, 0.65);
        }

        div[data-testid="stDataFrame"] {
            border-radius: 10px;
            border: 1px solid rgba(23, 43, 77, 0.12);
            background-color: #FFFFFF;
            overflow-x: auto;
        }

        div[data-testid="stExpander"] {
            border: 1px solid rgba(23, 43, 77, 0.12) !important;
            border-radius: 10px !important;
            background-color: #FFFFFF !important;
        }

        /* Login card container (all elements arranged cleanly in one visible bordered box) */
        div[data-testid="stVerticalBlock"].st-key-vos_login_box {
            max-width: 460px;
            width: 100%;
            align-self: center;
            margin: 1.75rem auto 1.5rem auto !important;
            background-color: #FFFFFF !important;
            border: 1px solid rgba(23, 43, 77, 0.16) !important;
            border-top: 4px solid #159A91 !important;
            border-radius: 12px !important;
            padding: 1.65rem 1.75rem 1.65rem 1.75rem !important;
            box-shadow: 0 8px 24px rgba(23, 43, 77, 0.08) !important;
            gap: 0.75rem;
        }

        .vos-login-header {
            padding-bottom: 0.9rem;
            margin-bottom: 0.25rem;
            border-bottom: 1px solid rgba(23, 43, 77, 0.10);
        }

        .vos-login-brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.7rem;
        }

        .vos-login-title {
            font-size: 1.35rem;
            font-weight: 700;
            color: #172B4D;
            line-height: 1.2;
        }

        .vos-login-org {
            font-size: 0.76rem;
            color: #159A91;
            font-weight: 600;
            margin-top: 0.1rem;
        }

        .vos-login-sub {
            font-size: 0.85rem;
            color: rgba(23, 43, 77, 0.72);
            margin-top: 0.25rem;
            line-height: 1.45;
        }

        div[data-testid="stVerticalBlock"].st-key-vos_login_box div[data-baseweb="input"] {
            border: 1px solid rgba(23, 43, 77, 0.22) !important;
            border-radius: 8px !important;
            background-color: #FFFFFF !important;
        }

        div[data-testid="stVerticalBlock"].st-key-vos_login_box div[data-baseweb="input"]:focus-within {
            border-color: #159A91 !important;
            box-shadow: 0 0 0 2px rgba(21, 154, 145, 0.16) !important;
        }

        div[data-testid="stVerticalBlock"].st-key-vos_login_box div[data-testid="stCheckbox"] {
            margin-top: -0.2rem;
            margin-bottom: 0.35rem;
        }

        div[data-testid="stVerticalBlock"].st-key-vos_login_box div[data-testid="stCheckbox"] label {
            font-size: 0.86rem;
            color: #172B4D;
            font-weight: 500;
        }

        .vos-user-chip {
            background-color: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 8px;
            padding: 0.55rem 0.7rem;
            margin-bottom: 0.6rem;
            font-size: 0.8rem;
        }

        /* Responsive adjustments for tablet & mobile */
        @media (max-width: 1024px) {
            .block-container {
                padding-left: 1.15rem;
                padding-right: 1.15rem;
                padding-top: 1.1rem;
            }
            .vos-kpi-value {
                font-size: 1.45rem;
            }
        }

        @media (max-width: 640px) {
            .block-container {
                padding-left: 0.75rem;
                padding-right: 0.75rem;
            }
            .vos-top-header {
                padding: 0.85rem 1rem;
            }
            .vos-page-title {
                font-size: 1.15rem;
            }
            div[data-testid="stHorizontalBlock"] {
                flex-direction: column !important;
                gap: 0.6rem !important;
            }
            div[data-testid="stColumn"] {
                width: 100% !important;
                flex: 1 1 100% !important;
            }
            div[data-testid="stVerticalBlock"].st-key-vos_login_box {
                margin: 0.75rem auto 1rem auto !important;
                padding: 1.35rem 1.2rem 1.25rem 1.2rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
