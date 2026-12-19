"""Duplicate Listing Finder — Executive Streamlit Dashboard."""

from __future__ import annotations

import hashlib
import html
import io
import re
from collections import Counter
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.attributes import ProductAttributes
from src.evaluation import HybridComparisonResult, compute_hybrid_vs_raw_tfidf, inspect_pair_with_pipeline
from src.pipeline import REQUIRED_COLUMNS, PipelineResult, evaluate_new_listing, run_pipeline
from src.scorer import PairScore

# ---------------------------------------------------------------------------
# Page Config & Design Tokens
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Duplicate Listing Finder · Entity Resolution",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Register cohesive minimalist Altair theme (Altair 5.5+ API)
def _register_altair_theme() -> None:
    if "dlf_theme" not in alt.theme.names():
        @alt.theme.register("dlf_theme", enable=True)
        def _dlf_theme() -> alt.theme.ThemeConfig:
            return alt.theme.ThemeConfig(
                {
                    "config": {
                        "background": "transparent",
                        "view": {"stroke": "transparent"},
                        "font": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
                        "axis": {
                            "domainColor": "#E2E8F0",
                            "gridColor": "#F1F5F9",
                            "tickColor": "#E2E8F0",
                            "labelColor": "#64748B",
                            "titleColor": "#334155",
                            "labelFontSize": 11,
                            "titleFontSize": 12,
                            "titleFontWeight": 600,
                        },
                        "legend": {
                            "labelColor": "#475569",
                            "titleColor": "#334155",
                            "labelFontSize": 11,
                            "orient": "top",
                        },
                    }
                }
            )
    else:
        alt.theme.enable("dlf_theme")


_register_altair_theme()

# Threshold presets for quick exploration
PRESETS: dict[str, tuple[float, float, str]] = {
    "Balanced": (0.72, 0.88, "Recommended trade-off between precision & recall."),
    "Strict": (0.85, 0.93, "High precision — minimizes false merges."),
    "Lenient": (0.60, 0.82, "High recall — catches more noisy duplicates."),
}

# Custom SaaS-grade stylesheet
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* Main workspace spacing */
.main .block-container {
    padding-top: 1.25rem;
    padding-bottom: 3rem;
    max-width: 1420px;
}

/* Refined sidebar */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(120deg, #0F172A 0%, #1E293B 55%, #312E81 100%);
    border-radius: 16px;
    padding: 1.35rem 1.6rem;
    color: #F8FAFC;
    margin-bottom: 1rem;
    box-shadow: 0 10px 30px -12px rgba(15, 23, 42, 0.25);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.9rem;
}
.hero-title-row {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin-bottom: 0.3rem;
}
.hero-logo {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 34px;
    height: 34px;
    flex-shrink: 0;
    border-radius: 9px;
    background: rgba(99, 102, 241, 0.28);
    border: 1px solid rgba(165, 180, 252, 0.4);
    font-size: 1.1rem;
    color: #E0E7FF;
}
.hero-title {
    font-size: clamp(1.3rem, 2.2vw, 1.6rem);
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #FFFFFF;
    margin: 0;
    line-height: 1.15;
}
.hero-sub {
    font-size: 0.86rem;
    color: #CBD5E1;
    margin: 0;
    max-width: 720px;
    line-height: 1.45;
}
.hero-pills {
    display: flex;
    gap: 0.45rem;
    flex-wrap: wrap;
    align-items: center;
}
.hero-pill {
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.18);
    color: #E2E8F0;
    padding: 0.28rem 0.68rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    white-space: nowrap;
}
.hero-pill-accent {
    background: rgba(16, 185, 129, 0.18);
    border: 1px solid rgba(52, 211, 153, 0.45);
    color: #A7F3D0;
}

/* Responsive Equal-Height KPI Grid */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.7rem;
    margin-bottom: 1.05rem;
}
@media (min-width: 1180px) {
    .kpi-grid {
        grid-template-columns: repeat(6, minmax(0, 1fr));
    }
}
@media (max-width: 680px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 13px;
    padding: 0.9rem 1rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    position: relative;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 102px;
}
.kpi-accent {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
}
.kpi-label {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.045em;
    color: #64748B;
    margin-bottom: 0.35rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.kpi-value {
    font-size: clamp(1.38rem, 1.8vw, 1.68rem);
    font-weight: 800;
    color: #0F172A;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    white-space: nowrap;
}
.kpi-sub {
    font-size: 0.73rem;
    color: #64748B;
    margin-top: 0.3rem;
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Compact Equal-Height Group Mini-Stats Grid */
.mini-stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
    gap: 0.55rem;
    margin-bottom: 0.85rem;
}
.mini-stat {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.6rem 0.78rem;
}
.mini-stat-label {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    white-space: nowrap;
}
.mini-stat-value {
    font-size: 1.15rem;
    font-weight: 800;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
    margin-top: 0.12rem;
    white-space: nowrap;
}
.mini-stat-sub {
    font-size: 0.69rem;
    color: #64748B;
    white-space: nowrap;
}

/* Responsive Equal-Height Side-by-Side Seller Cards Grid */
.seller-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 0.75rem;
    margin-bottom: 1.1rem;
}

/* Panel containers */
.panel-box {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    margin-bottom: 0.9rem;
}
.group-header-bar {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.group-header-title {
    font-size: 1.2rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.015em;
    margin: 0.15rem 0 0.45rem 0;
}

/* Badges & chips */
.chip {
    display: inline-flex;
    align-items: center;
    padding: 0.18rem 0.58rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
    margin-right: 0.32rem;
    margin-bottom: 0.25rem;
    white-space: nowrap;
}
.chip-id { background: #EEF2FF; color: #3730A3; border: 1px solid #C7D2FE; font-family: ui-monospace, monospace; }
.chip-high { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
.chip-review { background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
.chip-conflict { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
.chip-neutral { background: #F1F5F9; color: #334155; border: 1px solid #E2E8F0; }
.chip-best { background: #16A34A; color: #FFFFFF; border: 1px solid #15803D; font-size: 0.66rem; letter-spacing: 0.04em; text-transform: uppercase; }
.chip-alias { background: #F5F3FF; color: #5B21B6; border: 1px solid #DDD6FE; }
.chip-unknown { background: #F8FAFC; color: #64748B; border: 1px dashed #CBD5E1; }

/* Listing comparison cards */
.listing-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.95rem 1.05rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.listing-card-best {
    background: linear-gradient(180deg, #F0FDF4 0%, #FFFFFF 42%);
    border: 1.5px solid #22C55E;
    border-radius: 12px;
    padding: 0.95rem 1.05rem;
    box-shadow: 0 4px 12px -4px rgba(22, 163, 74, 0.16);
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.listing-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    font-size: 0.76rem;
    color: #64748B;
    margin-bottom: 0.42rem;
    gap: 0.35rem;
}
.listing-seller-tag {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.listing-title {
    font-size: 0.9rem;
    font-weight: 600;
    color: #0F172A;
    line-height: 1.38;
    margin-bottom: 0.55rem;
}
.listing-price {
    font-size: 1.28rem;
    font-weight: 800;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    margin-bottom: 0.45rem;
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.35rem;
}
.listing-price-delta-best {
    font-size: 0.73rem;
    font-weight: 600;
    color: #15803D;
    white-space: nowrap;
}
.listing-price-delta {
    font-size: 0.73rem;
    font-weight: 500;
    color: #64748B;
    white-space: nowrap;
}
.listing-foot {
    border-top: 1px solid #F1F5F9;
    padding-top: 0.48rem;
    font-size: 0.73rem;
    color: #475569;
    line-height: 1.45;
}
.norm-snippet {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.69rem;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 5px;
    padding: 0.12rem 0.35rem;
    color: #334155;
    display: inline-block;
    margin-top: 0.22rem;
    word-break: break-word;
}

/* Styled callout strips */
.callout-info {
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    border-left: 4px solid #4F46E5;
    border-radius: 10px;
    padding: 0.72rem 1rem;
    color: #1E1B4B;
    font-size: 0.85rem;
    margin-bottom: 0.85rem;
}
.callout-warn {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid #D97706;
    border-radius: 10px;
    padding: 0.72rem 1rem;
    color: #78350F;
    font-size: 0.85rem;
    margin-bottom: 0.85rem;
}
.callout-success {
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    border-left: 4px solid #16A34A;
    border-radius: 10px;
    padding: 0.78rem 1rem;
    color: #065F46;
    font-size: 0.86rem;
    margin-bottom: 0.85rem;
}
.outcome-banner {
    border-radius: 12px;
    padding: 0.95rem 1.15rem;
    margin: 0.5rem 0 0.85rem 0;
    border: 1px solid #E2E8F0;
}
.outcome-match { background: #ECFDF5; border-color: #A7F3D0; border-left: 5px solid #16A34A; color: #065F46; }
.outcome-review { background: #FFFBEB; border-color: #FDE68A; border-left: 5px solid #D97706; color: #78350F; }
.outcome-reject { background: #FEF2F2; border-color: #FECACA; border-left: 5px solid #DC2626; color: #7F1D1D; }
.outcome-new { background: #EEF2FF; border-color: #C7D2FE; border-left: 5px solid #4F46E5; color: #1E1B4B; }
.outcome-title { font-size: 1.05rem; font-weight: 800; margin-bottom: 0.2rem; }
.outcome-reason { font-size: 0.86rem; line-height: 1.45; }
.attr-cmp-grid {
    display: grid;
    grid-template-columns: 140px 1fr 1fr 125px;
    gap: 0.45rem 0.65rem;
    align-items: center;
    padding: 0.55rem 0.8rem;
    border-radius: 10px;
    margin-bottom: 0.35rem;
    font-size: 0.82rem;
    border: 1px solid #E2E8F0;
}
.attr-cmp-match { background: #ECFDF5; border-color: #A7F3D0; color: #065F46; }
.attr-cmp-conflict { background: #FEF2F2; border-color: #FECACA; color: #991B1B; }
.attr-cmp-missing { background: #FFFBEB; border-color: #FDE68A; color: #92400E; }
.attr-cmp-none { background: #F8FAFC; border-color: #E2E8F0; color: #64748B; }
.attr-cmp-name { font-weight: 700; text-transform: uppercase; font-size: 0.72rem; letter-spacing: 0.04em; }
.attr-cmp-badge {
    display: inline-block;
    text-align: center;
    padding: 0.14rem 0.5rem;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 700;
}
.badge-match { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
.badge-conflict { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
.badge-missing { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
.badge-none { background: #F1F5F9; color: #64748B; border: 1px solid #CBD5E1; }
.sys-flow-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 0.65rem;
    margin: 0.6rem 0 1rem 0;
}
.sys-flow-step {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #4F46E5;
    border-radius: 11px;
    padding: 0.78rem 0.88rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.sys-flow-num { font-size: 0.66rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #4F46E5; }
.sys-flow-name { font-size: 0.88rem; font-weight: 700; color: #0F172A; margin: 0.15rem 0 0.28rem 0; }
.sys-flow-desc { font-size: 0.76rem; color: #475569; line-height: 1.38; }
.scope-chip {
    display: inline-flex;
    align-items: center;
    padding: 0.2rem 0.6rem;
    border-radius: 8px;
    font-size: 0.74rem;
    font-weight: 600;
    background: #F1F5F9;
    color: #334155;
    border: 1px solid #CBD5E1;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    margin-right: 0.35rem;
    margin-bottom: 0.35rem;
}

/* Tab Bar styling */
div[data-baseweb="tab-list"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.3rem;
    gap: 0.25rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
button[data-baseweb="tab"] {
    border-radius: 8px !important;
    padding: 0.5rem 1rem !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    color: #475569 !important;
    border: none !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: #EEF2FF !important;
    color: #4338CA !important;
}
div[data-baseweb="tab-highlight"] {
    display: none !important;
}
div[data-baseweb="tab-border"] {
    display: none !important;
}

/* Sidebar brand header */
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding-bottom: 0.65rem;
    border-bottom: 1px solid #F1F5F9;
    margin-bottom: 0.8rem;
}
.sidebar-brand-icon {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: linear-gradient(135deg, #4F46E5, #6366F1);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 0.95rem;
}
.sidebar-brand-text {
    font-size: 0.95rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.1;
}
.sidebar-brand-sub {
    font-size: 0.7rem;
    color: #64748B;
    font-weight: 500;
}
.sidebar-section-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #94A3B8;
    margin: 0.85rem 0 0.35rem 0;
}
.step-row {
    display: flex;
    align-items: flex-start;
    gap: 0.5rem;
    font-size: 0.78rem;
    color: #334155;
    margin-bottom: 0.38rem;
    line-height: 1.3;
}
.step-num {
    min-width: 18px;
    height: 18px;
    border-radius: 50%;
    background: #EEF2FF;
    color: #4338CA;
    font-size: 0.67rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-top: 1px;
}

/* DataFrame polish */
div[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 11px;
    overflow: hidden;
    background: #FFFFFF;
}

/* Subtle section header */
.sec-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0.25rem 0 0.55rem 0;
    letter-spacing: -0.01em;
}
.sec-sub {
    font-size: 0.78rem;
    color: #64748B;
    margin: -0.35rem 0 0.65rem 0;
}

/* Hide default footer clutter */
footer {visibility: hidden;}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _esc(val: object) -> str:
    return html.escape("" if val is None or (isinstance(val, float) and pd.isna(val)) else str(val))


def fmt_inr(value: float | int) -> str:
    if pd.isna(value):
        return "—"
    return f"₹{value:,.0f}"


def render_kpi_grid(cards: list[tuple[str, str, str, str]]) -> None:
    """Render equal-height responsive KPI grid: list of (label, value, sub, accent)."""
    parts = ['<div class="kpi-grid">']
    for label, value, sub, accent in cards:
        parts.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-accent" style="background:{accent};"></div>'
            f'<div class="kpi-label">{_esc(label)}</div>'
            f'<div class="kpi-value">{_esc(value)}</div>'
            f'<div class="kpi-sub">{_esc(sub)}</div>'
            f'</div>'
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_mini_stats(stats: list[tuple[str, str, str]]) -> None:
    """Render compact equal-height group stats grid without Streamlit truncation."""
    parts = ['<div class="mini-stat-grid">']
    for label, value, sub in stats:
        sub_html = f'<div class="mini-stat-sub">{_esc(sub)}</div>' if sub else ""
        parts.append(
            f'<div class="mini-stat">'
            f'<div class="mini-stat-label">{_esc(label)}</div>'
            f'<div class="mini-stat-value">{_esc(value)}</div>'
            f'{sub_html}'
            f'</div>'
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def _extract_attr_chips(members: pd.DataFrame) -> str:
    """Build compact colored attribute pills summarizing a group's identity."""
    rep = members.iloc[0]
    chips: list[str] = []
    if rep["brand"]:
        chips.append(f'<span class="chip chip-neutral">Brand: {_esc(rep["brand"])}</span>')
    if rep["extracted_model"]:
        chips.append(f'<span class="chip chip-neutral">Model: {_esc(rep["extracted_model"].title())}</span>')
    if rep["extracted_compatible_with"]:
        chips.append(f'<span class="chip chip-neutral">Fits: {_esc(rep["extracted_compatible_with"].title())}</span>')
    if rep["extracted_ram"]:
        chips.append(f'<span class="chip chip-neutral">RAM: {_esc(rep["extracted_ram"].upper())}</span>')
    if rep["extracted_storage"]:
        chips.append(f'<span class="chip chip-neutral">Storage: {_esc(rep["extracted_storage"].upper())}</span>')
    if rep["extracted_color"]:
        raw_cols = sorted({str(c) for c in members["raw_color"].dropna() if str(c).strip()})
        col_label = rep["extracted_color"].replace("_", " ").title()
        if len(raw_cols) > 1:
            pretty_raw = " ≈ ".join(c.title() for c in raw_cols)
            chips.append(f'<span class="chip chip-alias">Color: {_esc(pretty_raw)}</span>')
        else:
            chips.append(f'<span class="chip chip-neutral">Color: {_esc(col_label)}</span>')
    if rep["extracted_size"]:
        chips.append(f'<span class="chip chip-neutral">Size: {_esc(str(rep["extracted_size"]).upper())}</span>')
    if rep["extracted_capacity"]:
        chips.append(f'<span class="chip chip-neutral">Capacity: {_esc(rep["extracted_capacity"])}</span>')
    if rep["extracted_wattage"]:
        chips.append(f'<span class="chip chip-neutral">Power: {_esc(str(rep["extracted_wattage"]).upper())}</span>')
    if rep["extracted_condition"] and rep["extracted_condition"] != "standard":
        chips.append(f'<span class="chip chip-review">Condition: {_esc(str(rep["extracted_condition"]).title())}</span>')
    if int(rep["extracted_pack_qty"]) > 1:
        chips.append(f'<span class="chip chip-id">Pack of {int(rep["extracted_pack_qty"])}</span>')
    return "".join(chips)


def _extract_conflict_types(pair_df: pd.DataFrame) -> pd.DataFrame:
    """Count blocked conflict occurrences by attribute type."""
    if pair_df.empty or "is_conflict" not in pair_df.columns or "conflicts" not in pair_df.columns:
        return pd.DataFrame(columns=["attribute", "blocked_pairs"])
    conflict_mask = pair_df["is_conflict"].fillna(False).astype(bool)
    counts: Counter[str] = Counter()
    for text in pair_df.loc[conflict_mask, "conflicts"].dropna().astype(str):
        for part in text.split(";"):
            part = part.strip()
            if not part:
                continue
            key = re.split(r"\s*\(", part, maxsplit=1)[0].strip()
            if key:
                counts[key] += 1
    if not counts:
        return pd.DataFrame(columns=["attribute", "blocked_pairs"])
    return (
        pd.DataFrame(
            [{"attribute": k.replace("_", " ").title(), "blocked_pairs": v} for k, v in counts.items()]
        )
        .sort_values("blocked_pairs", ascending=False)
        .reset_index(drop=True)
    )


def _fmt_pct_or_na(val: float | None, decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val) * 100.0:.{decimals}f}%"


@st.cache_data(show_spinner="Running hybrid entity resolution pipeline...")
def execute_pipeline_cached(
    df_json: str,
    match_threshold: float,
    review_threshold: float,
) -> PipelineResult:
    # Support both "split" (dict JSON) and legacy "records" (list JSON) payloads
    # to avoid AttributeError during live reloads or stale cached calls.
    orient = "records" if df_json.lstrip().startswith("[") else "split"
    df = pd.read_json(io.StringIO(df_json), orient=orient)
    return run_pipeline(
        df=df,
        match_threshold=match_threshold,
        review_threshold=review_threshold,
    )


@st.cache_data(show_spinner="Computing raw TF-IDF vs hybrid comparison...")
def compute_hybrid_comparison_cached(
    df_json: str,
    match_threshold: float,
    review_threshold: float,
    raw_high_cutoff: float,
    raw_low_cutoff: float,
) -> HybridComparisonResult:
    res = execute_pipeline_cached(
        df_json=df_json,
        match_threshold=match_threshold,
        review_threshold=review_threshold,
    )
    raw_df_local = pd.read_json(io.StringIO(df_json), orient="split")
    return compute_hybrid_vs_raw_tfidf(
        raw_df=raw_df_local,
        pair_df=res.pair_scores_df,
        match_df=res.match_results_df,
        match_threshold=match_threshold,
        raw_high_cutoff=raw_high_cutoff,
        raw_low_cutoff=raw_low_cutoff,
    )


def load_default_dataset() -> pd.DataFrame:
    for p in (Path("data/listings.csv"), Path("listings.csv")):
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError("Could not find listings.csv in data/listings.csv or ./listings.csv")


def render_side_by_side_group(
    group_row: pd.Series,
    members: pd.DataFrame,
    pair_scores: pd.DataFrame,
    key_prefix: str = "grp",
) -> None:
    """Render an executive side-by-side comparison view for a product group."""
    gid = group_row["group_id"]
    is_review = bool(group_row["needs_review"])
    status_chip = (
        '<span class="chip chip-review">⚠ Needs Review</span>'
        if is_review
        else '<span class="chip chip-high">✓ High Confidence</span>'
    )
    cat_chip = f'<span class="chip chip-neutral">{_esc(group_row["category"])}</span>'
    id_chip = f'<span class="chip chip-id">{_esc(gid)}</span>'
    attr_chips = _extract_attr_chips(members)

    st.markdown(
        f'<div class="group-header-bar">'
        f'<div>{id_chip}{status_chip}{cat_chip}</div>'
        f'<div class="group-header-title">{_esc(group_row["canonical_product"])}</div>'
        f'<div>{attr_chips}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Compact responsive mini-stat strip (never truncates values!)
    savings = (
        group_row["max_price"] - group_row["min_price"]
        if pd.notna(group_row["min_price"]) and pd.notna(group_row["max_price"])
        else 0
    )
    render_mini_stats(
        [
            ("Listings", str(int(group_row["listing_count"])), ""),
            ("Sellers", str(int(group_row["seller_count"])), ""),
            ("Lowest Price", fmt_inr(group_row["min_price"]), ""),
            ("Highest Price", fmt_inr(group_row["max_price"]), ""),
            ("Max Savings", fmt_inr(savings) if savings > 0 else "₹0", f"{group_row['price_spread_pct']:.1f}% spread" if savings > 0 else ""),
            ("Confidence", f"{group_row['confidence']:.1%}", f"Min {group_row['min_pair_confidence']:.1%}"),
        ]
    )

    if is_review and str(group_row["review_reasons"]).strip():
        st.markdown(
            f'<div class="callout-warn"><strong>Review Trigger:</strong> {_esc(group_row["review_reasons"])}</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        f'<div class="callout-info"><strong>Why these listings are grouped:</strong> {_esc(group_row["explanation"])}</div>',
        unsafe_allow_html=True,
    )

    # Equal-height CSS Grid of side-by-side listing cards
    members_sorted = members.sort_values(["price", "id"], na_position="last").reset_index(drop=True)
    valid_prices = members_sorted["price"].dropna()
    min_price = float(valid_prices.min()) if not valid_prices.empty else None
    n_cards = len(members_sorted)

    st.markdown('<div class="sec-title">Side-by-Side Seller Listings</div>', unsafe_allow_html=True)
    card_html_parts = ['<div class="seller-grid">']
    for _, r in members_sorted.iterrows():
        is_best = min_price is not None and pd.notna(r["price"]) and float(r["price"]) == min_price and n_cards > 1
        card_cls = "listing-card-best" if is_best else "listing-card"
        best_pill = '<span class="chip chip-best" style="margin:0;">Lowest</span>' if is_best else ""

        if min_price is not None and pd.notna(r["price"]) and n_cards > 1:
            diff = float(r["price"]) - min_price
            delta_html = (
                '<span class="listing-price-delta-best">Best deal</span>'
                if diff == 0
                else f'<span class="listing-price-delta">+{fmt_inr(diff)} vs lowest</span>'
            )
        else:
            delta_html = ""

        details_val = str(r["details"]).strip() if pd.notna(r["details"]) and str(r["details"]).strip() else "None provided"
        alias_note = ""
        if pd.notna(r["color_alias_kind"]) and r["color_alias_kind"] in {"exact_synonym", "shade_synonym"}:
            alias_note = f' · <span class="chip chip-alias" style="padding:0.06rem 0.4rem;font-size:0.66rem;margin:0;">Alias: {_esc(r["raw_color"])} → {_esc(r["extracted_color"])}</span>'

        card_html_parts.append(
            f'<div class="{card_cls}">'
            f'<div>'
            f'<div class="listing-meta">'
            f'<span class="listing-seller-tag"><strong>{_esc(r["id"])}</strong> · {_esc(r["seller"])}</span>'
            f'{best_pill}'
            f'</div>'
            f'<div class="listing-title">{_esc(r["title"])}</div>'
            f'<div class="listing-price">{fmt_inr(r["price"])}{delta_html}</div>'
            f'</div>'
            f'<div class="listing-foot">'
            f'<strong>Details:</strong> {_esc(details_val)}{alias_note}<br/>'
            f'<strong>Normalized:</strong><br/>'
            f'<span class="norm-snippet">{_esc(r["normalized_text"])}</span>'
            f'</div>'
            f'</div>'
        )
    card_html_parts.append("</div>")
    st.markdown("".join(card_html_parts), unsafe_allow_html=True)

    # Visual price comparison + match signal breakdown
    if n_cards > 1:
        sub_pairs = pair_scores[(pair_scores["group_a"] == gid) & (pair_scores["group_b"] == gid)].copy()
        left_col, right_col = st.columns([1.05, 1.0], gap="medium")

        with left_col:
            st.markdown('<div class="sec-title">Price Spread Across Sellers</div>', unsafe_allow_html=True)
            chart_df = members_sorted[["id", "seller", "price"]].copy()
            chart_df["label"] = chart_df["id"] + " · " + chart_df["seller"]
            chart_df["tier"] = chart_df["price"].apply(
                lambda p: "Lowest Price" if min_price is not None and float(p) == min_price else "Other Seller"
            )
            p_chart = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, size=20)
                .encode(
                    x=alt.X("price:Q", title="Price (INR)", scale=alt.Scale(zero=True)),
                    y=alt.Y(
                        "label:N",
                        sort="x",
                        title="",
                        axis=alt.Axis(labelOverlap=False, labelLimit=220),
                    ),
                    color=alt.Color(
                        "tier:N",
                        scale=alt.Scale(domain=["Lowest Price", "Other Seller"], range=["#16A34A", "#4F46E5"]),
                        legend=alt.Legend(title="", orient="bottom", direction="horizontal"),
                    ),
                    tooltip=[
                        alt.Tooltip("id:N", title="Listing ID"),
                        alt.Tooltip("seller:N", title="Seller"),
                        alt.Tooltip("price:Q", title="Price (₹)", format=",.0f"),
                    ],
                )
                .properties(height=max(220, 38 * len(chart_df)), padding={"right": 14, "bottom": 6})
            )
            st.altair_chart(p_chart, width="stretch")

        with right_col:
            st.markdown('<div class="sec-title">Average Match Signal Breakdown</div>', unsafe_allow_html=True)
            if not sub_pairs.empty:
                sig_order = [
                    "Word TF-IDF",
                    "Char TF-IDF",
                    "RapidFuzz Sort",
                    "RapidFuzz Set",
                    "Attribute Match",
                    "Final Confidence",
                ]
                sig_df = pd.DataFrame(
                    [
                        {"signal": "Word TF-IDF", "score": float(sub_pairs["word_tfidf"].mean()), "kind": "Lexical"},
                        {"signal": "Char TF-IDF", "score": float(sub_pairs["char_tfidf"].mean()), "kind": "Lexical"},
                        {"signal": "RapidFuzz Sort", "score": float(sub_pairs["fuzz_sort"].mean()), "kind": "Fuzzy"},
                        {"signal": "RapidFuzz Set", "score": float(sub_pairs["fuzz_set"].mean()), "kind": "Fuzzy"},
                        {"signal": "Attribute Match", "score": float(sub_pairs["attr_match_ratio"].mean()), "kind": "Structured"},
                        {"signal": "Final Confidence", "score": float(sub_pairs["confidence"].mean()), "kind": "Final"},
                    ]
                )
                s_chart = (
                    alt.Chart(sig_df)
                    .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, size=20)
                    .encode(
                        x=alt.X("score:Q", title="Score (0–1)", scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y(
                            "signal:N",
                            sort=sig_order,
                            title="",
                            axis=alt.Axis(labelOverlap=False, labelLimit=180),
                        ),
                        color=alt.Color(
                            "kind:N",
                            scale=alt.Scale(
                                domain=["Lexical", "Fuzzy", "Structured", "Final"],
                                range=["#6366F1", "#0EA5E9", "#10B981", "#0F172A"],
                            ),
                            legend=alt.Legend(title="", orient="bottom", direction="horizontal"),
                        ),
                        tooltip=[
                            alt.Tooltip("signal:N", title="Signal"),
                            alt.Tooltip("score:Q", title="Score", format=".3f"),
                        ],
                    )
                    .properties(height=250, padding={"right": 14, "bottom": 6})
                )
                st.altair_chart(s_chart, width="stretch")

        with st.expander("View Attribute Matrix & Pairwise Evidence Table", expanded=False):
            attr_cols = [
                "id", "seller", "price", "extracted_model", "extracted_compatible_with",
                "extracted_ram", "extracted_storage", "raw_color", "extracted_color",
                "extracted_size", "extracted_capacity", "extracted_wattage",
                "extracted_condition", "extracted_pack_qty",
            ]
            st.dataframe(
                members_sorted[attr_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "price": st.column_config.NumberColumn("Price", format="₹%,.0f"),
                    "extracted_model": "Model",
                    "extracted_compatible_with": "Compatible With",
                    "extracted_ram": "RAM",
                    "extracted_storage": "Storage",
                    "raw_color": "Raw Color",
                    "extracted_color": "Canonical Color",
                    "extracted_size": "Size",
                    "extracted_capacity": "Capacity",
                    "extracted_wattage": "Wattage",
                    "extracted_condition": "Condition",
                    "extracted_pack_qty": "Pack Qty",
                },
            )
            if not sub_pairs.empty:
                st.markdown("**Pairwise Candidate Scores**")
                st.dataframe(
                    sub_pairs[
                        ["id_a", "id_b", "word_tfidf", "char_tfidf", "fuzz_sort", "fuzz_set", "attr_match_ratio", "confidence", "alias_notes", "unknown_attrs"]
                    ].sort_values("confidence"),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
                    },
                )


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<div class="sidebar-brand-icon">◈</div>'
        '<div>'
        '<div class="sidebar-brand-text">Duplicate Finder</div>'
        '<div class="sidebar-brand-sub">Hybrid Entity Resolution</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section-label">Dataset Source</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload marketplace CSV",
        type=["csv"],
        label_visibility="collapsed",
        help=f"Required columns: {', '.join(REQUIRED_COLUMNS)}",
    )
    with st.expander("Required CSV format", expanded=False):
        st.caption(
            "Columns: `id`, `seller`, `brand`, `category`, `title`, `details`, `price`. "
            "`details` can be empty. UTF-8 encoded."
        )

    st.markdown('<div class="sidebar-section-label">Threshold Preset</div>', unsafe_allow_html=True)
    preset = st.radio(
        "Matching preset",
        options=list(PRESETS.keys()),
        index=0,
        horizontal=True,
        label_visibility="collapsed",
    )
    default_merge, default_review, preset_desc = PRESETS[preset]
    st.caption(preset_desc)

    match_threshold = st.slider(
        "Merge Heuristic Threshold",
        min_value=0.50,
        max_value=0.95,
        value=default_merge,
        step=0.01,
        help="Minimum complete-linkage pairwise heuristic score required to merge listings.",
    )
    review_threshold = st.slider(
        "Review Flag Threshold",
        min_value=0.70,
        max_value=0.98,
        value=default_review,
        step=0.01,
        help="Groups with minimum pairwise heuristic score below this value are flagged for review.",
    )

    # Pipeline execution happens right after reading controls
    source_name = "data/listings.csv"
    try:
        if uploaded_file is not None:
            raw_df = pd.read_csv(uploaded_file)
            source_name = uploaded_file.name
        else:
            raw_df = load_default_dataset()

        df_json_split = raw_df.to_json(orient="split")
        dataset_fingerprint = hashlib.sha256(df_json_split.encode("utf-8")).hexdigest()[:10]
        audit_scope_key = f"{dataset_fingerprint}|m={match_threshold:.2f}|r={review_threshold:.2f}"

        result = execute_pipeline_cached(
            df_json=df_json_split,
            match_threshold=match_threshold,
            review_threshold=review_threshold,
        )
    except Exception as exc:
        st.error(f"Could not process dataset: {exc}")
        st.stop()

    summary = result.summary
    groups_df = result.groups_df
    match_df = result.match_results_df
    group_sum_df = result.group_summary_df
    pair_df = result.pair_scores_df

    st.markdown('<div class="sidebar-section-label">Export Center</div>', unsafe_allow_html=True)
    st.download_button(
        "⬇ groups.csv (Mandatory)",
        data=groups_df.to_csv(index=False).encode("utf-8"),
        file_name="groups.csv",
        mime="text/csv",
        width="stretch",
        type="primary",
    )
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Matches CSV",
            data=match_df.to_csv(index=False).encode("utf-8"),
            file_name="match_results.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "Summary CSV",
            data=group_sum_df.to_csv(index=False).encode("utf-8"),
            file_name="group_summary.csv",
            mime="text/csv",
            width="stretch",
        )
    st.download_button(
        "Pairwise Scores CSV",
        data=pair_df.to_csv(index=False).encode("utf-8"),
        file_name="pair_scores.csv",
        mime="text/csv",
        width="stretch",
    )

    st.markdown('<div class="sidebar-section-label">Pipeline Stages</div>', unsafe_allow_html=True)
    for num, label in [
        (1, "Normalize text, typos, promos & units"),
        (2, "Extract structured product attributes"),
        (3, "Block by compatible brand & category"),
        (4, "Hybrid TF-IDF + RapidFuzz scoring"),
        (5, "Hard conflict & unknown-attr guards"),
        (6, "Complete-linkage constraint clustering"),
    ]:
        st.markdown(
            f'<div class="step-row"><span class="step-num">{num}</span><span>{label}</span></div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Hero Header Banner
# ---------------------------------------------------------------------------
dedup_pct = (summary["duplicate_listings_collapsed"] / max(summary["total_listings"], 1)) * 100.0
st.markdown(
    f'<div class="hero-banner">'
    f'<div>'
    f'<div class="hero-title-row">'
    f'<div class="hero-logo">◈</div>'
    f'<h1 class="hero-title">Duplicate Listing Finder</h1>'
    f'</div>'
    f'<p class="hero-sub">Interpretable hybrid entity resolution that unifies identical marketplace products across noisy seller titles while blocking conflicting variants and invalid transitive merges.</p>'
    f'</div>'
    f'<div class="hero-pills">'
    f'<span class="hero-pill">Source: {_esc(source_name)}</span>'
    f'<span class="hero-pill hero-pill-accent">{summary["blocking_reduction_pct"]:.1f}% Pairs Pruned</span>'
    f'<span class="hero-pill">Local · Zero Paid APIs</span>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Executive KPI Strip (Responsive Equal-Height Grid)
# ---------------------------------------------------------------------------
rev_accent = "#D97706" if summary["review_flagged_groups"] > 0 else "#16A34A"
render_kpi_grid(
    [
        ("Total Listings", f"{summary['total_listings']:,}", "100% assigned", "#4F46E5"),
        ("Distinct Products", f"{summary['distinct_product_groups']:,}", f"{dedup_pct:.1f}% collapsed", "#0EA5E9"),
        ("Multi-Listing Groups", f"{summary['multi_listing_groups']:,}", f"{summary['listings_in_multi_groups']:,} listings", "#6366F1"),
        ("Singletons", f"{summary['singleton_groups']:,}", "Unique SKUs", "#64748B"),
        ("Avg Heuristic Score", _fmt_pct_or_na(summary["avg_confidence_multi_groups"]), f"All: {_fmt_pct_or_na(summary['avg_confidence_all_groups'])}", "#16A34A"),
        ("Review Queue", f"{summary['review_flagged_groups']:,}", "For human audit", rev_accent),
    ]
)

# ---------------------------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------------------------
tab_explore, tab_review, tab_conflicts, tab_hybrid, tab_inspector, tab_test, tab_analytics, tab_design = st.tabs(
    [
        f"Explore & Compare ({summary['distinct_product_groups']})",
        f"Review Queue ({summary['review_flagged_groups']})",
        "Conflict Audit",
        "Why Hybrid Matching?",
        "Pair Inspector",
        "Test New Listing",
        "Analytics & Diagnostics",
        "System Design",
    ]
)

# ---- TAB 1: Explore & Side-by-Side Compare ----
with tab_explore:
    st.markdown('<div class="sec-title">Filter Product Groups</div>', unsafe_allow_html=True)
    fr1_a, fr1_b = st.columns([2.1, 1.0], gap="small")
    with fr1_a:
        search_q = st.text_input(
            "Search",
            placeholder="Search product, ID (L-003), seller, title...",
            label_visibility="collapsed",
        )
    with fr1_b:
        group_filter = st.selectbox(
            "Group Type",
            ["All Groups", "Multi-listing only", "Singletons only", "Review-flagged only"],
            label_visibility="collapsed",
        )
    fr2_a, fr2_b, fr2_c = st.columns(3, gap="small")
    with fr2_a:
        cat_opts = ["All Categories"] + sorted(group_sum_df["category"].dropna().unique().tolist())
        sel_cat = st.selectbox("Category", cat_opts, label_visibility="collapsed")
    with fr2_b:
        b_src = group_sum_df if sel_cat == "All Categories" else group_sum_df[group_sum_df["category"] == sel_cat]
        brand_opts = ["All Brands"] + sorted(b_src["brand"].dropna().unique().tolist())
        sel_brand = st.selectbox("Brand", brand_opts, label_visibility="collapsed")
    with fr2_c:
        sort_mode = st.selectbox(
            "Sort",
            ["Largest groups", "Widest price spread", "Lowest heuristic score", "Group ID"],
            label_visibility="collapsed",
        )

    filtered = group_sum_df.copy()
    if sel_cat != "All Categories":
        filtered = filtered[filtered["category"] == sel_cat]
    if sel_brand != "All Brands":
        filtered = filtered[filtered["brand"] == sel_brand]
    if group_filter == "Multi-listing only":
        filtered = filtered[filtered["listing_count"] > 1]
    elif group_filter == "Singletons only":
        filtered = filtered[filtered["listing_count"] == 1]
    elif group_filter == "Review-flagged only":
        filtered = filtered[filtered["needs_review"]]

    if search_q.strip():
        q = search_q.strip().lower()
        hit_gids = set(
            match_df[
                match_df["id"].str.lower().str.contains(q, na=False)
                | match_df["title"].str.lower().str.contains(q, na=False)
                | match_df["seller"].str.lower().str.contains(q, na=False)
                | match_df["details"].str.lower().str.contains(q, na=False)
                | match_df["group_id"].str.lower().str.contains(q, na=False)
            ]["group_id"].tolist()
        )
        filtered = filtered[
            filtered["group_id"].isin(hit_gids)
            | filtered["canonical_product"].str.lower().str.contains(q, na=False)
        ]

    if sort_mode == "Largest groups":
        filtered = filtered.sort_values(["listing_count", "group_id"], ascending=[False, True])
    elif sort_mode == "Widest price spread":
        filtered = filtered.sort_values(["price_spread_pct", "listing_count"], ascending=[False, False])
    elif sort_mode == "Lowest heuristic score":
        filtered = filtered.sort_values(["confidence", "group_id"], ascending=[True, True])
    else:
        filtered = filtered.sort_values("group_id", ascending=True)

    st.caption(f"Showing **{len(filtered)}** of **{len(group_sum_df)}** product groups · Select a group below to inspect side-by-side.")

    display_cols = [
        "group_id",
        "canonical_product",
        "listing_count",
        "min_price",
        "max_price",
        "price_spread_pct",
        "confidence",
        "needs_review",
    ]
    st.dataframe(
        filtered[display_cols],
        width="stretch",
        hide_index=True,
        height=300,
        column_config={
            "group_id": st.column_config.TextColumn("Group", width=70),
            "canonical_product": st.column_config.TextColumn("Canonical Product", width=260),
            "listing_count": st.column_config.NumberColumn("Count", width=62),
            "min_price": st.column_config.NumberColumn("Min ₹", format="₹%,.0f", width=82),
            "max_price": st.column_config.NumberColumn("Max ₹", format="₹%,.0f", width=82),
            "price_spread_pct": st.column_config.NumberColumn("Spread", format="%.1f%%", width=74),
            "confidence": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f", width=110),
            "needs_review": st.column_config.CheckboxColumn("Audit", width=55),
        },
    )

    if not filtered.empty:
        st.markdown("")
        opt_labels = {
            r["group_id"]: (
                f"{r['group_id']}  ·  {r['canonical_product']}  —  "
                f"{int(r['listing_count'])} listing(s)  |  conf {r['confidence']:.0%}"
                + ("  [⚠ Review]" if r["needs_review"] else "")
            )
            for _, r in filtered.iterrows()
        }
        selected_gid = st.selectbox(
            "Inspect Product Group Side-by-Side",
            options=list(opt_labels.keys()),
            format_func=lambda g: opt_labels[g],
        )
        render_side_by_side_group(
            group_sum_df[group_sum_df["group_id"] == selected_gid].iloc[0],
            match_df[match_df["group_id"] == selected_gid],
            pair_df,
            key_prefix="explore",
        )
    else:
        st.info("No product groups match the current filters. Try clearing your search query.")


# ---- TAB 2: Actionable Review Queue ----
with tab_review:
    st.markdown(
        '<div class="callout-warn">'
        '<strong>Human-in-the-Loop Audit Queue:</strong> Groups are surfaced here when they contain '
        '<strong>color shade aliases</strong> (e.g., <em>Mint Green ≈ Green</em>, <em>Sky Blue ≈ Light Blue</em>), '
        '<strong>missing/unknown attributes</strong>, <strong>borderline heuristic score</strong>, '
        '<strong>wide price spreads (&gt;30%)</strong>, or <strong>near-miss singletons</strong>. '
        'Decisions are scoped to the active dataset &amp; thresholds and mark groups as '
        '<strong>Approved</strong> or <strong>Marked for Split</strong> for downstream export (without mutating clusters in-place).'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div style="margin-bottom:0.65rem;">'
        f'<span class="scope-chip">dataset:{_esc(dataset_fingerprint)}</span>'
        f'<span class="scope-chip">merge≥{match_threshold:.2f}</span>'
        f'<span class="scope-chip">review&lt;{review_threshold:.2f}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if "review_decisions_by_scope" not in st.session_state:
        st.session_state["review_decisions_by_scope"] = {}
    scoped_decisions: dict[str, dict[str, str]] = st.session_state["review_decisions_by_scope"].setdefault(
        audit_scope_key, {}
    )

    rev_df = group_sum_df[group_sum_df["needs_review"]].sort_values("min_pair_confidence")
    if rev_df.empty:
        st.success("All product groups are above the review threshold with zero review triggers.")
    else:
        decided = sum(1 for g in rev_df["group_id"] if g in scoped_decisions)
        r1, r2, r3 = st.columns(3)
        r1.metric("Flagged Groups", len(rev_df))
        r2.metric("Reviewed (This Scope)", f"{decided} / {len(rev_df)}")
        r3.metric(
            "Approved / Marked for Split",
            f"{sum(1 for v in scoped_decisions.values() if v['decision'] == 'Approved')} / "
            f"{sum(1 for v in scoped_decisions.values() if v['decision'] == 'Marked for Split')}",
        )

        rev_table = rev_df[["group_id", "canonical_product", "listing_count", "confidence", "min_pair_confidence", "price_spread_pct", "review_reasons"]].copy()
        rev_table["status"] = rev_table["group_id"].map(
            lambda g: scoped_decisions.get(g, {}).get("decision", "Pending")
        )
        st.dataframe(
            rev_table,
            width="stretch",
            hide_index=True,
            column_config={
                "group_id": st.column_config.TextColumn("Group", width="small"),
                "canonical_product": st.column_config.TextColumn("Product", width="medium"),
                "listing_count": st.column_config.NumberColumn("Count", width="small"),
                "confidence": st.column_config.ProgressColumn("Avg Score", min_value=0.0, max_value=1.0, format="%.2f"),
                "min_pair_confidence": st.column_config.NumberColumn("Min Pair", format="%.2f"),
                "price_spread_pct": st.column_config.NumberColumn("Spread", format="%.1f%%"),
                "review_reasons": st.column_config.TextColumn("Trigger Reason(s)", width="large"),
                "status": st.column_config.TextColumn("Audit Status", width="medium"),
            },
        )

        st.markdown("")
        rev_labels = {
            r["group_id"]: f"{r['group_id']}  ·  {r['canonical_product']}  —  {r['review_reasons']}"
            for _, r in rev_df.iterrows()
        }
        chosen_rev = st.selectbox(
            "Select Flagged Group to Review",
            options=list(rev_labels.keys()),
            format_func=lambda g: rev_labels[g],
            key="review_group_picker",
        )

        # Inline review decision strip
        existing = scoped_decisions.get(chosen_rev, {"decision": "Pending", "note": ""})
        decision_options = ["Pending", "Approved", "Marked for Split"]
        dec_idx = decision_options.index(existing["decision"]) if existing["decision"] in decision_options else 0
        dcol1, dcol2, dcol3 = st.columns([1.9, 1.9, 0.85], gap="small")
        with dcol1:
            dec_choice = st.radio(
                "Audit decision",
                options=decision_options,
                index=dec_idx,
                horizontal=True,
                key=f"dec_{audit_scope_key}_{chosen_rev}",
            )
        with dcol2:
            dec_note = st.text_input(
                "Reviewer note",
                value=existing["note"],
                placeholder="Optional note (e.g., Confirmed same SKU shade)",
                key=f"note_{audit_scope_key}_{chosen_rev}",
            )
        with dcol3:
            st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
            if st.button("Save", key=f"save_{audit_scope_key}_{chosen_rev}", type="primary", width="stretch"):
                if dec_choice == "Pending" and not dec_note.strip():
                    scoped_decisions.pop(chosen_rev, None)
                else:
                    scoped_decisions[chosen_rev] = {
                        "decision": dec_choice,
                        "note": dec_note.strip(),
                    }
                st.toast(f"Saved '{dec_choice}' for {chosen_rev}")
                st.rerun()

        if scoped_decisions:
            dec_export = pd.DataFrame(
                [
                    {
                        "dataset_fingerprint": dataset_fingerprint,
                        "match_threshold": match_threshold,
                        "review_threshold": review_threshold,
                        "group_id": gid,
                        "decision": val["decision"],
                        "note": val["note"],
                    }
                    for gid, val in scoped_decisions.items()
                ]
            )
            st.download_button(
                "⬇ Download Review Audit Decisions (CSV)",
                data=dec_export.to_csv(index=False).encode("utf-8"),
                file_name="review_decisions.csv",
                mime="text/csv",
            )

        st.markdown("")
        render_side_by_side_group(
            group_sum_df[group_sum_df["group_id"] == chosen_rev].iloc[0],
            match_df[match_df["group_id"] == chosen_rev],
            pair_df,
            key_prefix="review",
        )


# ---- TAB 3: Conflict & Hard-Guard Audit ----
with tab_conflicts:
    st.markdown(
        '<div class="callout-info">'
        '<strong>Precision Safeguards:</strong> Even when titles look nearly identical, hard attribute guards '
        'block merges across conflicting <strong>condition</strong> (Renewed vs Standard), <strong>pack size</strong> '
        '(Pack of 2 vs Single), <strong>model</strong> (P7 vs P7 Pro), <strong>RAM/storage</strong>, '
        '<strong>wattage</strong>, <strong>capacity</strong>, <strong>size</strong>, and <strong>color</strong>.'
        '</div>',
        unsafe_allow_html=True,
    )

    conflicts_df = pair_df[pair_df["is_conflict"]].sort_values("text_score", ascending=False)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Possible Pairs", f"{summary['total_possible_pairs']:,}")
    c2.metric("After Blocking", f"{summary['candidate_pairs_evaluated']:,}", f"-{summary['blocking_reduction_pct']:.1f}%")
    c3.metric("Blocked Conflicts", f"{len(conflicts_df):,}")
    c4.metric("Transitive Guards Hit", f"{summary['blocked_transitive_merges']:,}")

    ch_left, ch_right = st.columns([1.0, 1.45], gap="medium")
    with ch_left:
        st.markdown('<div class="sec-title">Conflicts Blocked by Attribute</div>', unsafe_allow_html=True)
        ct_df = _extract_conflict_types(pair_df)
        if not ct_df.empty:
            ct_chart = (
                alt.Chart(ct_df)
                .mark_bar(color="#EF4444", cornerRadiusTopRight=6, cornerRadiusBottomRight=6, size=18)
                .encode(
                    x=alt.X("blocked_pairs:Q", title="Blocked Pairs"),
                    y=alt.Y("attribute:N", sort="-x", title="", axis=alt.Axis(labelOverlap=False, labelLimit=160)),
                    tooltip=["attribute:N", "blocked_pairs:Q"],
                )
                .properties(height=max(260, 32 * len(ct_df)), padding={"right": 18, "bottom": 6})
            )
            st.altair_chart(ct_chart, width="stretch")
        else:
            st.info("No hard conflicts detected.")

    with ch_right:
        if conflicts_df.empty:
            st.info("No blocked conflict pairs to inspect for this dataset.")
        else:
            top_n = st.slider("Inspect top N highest-similarity blocked pairs", 10, 120, 25, 5)
            title_map = match_df.set_index("id")["title"].to_dict() if not match_df.empty else {}
            price_map = match_df.set_index("id")["price"].to_dict() if not match_df.empty else {}
            top_cf = conflicts_df.head(top_n).copy()
            top_cf["pair"] = top_cf["id_a"] + " ↔ " + top_cf["id_b"]
            top_cf["title_a"] = top_cf["id_a"].map(title_map)
            top_cf["title_b"] = top_cf["id_b"].map(title_map)
            top_cf["price_a"] = top_cf["id_a"].map(price_map)
            top_cf["price_b"] = top_cf["id_b"].map(price_map)

            st.dataframe(
                top_cf[["pair", "text_score", "conflicts", "price_a", "price_b", "title_a", "title_b"]],
                width="stretch",
                hide_index=True,
                height=380,
                column_config={
                    "pair": st.column_config.TextColumn("Pair", width=115),
                    "text_score": st.column_config.ProgressColumn("Text Sim", min_value=0.0, max_value=1.0, format="%.2f", width=95),
                    "conflicts": st.column_config.TextColumn("Blocked Reason(s)", width=210),
                    "price_a": st.column_config.NumberColumn("₹ A", format="₹%,.0f", width=72),
                    "price_b": st.column_config.NumberColumn("₹ B", format="₹%,.0f", width=72),
                    "title_a": st.column_config.TextColumn("Title A", width=260),
                    "title_b": st.column_config.TextColumn("Title B", width=260),
                },
            )


# ---- TAB 4: Why Hybrid Matching? ----
with tab_hybrid:
    st.markdown(
        '<div class="callout-info">'
        '<strong>Raw TF-IDF vs. Hybrid Entity Resolution:</strong> Pure bag-of-words TF-IDF cosine similarity fails '
        'in two opposite ways: it over-scores near-identical titles that differ on critical specs (e.g., '
        '<em>Certified Renewed</em> vs <em>New</em>, <em>Pack of 2</em> vs <em>Single</em>, <em>P7</em> vs <em>P7 Pro</em>), '
        'and it under-scores true duplicates with typos, promotional noise, reordered words, or unit variants. '
        'All numbers below are computed dynamically on the active dataset.'
        '</div>',
        unsafe_allow_html=True,
    )

    hc_1, hc_2 = st.columns(2, gap="medium")
    with hc_1:
        raw_high_cutoff = st.slider(
            "High Raw TF-IDF Cutoff (False-Positive Trap)",
            min_value=0.30,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Show attribute-blocked conflict pairs whose raw unnormalized TF-IDF cosine similarity is at or above this value.",
        )
    with hc_2:
        raw_low_cutoff = st.slider(
            "Low Raw TF-IDF Cutoff (Rescued True Matches)",
            min_value=0.20,
            max_value=0.85,
            value=0.55,
            step=0.05,
            help="Show true same-group matches with matching attributes whose raw TF-IDF cosine similarity is below this value.",
        )

    hybrid_comp = compute_hybrid_comparison_cached(
        df_json=df_json_split,
        match_threshold=match_threshold,
        review_threshold=review_threshold,
        raw_high_cutoff=raw_high_cutoff,
        raw_low_cutoff=raw_low_cutoff,
    )
    hsum = hybrid_comp.summary
    hpairs = hybrid_comp.pairs_df
    rejected_df = hybrid_comp.rejected_high_tfidf_df
    rescued_df = hybrid_comp.rescued_low_tfidf_df

    hm1, hm2, hm3, hm4 = st.columns(4)
    hm1.metric(
        "High-TF-IDF Conflicts Blocked",
        f"{hsum['raw_tfidf_false_positives_blocked']:,}",
        f"Raw TF-IDF ≥ {raw_high_cutoff:.2f}",
    )
    hm2.metric(
        "Low-TF-IDF Matches Rescued",
        f"{hsum['low_tfidf_matches_rescued']:,}",
        f"Raw TF-IDF < {raw_low_cutoff:.2f}",
    )
    hm3.metric(
        "Conflicts: Raw vs Hybrid",
        _fmt_pct_or_na(hsum["mean_raw_tfidf_conflicts"]),
        f"Hybrid: {_fmt_pct_or_na(hsum['mean_hybrid_score_conflicts'])}",
    )
    hm4.metric(
        "Matches: Raw vs Hybrid",
        _fmt_pct_or_na(hsum["mean_raw_tfidf_matches"]),
        f"Hybrid: {_fmt_pct_or_na(hsum['mean_hybrid_score_matches'])}",
    )

    if hpairs.empty:
        st.info("No candidate pairs available to compare raw TF-IDF against hybrid matching.")
    else:
        st.markdown('<div class="sec-title">Raw TF-IDF vs. Hybrid Score Across Candidate Pairs</div>', unsafe_allow_html=True)
        plot_src = hpairs.copy()
        plot_src["outcome"] = "Non-Match"
        plot_src.loc[plot_src["is_conflict"].fillna(False).astype(bool), "outcome"] = "Blocked by Attribute Guard"
        plot_src.loc[plot_src["same_group"].fillna(False).astype(bool), "outcome"] = "Same-Group Match"

        # Sample Non-Match points if very large so chart stays responsive while keeping all conflicts & matches
        non_match = plot_src[plot_src["outcome"] == "Non-Match"]
        if len(non_match) > 1500:
            non_match = non_match.sample(1500, random_state=42)
        chart_df = pd.concat(
            [
                non_match,
                plot_src[plot_src["outcome"] != "Non-Match"],
            ],
            ignore_index=True,
        )

        scatter = (
            alt.Chart(chart_df)
            .mark_circle(size=42, opacity=0.68)
            .encode(
                x=alt.X("raw_tfidf:Q", title="Raw TF-IDF Cosine Similarity", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("confidence:Q", title="Hybrid Pipeline Score", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "outcome:N",
                    scale=alt.Scale(
                        domain=["Same-Group Match", "Blocked by Attribute Guard", "Non-Match"],
                        range=["#16A34A", "#EF4444", "#94A3B8"],
                    ),
                    legend=alt.Legend(title=""),
                ),
                tooltip=[
                    alt.Tooltip("pair:N", title="Pair"),
                    alt.Tooltip("outcome:N", title="Outcome"),
                    alt.Tooltip("raw_tfidf:Q", title="Raw TF-IDF", format=".2f"),
                    alt.Tooltip("confidence:Q", title="Hybrid Score", format=".2f"),
                    alt.Tooltip("attr_match_ratio:Q", title="Attr Match", format=".2f"),
                    alt.Tooltip("conflicts:N", title="Conflicts"),
                    alt.Tooltip("agreements:N", title="Agreements"),
                ],
            )
            .properties(height=340)
        )
        st.altair_chart(scatter, width="stretch")

        # Section 1: High Raw TF-IDF, Rejected by Attribute Guards
        st.markdown(
            '<div class="sec-title">1. High Raw TF-IDF Pairs Rejected by Attribute Guards</div>',
            unsafe_allow_html=True,
        )
        if rejected_df.empty:
            st.info(f"No attribute-blocked conflict pairs found with Raw TF-IDF ≥ {raw_high_cutoff:.2f}.")
        else:
            st.dataframe(
                rejected_df[
                    [
                        "pair",
                        "raw_tfidf",
                        "confidence",
                        "attr_match_ratio",
                        "conflicts",
                        "title_a",
                        "title_b",
                        "price_a",
                        "price_b",
                        "explanation",
                    ]
                ].head(50),
                width="stretch",
                hide_index=True,
                height=300,
                column_config={
                    "pair": st.column_config.TextColumn("Pair", width=110),
                    "raw_tfidf": st.column_config.ProgressColumn("Raw TF-IDF", min_value=0.0, max_value=1.0, format="%.2f", width=105),
                    "confidence": st.column_config.ProgressColumn("Hybrid Score", min_value=0.0, max_value=1.0, format="%.2f", width=105),
                    "attr_match_ratio": st.column_config.NumberColumn("Attr Match", format="%.2f", width=85),
                    "conflicts": st.column_config.TextColumn("Rejected Guard Reason(s)", width=210),
                    "price_a": st.column_config.NumberColumn("₹ A", format="₹%,.0f", width=75),
                    "price_b": st.column_config.NumberColumn("₹ B", format="₹%,.0f", width=75),
                },
            )

            rej_labels = {
                r["pair"]: f"{r['pair']}  ·  Raw TF-IDF {r['raw_tfidf']:.2f} vs Hybrid {r['confidence']:.2f}  —  {r['conflicts']}"
                for _, r in rejected_df.head(50).iterrows()
            }
            chosen_rej = st.selectbox(
                "Inspect Rejected High-Similarity Pair",
                options=list(rej_labels.keys()),
                format_func=lambda p: rej_labels[p],
                key="hybrid_rejected_picker",
            )
            rr = rejected_df[rejected_df["pair"] == chosen_rej].iloc[0]
            rc1, rc2 = st.columns(2, gap="medium")
            with rc1:
                st.markdown(
                    f'<div class="listing-card">'
                    f'<div class="lc-head"><span class="lc-id">{_esc(rr["id_a"])}</span>'
                    f'<span class="lc-price">{fmt_inr(rr["price_a"]) if pd.notna(rr["price_a"]) else "—"}</span></div>'
                    f'<div class="lc-title">{_esc(rr["title_a"])}</div>'
                    f'<div class="lc-raw">Details: {_esc(rr["details_a"]) or "—"}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with rc2:
                st.markdown(
                    f'<div class="listing-card">'
                    f'<div class="lc-head"><span class="lc-id">{_esc(rr["id_b"])}</span>'
                    f'<span class="lc-price">{fmt_inr(rr["price_b"]) if pd.notna(rr["price_b"]) else "—"}</span></div>'
                    f'<div class="lc-title">{_esc(rr["title_b"])}</div>'
                    f'<div class="lc-raw">Details: {_esc(rr["details_b"]) or "—"}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            st.caption(
                f"**Raw TF-IDF:** `{rr['raw_tfidf']:.3f}` | **Hybrid Score:** `{rr['confidence']:.3f}` | "
                f"**Conflict(s):** {rr['conflicts']} | **Explanation:** {rr['explanation']}"
            )

        # Section 2: Inverse Case — Low Raw TF-IDF, Matching Attributes & Same Group
        st.markdown(
            '<div class="sec-title">2. Inverse Case: Low Raw TF-IDF Rescued by Hybrid &amp; Matching Attributes</div>',
            unsafe_allow_html=True,
        )
        if rescued_df.empty:
            st.info(f"No same-group matching pairs found with Raw TF-IDF < {raw_low_cutoff:.2f} and matching attributes.")
        else:
            st.dataframe(
                rescued_df[
                    [
                        "pair",
                        "raw_tfidf",
                        "confidence",
                        "attr_match_ratio",
                        "agreements",
                        "title_a",
                        "title_b",
                        "price_a",
                        "price_b",
                        "explanation",
                    ]
                ].head(50),
                width="stretch",
                hide_index=True,
                height=300,
                column_config={
                    "pair": st.column_config.TextColumn("Pair", width=110),
                    "raw_tfidf": st.column_config.ProgressColumn("Raw TF-IDF", min_value=0.0, max_value=1.0, format="%.2f", width=105),
                    "confidence": st.column_config.ProgressColumn("Hybrid Score", min_value=0.0, max_value=1.0, format="%.2f", width=105),
                    "attr_match_ratio": st.column_config.NumberColumn("Attr Match", format="%.2f", width=85),
                    "agreements": st.column_config.TextColumn("Matched Attributes", width=210),
                    "price_a": st.column_config.NumberColumn("₹ A", format="₹%,.0f", width=75),
                    "price_b": st.column_config.NumberColumn("₹ B", format="₹%,.0f", width=75),
                },
            )

            res_labels = {
                r["pair"]: f"{r['pair']}  ·  Raw TF-IDF {r['raw_tfidf']:.2f} → Hybrid {r['confidence']:.2f}  —  {r['agreements']}"
                for _, r in rescued_df.head(50).iterrows()
            }
            chosen_res = st.selectbox(
                "Inspect Rescued Low-Similarity Match",
                options=list(res_labels.keys()),
                format_func=lambda p: res_labels[p],
                key="hybrid_rescued_picker",
            )
            mr = rescued_df[rescued_df["pair"] == chosen_res].iloc[0]
            mc1, mc2 = st.columns(2, gap="medium")
            with mc1:
                st.markdown(
                    f'<div class="listing-card">'
                    f'<div class="lc-head"><span class="lc-id">{_esc(mr["id_a"])}</span>'
                    f'<span class="lc-price">{fmt_inr(mr["price_a"]) if pd.notna(mr["price_a"]) else "—"}</span></div>'
                    f'<div class="lc-title">{_esc(mr["title_a"])}</div>'
                    f'<div class="lc-raw">Details: {_esc(mr["details_a"]) or "—"}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with mc2:
                st.markdown(
                    f'<div class="listing-card">'
                    f'<div class="lc-head"><span class="lc-id">{_esc(mr["id_b"])}</span>'
                    f'<span class="lc-price">{fmt_inr(mr["price_b"]) if pd.notna(mr["price_b"]) else "—"}</span></div>'
                    f'<div class="lc-title">{_esc(mr["title_b"])}</div>'
                    f'<div class="lc-raw">Details: {_esc(mr["details_b"]) or "—"}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            st.caption(
                f"**Raw TF-IDF:** `{mr['raw_tfidf']:.3f}` | **Hybrid Score:** `{mr['confidence']:.3f}` | "
                f"**Attr Match:** `{mr['attr_match_ratio']:.2f}` | **Agreements:** {mr['agreements']} | "
                f"**Explanation:** {mr['explanation']}"
            )


# ---- TAB 5: Interactive Pair Inspector (with What-If Mode) ----
with tab_inspector:
    st.markdown(
        '<div class="callout-info">'
        '<strong>Interactive Pair Inspector:</strong> Pick any two listings by ID (or load a challenging example) '
        'to inspect original titles, normalized text, extracted attributes, TF-IDF &amp; RapidFuzz scores, and the '
        'merge/reject decision. Toggle <strong>What-if Mode</strong> to edit either listing dynamically without altering the dataset.'
        '</div>',
        unsafe_allow_html=True,
    )

    if len(raw_df) < 2:
        st.info("Need at least 2 listings in the dataset to inspect a pair.")
    else:
        id_options = raw_df["id"].astype(str).tolist()
        id_set = set(id_options)
        raw_by_id = raw_df.assign(_id_str=raw_df["id"].astype(str)).drop_duplicates(subset=["_id_str"]).set_index("_id_str")

        if "inspector_id_a" not in st.session_state or st.session_state["inspector_id_a"] not in id_set:
            st.session_state["inspector_id_a"] = id_options[0]
        if "inspector_id_b" not in st.session_state or st.session_state["inspector_id_b"] not in id_set:
            st.session_state["inspector_id_b"] = id_options[1]

        # Build challenging preset buttons dynamically from the active dataset
        preset_candidates: list[tuple[str, str, str]] = [
            ("Condition Conflict (New vs Renewed)", "L-003", "L-004"),
            ("Model Conflict (P7 vs P7 Pro)", "L-016", "L-064"),
            ("Pack Conflict (Single vs 2-Pack)", "L-070", "L-093"),
            ("Color Alias Match (Rose/Pink Gold)", "L-197", "L-278"),
            ("True Match (Renewed Nexa P8)", "L-004", "L-143"),
        ]
        available_presets = [
            (lbl, a, b) for lbl, a, b in preset_candidates if a in id_set and b in id_set
        ]
        if not available_presets and not pair_df.empty:
            cf_rows = pair_df[pair_df["is_conflict"].fillna(False).astype(bool)].sort_values("text_score", ascending=False)
            if not cf_rows.empty:
                available_presets.append(("Top Conflict Pair", str(cf_rows.iloc[0]["id_a"]), str(cf_rows.iloc[0]["id_b"])))
            m_rows = pair_df[pair_df["same_group"].fillna(False).astype(bool)].sort_values("confidence", ascending=False)
            if not m_rows.empty:
                available_presets.append(("Top Matched Pair", str(m_rows.iloc[0]["id_a"]), str(m_rows.iloc[0]["id_b"])))

        if available_presets:
            st.markdown('<div class="sec-sub">Preloaded Challenging Examples</div>', unsafe_allow_html=True)
            pcols = st.columns(len(available_presets), gap="small")
            for idx_p, (p_label, p_a, p_b) in enumerate(available_presets):
                with pcols[idx_p]:
                    if st.button(p_label, key=f"insp_preset_{idx_p}", width="stretch"):
                        st.session_state["inspector_id_a"] = p_a
                        st.session_state["inspector_id_b"] = p_b
                        st.rerun()

        sel_c1, sel_c2, sel_c3 = st.columns([1.2, 1.2, 1.0], gap="medium")
        with sel_c1:
            chosen_a = st.selectbox(
                "Listing A ID",
                options=id_options,
                index=id_options.index(st.session_state["inspector_id_a"]),
                format_func=lambda lid: f"{lid} · {str(raw_by_id.loc[lid, 'title'])[:52]}",
                key="inspector_select_a",
            )
            st.session_state["inspector_id_a"] = chosen_a
        with sel_c2:
            chosen_b = st.selectbox(
                "Listing B ID",
                options=id_options,
                index=id_options.index(st.session_state["inspector_id_b"]),
                format_func=lambda lid: f"{lid} · {str(raw_by_id.loc[lid, 'title'])[:52]}",
                key="inspector_select_b",
            )
            st.session_state["inspector_id_b"] = chosen_b
        with sel_c3:
            st.markdown("<div style='height:1.55rem;'></div>", unsafe_allow_html=True)
            what_if_mode = st.toggle(
                "What-if Mode (edit details)",
                value=False,
                help="Modify either listing's fields and recalculate dynamically without altering the dataset.",
            )

        row_a = raw_by_id.loc[chosen_a]
        row_b = raw_by_id.loc[chosen_b]

        listing_a_data: dict[str, object] = {
            "id": chosen_a,
            "title": str(row_a["title"] or ""),
            "details": "" if pd.isna(row_a["details"]) else str(row_a["details"]),
            "brand": str(row_a["brand"] or ""),
            "category": str(row_a["category"] or ""),
            "price": float(row_a["price"]) if pd.notna(row_a["price"]) else 0.0,
        }
        listing_b_data: dict[str, object] = {
            "id": chosen_b,
            "title": str(row_b["title"] or ""),
            "details": "" if pd.isna(row_b["details"]) else str(row_b["details"]),
            "brand": str(row_b["brand"] or ""),
            "category": str(row_b["category"] or ""),
            "price": float(row_b["price"]) if pd.notna(row_b["price"]) else 0.0,
        }

        if what_if_mode:
            wi_1, wi_2 = st.columns(2, gap="medium")
            with wi_1:
                st.markdown(f"**Edit Listing A ({chosen_a})**")
                listing_a_data["title"] = st.text_input("Title A", value=str(listing_a_data["title"]), key=f"wi_title_a_{chosen_a}")
                listing_a_data["details"] = st.text_input("Details A", value=str(listing_a_data["details"]), key=f"wi_det_a_{chosen_a}")
                wa1, wa2, wa3 = st.columns(3)
                with wa1:
                    listing_a_data["brand"] = st.text_input("Brand A", value=str(listing_a_data["brand"]), key=f"wi_brand_a_{chosen_a}")
                with wa2:
                    listing_a_data["category"] = st.text_input("Category A", value=str(listing_a_data["category"]), key=f"wi_cat_a_{chosen_a}")
                with wa3:
                    listing_a_data["price"] = st.number_input("Price A (₹)", min_value=0.0, value=float(listing_a_data["price"]), step=50.0, key=f"wi_price_a_{chosen_a}")
            with wi_2:
                st.markdown(f"**Edit Listing B ({chosen_b})**")
                listing_b_data["title"] = st.text_input("Title B", value=str(listing_b_data["title"]), key=f"wi_title_b_{chosen_b}")
                listing_b_data["details"] = st.text_input("Details B", value=str(listing_b_data["details"]), key=f"wi_det_b_{chosen_b}")
                wb1, wb2, wb3 = st.columns(3)
                with wb1:
                    listing_b_data["brand"] = st.text_input("Brand B", value=str(listing_b_data["brand"]), key=f"wi_brand_b_{chosen_b}")
                with wb2:
                    listing_b_data["category"] = st.text_input("Category B", value=str(listing_b_data["category"]), key=f"wi_cat_b_{chosen_b}")
                with wb3:
                    listing_b_data["price"] = st.number_input("Price B (₹)", min_value=0.0, value=float(listing_b_data["price"]), step=50.0, key=f"wi_price_b_{chosen_b}")

        insp = inspect_pair_with_pipeline(
            catalog_df=raw_df,
            listing_a=listing_a_data,
            listing_b=listing_b_data,
            match_threshold=match_threshold,
        )
        ps: PairScore = insp["pair_score"]
        passes_blocking: bool = bool(insp["passes_blocking"])
        norm_a: dict[str, str] = insp["norm_a"]
        norm_b: dict[str, str] = insp["norm_b"]
        attr_a: ProductAttributes = insp["attr_a"]
        attr_b: ProductAttributes = insp["attr_b"]

        if chosen_a == chosen_b and not what_if_mode:
            decision_label = "SAME LISTING (Self-Pair)"
            banner_cls = "outcome-new"
            decision_reason = "Select two different listing IDs (or enable What-if Mode) to compare distinct listings."
        elif not passes_blocking:
            decision_label = "REJECT — Blocked by (Category, Brand) Blocking"
            banner_cls = "outcome-reject"
            decision_reason = (
                f"Incompatible brand/category blocks ({listing_a_data['category']} / {listing_a_data['brand']} vs "
                f"{listing_b_data['category']} / {listing_b_data['brand']}); not evaluated as a candidate pair."
            )
        elif ps.is_conflict:
            decision_label = "REJECT — Hard Attribute Conflict"
            banner_cls = "outcome-reject"
            decision_reason = ps.explanation
        elif ps.is_match:
            if ps.confidence < review_threshold or ps.unknown_attrs or ps.alias_notes:
                decision_label = "MERGE (Flagged for Review)"
                banner_cls = "outcome-review"
            else:
                decision_label = "MERGE — Valid Product Match"
                banner_cls = "outcome-match"
            decision_reason = ps.explanation
        else:
            decision_label = "REJECT — Below Merge Threshold"
            banner_cls = "outcome-reject"
            decision_reason = f"{ps.explanation} (score {ps.confidence:.2f} < merge threshold {match_threshold:.2f})"

        what_if_tag = " · What-if Simulation" if what_if_mode else ""
        st.markdown(
            f'<div class="outcome-banner {banner_cls}">'
            f'<div class="outcome-title">Decision: {_esc(decision_label)}{_esc(what_if_tag)}</div>'
            f'<div class="outcome-reason">{_esc(decision_reason)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Side-by-side original vs normalized cards
        sc_a, sc_b = st.columns(2, gap="medium")
        with sc_a:
            pa_txt = fmt_inr(insp["price_a"]) if insp["price_a"] is not None else "—"
            st.markdown(
                f'<div class="listing-card">'
                f'<div class="lc-head"><span class="lc-id">Listing A · {_esc(chosen_a)}</span>'
                f'<span class="lc-price">{pa_txt}</span></div>'
                f'<div class="lc-title">{_esc(listing_a_data["title"])}</div>'
                f'<div class="lc-raw"><strong>Details:</strong> {_esc(listing_a_data["details"]) or "—"}<br>'
                f'<strong>Brand / Category:</strong> {_esc(listing_a_data["brand"])} · {_esc(listing_a_data["category"])}<br>'
                f'<strong>Normalized Text:</strong> <code>{_esc(norm_a["norm_combined"])}</code></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with sc_b:
            pb_txt = fmt_inr(insp["price_b"]) if insp["price_b"] is not None else "—"
            st.markdown(
                f'<div class="listing-card">'
                f'<div class="lc-head"><span class="lc-id">Listing B · {_esc(chosen_b)}</span>'
                f'<span class="lc-price">{pb_txt}</span></div>'
                f'<div class="lc-title">{_esc(listing_b_data["title"])}</div>'
                f'<div class="lc-raw"><strong>Details:</strong> {_esc(listing_b_data["details"]) or "—"}<br>'
                f'<strong>Brand / Category:</strong> {_esc(listing_b_data["brand"])} · {_esc(listing_b_data["category"])}<br>'
                f'<strong>Normalized Text:</strong> <code>{_esc(norm_b["norm_combined"])}</code></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Similarity & Confidence Breakdown
        st.markdown('<div class="sec-title">Similarity &amp; Confidence Breakdown</div>', unsafe_allow_html=True)
        sm1, sm2, sm3, sm4, sm5, sm6 = st.columns(6)
        sm1.metric("Word TF-IDF", f"{ps.word_tfidf:.1%}")
        sm2.metric("Char TF-IDF", f"{ps.char_tfidf:.1%}")
        sm3.metric("RapidFuzz Sort", f"{ps.fuzz_sort:.1%}")
        sm4.metric("RapidFuzz Set", f"{ps.fuzz_set:.1%}")
        sm5.metric("Attr Agreement", f"{ps.attr_match_ratio:.1%}")
        sm6.metric("Final Confidence", f"{ps.confidence:.1%}")

        score_chart_df = pd.DataFrame(
            [
                {"Signal": "Word TF-IDF (25%)", "Score": ps.word_tfidf},
                {"Signal": "Char TF-IDF (25%)", "Score": ps.char_tfidf},
                {"Signal": "RapidFuzz Sort (25%)", "Score": ps.fuzz_sort},
                {"Signal": "RapidFuzz Set (15%)", "Score": ps.fuzz_set},
                {"Signal": "Attr Agreement (10%)", "Score": ps.attr_match_ratio},
                {"Signal": "Final Confidence", "Score": ps.confidence},
            ]
        )
        sig_chart = (
            alt.Chart(score_chart_df)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, size=18)
            .encode(
                x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score (0.0 – 1.0)"),
                y=alt.Y("Signal:N", sort=None, title=""),
                color=alt.condition(
                    alt.datum.Signal == "Final Confidence",
                    alt.value("#16A34A" if ps.is_match and passes_blocking else "#DC2626"),
                    alt.value("#4F46E5"),
                ),
                tooltip=[alt.Tooltip("Signal:N"), alt.Tooltip("Score:Q", format=".3f")],
            )
            .properties(height=210)
        )
        st.altair_chart(sig_chart, width="stretch")

        # Color-coded Attribute Comparison (Green = Match, Red = Conflict, Amber = Missing)
        st.markdown('<div class="sec-title">Extracted Attribute Comparison</div>', unsafe_allow_html=True)
        conflict_text = " | ".join(ps.conflicts).lower()
        agreement_set = {a.lower() for a in ps.agreements}
        unknown_set = {u.lower() for u in ps.unknown_attrs}

        attr_specs: list[tuple[str, object, object]] = [
            ("condition", attr_a.condition or "standard", attr_b.condition or "standard"),
            ("pack_qty", attr_a.pack_qty or 1, attr_b.pack_qty or 1),
            ("product_type", attr_a.product_type, attr_b.product_type),
            ("model", attr_a.model, attr_b.model),
            ("compatible_with", attr_a.compatible_with, attr_b.compatible_with),
            ("ram", attr_a.ram, attr_b.ram),
            ("storage", attr_a.storage, attr_b.storage),
            ("color", attr_a.color, attr_b.color),
            ("size", attr_a.size, attr_b.size),
            ("capacity", attr_a.capacity, attr_b.capacity),
            ("wattage", attr_a.wattage, attr_b.wattage),
        ]

        for attr_name, val_a, val_b in attr_specs:
            disp_a = "—" if val_a is None else str(val_a)
            disp_b = "—" if val_b is None else str(val_b)
            if attr_name in ("condition", "pack_qty"):
                if f"{attr_name} (" in conflict_text:
                    row_cls, badge_cls, status_lbl = "attr-cmp-conflict", "badge-conflict", "CONFLICT"
                elif val_a == val_b:
                    row_cls, badge_cls, status_lbl = "attr-cmp-match", "badge-match", "MATCH"
                else:
                    row_cls, badge_cls, status_lbl = "attr-cmp-conflict", "badge-conflict", "CONFLICT"
            elif val_a is None and val_b is None:
                row_cls, badge_cls, status_lbl = "attr-cmp-none", "badge-none", "NOT SET"
            elif f"{attr_name} (" in conflict_text:
                row_cls, badge_cls, status_lbl = "attr-cmp-conflict", "badge-conflict", "CONFLICT"
            elif attr_name in unknown_set or (val_a is None) != (val_b is None):
                row_cls, badge_cls, status_lbl = "attr-cmp-missing", "badge-missing", "MISSING"
            elif attr_name in agreement_set or str(val_a).lower() == str(val_b).lower():
                row_cls, badge_cls, status_lbl = "attr-cmp-match", "badge-match", "MATCH"
            else:
                row_cls, badge_cls, status_lbl = "attr-cmp-match", "badge-match", "MATCH"

            st.markdown(
                f'<div class="attr-cmp-grid {row_cls}">'
                f'<span class="attr-cmp-name">{_esc(attr_name)}</span>'
                f'<span><strong>A:</strong> {_esc(disp_a)}</span>'
                f'<span><strong>B:</strong> {_esc(disp_b)}</span>'
                f'<span class="attr-cmp-badge {badge_cls}">{status_lbl}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ---- TAB 6: Test New Listing (Non-Mutating Sandbox) ----
with tab_test:
    st.markdown(
        '<div class="callout-info">'
        '<strong>Live Single-Listing Evaluation:</strong> Test how a hypothetical incoming listing would be scored '
        'against the resolved catalog using the exact same normalization, attribute extraction, compatible '
        '<code>(category, brand)</code> blocking, hybrid TF-IDF + RapidFuzz scoring, and complete-linkage conflict '
        'guards—<strong>without modifying existing groups</strong>.'
        '</div>',
        unsafe_allow_html=True,
    )

    if "test_listing_inputs" not in st.session_state:
        st.session_state["test_listing_inputs"] = {
            "title": "Auralis Buds 4 Wireless Earbuds (Lavender)",
            "brand": "Auralis",
            "category": "Audio",
            "specifications": "Bluetooth 5.3, Lavender, Sealed Pack",
            "price": 1799.0,
        }

    ex_c1, ex_c2, ex_c3, ex_c4 = st.columns([1, 1, 1, 1], gap="small")
    with ex_c1:
        if st.button("Example: Likely Match", width="stretch"):
            st.session_state["test_listing_inputs"] = {
                "title": "Auralis Buds 4 Wireless Earbuds (Lavender)",
                "brand": "Auralis",
                "category": "Audio",
                "specifications": "Lavender, Sealed Pack",
                "price": 1799.0,
            }
            st.rerun()
    with ex_c2:
        if st.button("Example: Conflict / New Variant", width="stretch"):
            st.session_state["test_listing_inputs"] = {
                "title": "Nexa P8 5G Smartphone 8GB 256GB Midnight Black",
                "brand": "Nexa",
                "category": "Mobiles",
                "specifications": "8GB RAM, 256GB Storage, Certified Renewed",
                "price": 12999.0,
            }
            st.rerun()
    with ex_c3:
        if st.button("Example: Brand New SKU", width="stretch"):
            st.session_state["test_listing_inputs"] = {
                "title": "OrbitX Pro Mechanical Keyboard 75% Hot-Swap RGB",
                "brand": "OrbitX",
                "category": "Electronics",
                "specifications": "Linear Switches, USB-C, Matte Black",
                "price": 4499.0,
            }
            st.rerun()
    with ex_c4:
        if st.button("Clear Fields", width="stretch"):
            st.session_state["test_listing_inputs"] = {
                "title": "",
                "brand": "",
                "category": "",
                "specifications": "",
                "price": 0.0,
            }
            st.rerun()

    defaults = st.session_state["test_listing_inputs"]
    with st.form("test_new_listing_form"):
        t_col1, t_col2 = st.columns([2.2, 1.0], gap="medium")
        with t_col1:
            new_title = st.text_input("Listing Title *", value=defaults["title"], placeholder="e.g., Nexa P8 5G Smartphone 8GB 256GB Midnight Black")
            new_specs = st.text_input("Specifications / Details", value=defaults["specifications"], placeholder="e.g., Lavender, Pack of 1, 65W, Certified Renewed")
        with t_col2:
            new_brand = st.text_input("Brand", value=defaults["brand"], placeholder="e.g., Nexa")
            new_cat = st.text_input("Category", value=defaults["category"], placeholder="e.g., Mobiles")
            new_price = st.number_input("Price (₹, optional — 0 to omit)", min_value=0.0, value=float(defaults["price"]), step=50.0)

        submitted_test = st.form_submit_button("Evaluate Incoming Listing", type="primary")

    if submitted_test:
        st.session_state["test_listing_inputs"] = {
            "title": new_title,
            "brand": new_brand,
            "category": new_cat,
            "specifications": new_specs,
            "price": float(new_price),
        }
        if not new_title.strip():
            st.warning("Please enter a listing title to evaluate.")
        else:
            eval_res = evaluate_new_listing(
                catalog_df=raw_df,
                title=new_title,
                brand=new_brand,
                category=new_cat,
                specifications=new_specs,
                price=float(new_price) if new_price > 0 else None,
                catalog_result=result,
                match_threshold=match_threshold,
                review_threshold=review_threshold,
            )

            banner_cls = {
                "Match": "outcome-match",
                "Review": "outcome-review",
                "New Product": "outcome-new",
            }.get(eval_res.outcome, "outcome-new")
            group_tag = f" → {eval_res.suggested_group_id}" if eval_res.suggested_group_id else ""
            st.markdown(
                f'<div class="outcome-banner {banner_cls}">'
                f'<div class="outcome-title">Outcome: {_esc(eval_res.outcome)}{_esc(group_tag)}</div>'
                f'<div class="outcome-reason">{_esc(eval_res.outcome_reason)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Catalog Listings", f"{eval_res.total_catalog_listings:,}")
            m2.metric("Compatible Candidates Checked", f"{eval_res.candidates_checked:,}")
            m3.metric("Candidate Groups", f"{len(eval_res.candidate_groups_df):,}")

            with st.expander("Normalized Text & Extracted Attributes", expanded=True):
                st.code(eval_res.normalized_text or "(empty)", language="text")
                st.caption(f"**Extracted attributes:** {eval_res.extracted_attributes.format_summary()}")

            st.markdown('<div class="sec-title">Top Candidate Groups</div>', unsafe_allow_html=True)
            if eval_res.candidate_groups_df.empty:
                st.info("No compatible candidate groups met the near-miss or conflict inspection criteria.")
            else:
                st.dataframe(
                    eval_res.candidate_groups_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "group_id": st.column_config.TextColumn("Group", width="small"),
                        "canonical_product": st.column_config.TextColumn("Canonical Product", width="medium"),
                        "group_size": st.column_config.NumberColumn("Size", width="small"),
                        "best_heuristic_score": st.column_config.ProgressColumn("Best Score", min_value=0.0, max_value=1.0, format="%.2f"),
                        "min_member_score": st.column_config.NumberColumn("Min Score", format="%.2f"),
                        "avg_member_score": st.column_config.NumberColumn("Avg Score", format="%.2f"),
                        "has_conflict": st.column_config.CheckboxColumn("Conflict"),
                        "price_spread_pct": st.column_config.NumberColumn("Price Spread", format="%.1f%%"),
                        "group_outcome": st.column_config.TextColumn("Group Outcome", width="medium"),
                    },
                )

            st.markdown('<div class="sec-title">Top Candidate Listing Pairs</div>', unsafe_allow_html=True)
            if eval_res.candidate_matches_df.empty:
                st.info("No compatible candidate listings found in the same (category, brand) block.")
            else:
                st.dataframe(
                    eval_res.candidate_matches_df[
                        [
                            "id",
                            "group_id",
                            "seller",
                            "title",
                            "price",
                            "heuristic_score",
                            "text_score",
                            "attr_match_ratio",
                            "is_conflict",
                            "conflicts",
                            "agreements",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "id": st.column_config.TextColumn("ID", width="small"),
                        "group_id": st.column_config.TextColumn("Group", width="small"),
                        "price": st.column_config.NumberColumn("Price", format="₹%,.0f"),
                        "heuristic_score": st.column_config.ProgressColumn("Heuristic Score", min_value=0.0, max_value=1.0, format="%.2f"),
                        "text_score": st.column_config.NumberColumn("Text Sim", format="%.2f"),
                        "attr_match_ratio": st.column_config.NumberColumn("Attr Match", format="%.2f"),
                        "is_conflict": st.column_config.CheckboxColumn("Conflict"),
                    },
                )


# ---- TAB 5: Analytics & Diagnostics ----
with tab_analytics:
    if group_sum_df.empty:
        st.info("No listings in the current dataset to display analytics.")
    if not group_sum_df.empty:
        a1, a2 = st.columns(2, gap="medium")
        with a1:
            st.markdown('<div class="sec-title">Listings vs Distinct Products by Category</div>', unsafe_allow_html=True)
            cat_agg = (
                group_sum_df.groupby("category", as_index=False)
                .agg(Distinct_Products=("group_id", "count"), Total_Listings=("listing_count", "sum"))
                .melt(id_vars="category", var_name="Metric", value_name="Count")
            )
            cat_agg["Metric"] = cat_agg["Metric"].str.replace("_", " ")
            cat_chart = (
                alt.Chart(cat_agg)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X(
                        "category:N",
                        sort="-y",
                        title="",
                        axis=alt.Axis(labelAngle=-28, labelOverlap=False, labelLimit=180),
                    ),
                    y=alt.Y("Count:Q", title="Count"),
                    color=alt.Color(
                        "Metric:N",
                        scale=alt.Scale(domain=["Total Listings", "Distinct Products"], range=["#CBD5E1", "#4F46E5"]),
                        legend=alt.Legend(title=""),
                    ),
                    xOffset="Metric:N",
                    tooltip=["category:N", "Metric:N", "Count:Q"],
                )
                .properties(height=340, padding={"right": 12, "bottom": 12})
            )
            st.altair_chart(cat_chart, width="stretch")

        with a2:
            st.markdown('<div class="sec-title">Deduplication Rate by Brand</div>', unsafe_allow_html=True)
            brand_agg = (
                group_sum_df.groupby("brand", as_index=False)
                .agg(groups=("group_id", "count"), listings=("listing_count", "sum"))
            )
            brand_agg["dedup_pct"] = (1 - brand_agg["groups"] / brand_agg["listings"]) * 100.0
            b_chart = (
                alt.Chart(brand_agg)
                .mark_bar(color="#0EA5E9", cornerRadiusTopRight=5, cornerRadiusBottomRight=5, size=16)
                .encode(
                    x=alt.X("dedup_pct:Q", title="% Duplicates Collapsed", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("brand:N", sort="-x", title="", axis=alt.Axis(labelOverlap=False, labelLimit=140)),
                    tooltip=[
                        alt.Tooltip("brand:N", title="Brand"),
                        alt.Tooltip("listings:Q", title="Listings"),
                        alt.Tooltip("groups:Q", title="Distinct Groups"),
                        alt.Tooltip("dedup_pct:Q", title="Collapsed %", format=".1f"),
                    ],
                )
                .properties(height=max(340, 26 * len(brand_agg)), padding={"right": 16, "bottom": 8})
            )
            st.altair_chart(b_chart, width="stretch")

        a3, a4 = st.columns(2, gap="medium")
        with a3:
            st.markdown('<div class="sec-title">Group Size Distribution</div>', unsafe_allow_html=True)
            size_df = group_sum_df["listing_count"].value_counts().sort_index().reset_index()
            size_df.columns = ["size", "groups"]
            sz_chart = (
                alt.Chart(size_df)
                .mark_bar(color="#6366F1", cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("size:O", title="Listings per Product Group", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("groups:Q", title="Number of Groups"),
                    tooltip=[alt.Tooltip("size:O", title="Group Size"), alt.Tooltip("groups:Q", title="Groups")],
                )
                .properties(height=360, padding={"right": 12, "bottom": 8})
            )
            st.altair_chart(sz_chart, width="stretch")

        with a4:
            st.markdown('<div class="sec-title">Seller Lowest-Price Win Rate</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-sub">Share of multi-seller groups where each seller offers the lowest price</div>', unsafe_allow_html=True)
            multi_gids = set(group_sum_df.loc[group_sum_df["listing_count"] > 1, "group_id"])
            multi_m = match_df[match_df["group_id"].isin(multi_gids) & match_df["price"].notna()].copy()
            if not multi_m.empty:
                min_by_g = multi_m.groupby("group_id")["price"].transform("min")
                multi_m["is_lowest"] = multi_m["price"] == min_by_g
                seller_stats = (
                    multi_m.groupby("seller", as_index=False)
                    .agg(appearances=("group_id", "nunique"), lowest_wins=("is_lowest", "sum"))
                )
                seller_stats["win_rate"] = seller_stats["lowest_wins"] / seller_stats["appearances"] * 100.0
                sel_chart = (
                    alt.Chart(seller_stats)
                    .mark_bar(color="#16A34A", cornerRadiusTopRight=5, cornerRadiusBottomRight=5, size=16)
                    .encode(
                        x=alt.X("win_rate:Q", title="Lowest-Price Win Rate (%)"),
                        y=alt.Y("seller:N", sort="-x", title="", axis=alt.Axis(labelOverlap=False, labelLimit=180)),
                        tooltip=[
                            alt.Tooltip("seller:N", title="Seller"),
                            alt.Tooltip("lowest_wins:Q", title="Lowest-Price Wins"),
                            alt.Tooltip("appearances:Q", title="Multi-Seller Groups"),
                            alt.Tooltip("win_rate:Q", title="Win Rate %", format=".1f"),
                        ],
                    )
                    .properties(height=max(360, 26 * len(seller_stats)), padding={"right": 16, "bottom": 8})
                )
                st.altair_chart(sel_chart, width="stretch")
            else:
                st.info("No multi-listing groups with prices to compute seller win rates.")

        st.markdown('<div class="sec-title">Pipeline Run Diagnostics</div>', unsafe_allow_html=True)
        d1, d2 = st.columns([1.25, 1])
        with d1:
            diag_df = pd.DataFrame(
                [
                    {"Metric": "Total Possible Pairs N(N-1)/2", "Value": f"{summary['total_possible_pairs']:,}"},
                    {"Metric": "Candidate Pairs After Blocking", "Value": f"{summary['candidate_pairs_evaluated']:,}"},
                    {"Metric": "Blocking Pair Reduction", "Value": f"{summary['blocking_reduction_pct']:.2f}%"},
                    {"Metric": "Compatible Blocks (Cat, Brand)", "Value": f"{summary['num_blocks']}"},
                    {"Metric": "Transitive Merges Blocked", "Value": f"{summary['blocked_transitive_merges']}"},
                    {"Metric": "Merge / Review Thresholds", "Value": f"{summary['match_threshold']:.2f} / {summary['review_threshold']:.2f}"},
                    {"Metric": "Ground-Truth Labels", "Value": "No labels (not fabricated)"},
                ]
            )
            st.dataframe(
                diag_df,
                width="stretch",
                hide_index=True,
                height=284,
                column_config={
                    "Metric": st.column_config.TextColumn("Metric", width=215),
                    "Value": st.column_config.TextColumn("Value", width=205),
                },
            )
        with d2:
            multi_conf = group_sum_df[group_sum_df["listing_count"] > 1][["confidence"]]
            if not multi_conf.empty:
                c_hist = (
                    alt.Chart(multi_conf)
                    .mark_bar(color="#4F46E5", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("confidence:Q", bin=alt.Bin(maxbins=10), title="Multi-Listing Group Heuristic Score"),
                        y=alt.Y("count()", title="Groups"),
                        tooltip=[alt.Tooltip("count()", title="Groups")],
                    )
                    .properties(height=282)
                )
                st.altair_chart(c_hist, width="stretch")
            else:
                st.info("No multi-listing groups to plot score distribution.")


# ---- TAB 6: System Design (20M Scale Architecture) ----
with tab_design:
    st.markdown(
        '<div class="callout-warn">'
        '<strong>Note on Estimates:</strong> All latency, throughput, and stage-routing percentages below are '
        '<strong>proposed engineering targets</strong>, <em>not</em> benchmarked production measurements. '
        'Only the local Python pipeline results on the active dataset were directly executed in this repository.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sec-title">Interactive Scale Comparison Calculator</div>', unsafe_allow_html=True)
    sc1, sc2, sc3 = st.columns(3, gap="medium")
    with sc1:
        calc_catalog_m = st.number_input("Catalog Size (Millions)", min_value=1.0, max_value=200.0, value=20.0, step=1.0)
    with sc2:
        calc_daily_k = st.number_input("Daily New/Updated Listings (Thousands)", min_value=1.0, max_value=2000.0, value=100.0, step=10.0)
    with sc3:
        calc_top_k = st.slider("Top-K ANN Candidates per Listing", min_value=10, max_value=200, value=50, step=10)

    catalog_n = calc_catalog_m * 1_000_000
    daily_n = calc_daily_k * 1_000
    naive_daily = daily_n * catalog_n
    ann_daily = daily_n * calc_top_k
    reduction_x = naive_daily / max(ann_daily, 1.0)
    pruned_pct = (1.0 - (ann_daily / max(naive_daily, 1.0))) * 100.0

    def _fmt_big(val: float) -> str:
        if val >= 1e12:
            return f"{val / 1e12:.2f}T"
        if val >= 1e9:
            return f"{val / 1e9:.2f}B"
        if val >= 1e6:
            return f"{val / 1e6:.2f}M"
        return f"{val:,.0f}"

    km1, km2, km3, km4 = st.columns(4)
    km1.metric("Naive Daily Comparisons", _fmt_big(naive_daily), f"{int(daily_n):,} × {int(catalog_n):,}")
    km2.metric("ANN Top-K Checks / Day", _fmt_big(ann_daily), f"{int(daily_n):,} × {calc_top_k}")
    km3.metric("Speedup Factor", f"{reduction_x:,.0f}×")
    km4.metric("Comparisons Pruned", f"{pruned_pct:.5f}%")

    st.markdown('<div class="sec-title">Six-Point Production Architecture</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sys-flow-grid">'
        '<div class="sys-flow-step"><div class="sys-flow-num">01 · Retrieval</div><div class="sys-flow-name">Blocking + ANN</div>'
        '<div class="sys-flow-desc">Partition by normalized <code>(category, brand)</code> + MinHash/LSH &amp; model token index; retrieve top-K via hybrid BM25 + dense ANN (FAISS/Qdrant).</div></div>'
        '<div class="sys-flow-step"><div class="sys-flow-num">02 · Streaming</div><div class="sys-flow-name">Kafka Workers</div>'
        '<div class="sys-flow-desc">Process 100K daily updates incrementally (~1.2/sec avg, ~10–25/sec burst) via stateless workers instead of full-catalog daily re-clustering.</div></div>'
        '<div class="sys-flow-step"><div class="sys-flow-num">03 · Clustering</div><div class="sys-flow-name">Canonical Graph</div>'
        '<div class="sys-flow-desc">Store group centroids &amp; attribute profiles in Postgres/CockroachDB + Redis; enforce must-not-link complete-linkage guards incrementally.</div></div>'
        '<div class="sys-flow-step"><div class="sys-flow-num">04 · Scoring</div><div class="sys-flow-name">Two-Stage Tiering</div>'
        '<div class="sys-flow-desc">Deterministic rules + TF-IDF resolve clear matches/conflicts; escalate borderline pairs to LightGBM/XGBoost and &lt;1–2% to human review.</div></div>'
        '<div class="sys-flow-step"><div class="sys-flow-num">05 · Storage</div><div class="sys-flow-name">Sharded Lakehouse</div>'
        '<div class="sys-flow-desc">Persist raw listings &amp; pair decisions in Parquet/Iceberg for Spark/Ray backfills; shard serving ANN indices by category &amp; hot brand.</div></div>'
        '<div class="sys-flow-step"><div class="sys-flow-num">06 · Governance</div><div class="sys-flow-name">Feedback &amp; Drift</div>'
        '<div class="sys-flow-desc">Feed human review &amp; split-audit outcomes back into synonym tables and training sets; track split/merge rates &amp; p95 latency SLAs.</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sec-title">Proposed Engineering Targets (Unbenchmarked)</div>', unsafe_allow_html=True)
    sla_df = pd.DataFrame(
        [
            {"Component / Metric": "Daily Ingestion Volume", "Proposed Target": "100,000 listings/day (~1.2/sec avg, 10–25/sec peak burst)", "Status": "Target (unbenchmarked)"},
            {"Component / Metric": "Median Match Latency", "Proposed Target": "< 100–300 ms per incoming listing", "Status": "Target (unbenchmarked)"},
            {"Component / Metric": "Stage 1 Deterministic Resolution", "Proposed Target": "~85–90% obvious matches & hard conflicts", "Status": "Target (unbenchmarked)"},
            {"Component / Metric": "Stage 2 ML Classifier Escalation", "Proposed Target": "~10–15% borderline candidates (LightGBM/XGBoost)", "Status": "Target (unbenchmarked)"},
            {"Component / Metric": "Human-in-the-Loop Review", "Proposed Target": "< 1–2% lowest-score / shade-alias / wide-spread groups", "Status": "Target (unbenchmarked)"},
        ]
    )
    st.dataframe(sla_df, width="stretch", hide_index=True)
