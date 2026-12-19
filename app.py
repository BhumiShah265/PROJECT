"""Duplicate Listing Finder — Executive Streamlit Dashboard."""

from __future__ import annotations

import html
import io
import re
from collections import Counter
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.pipeline import REQUIRED_COLUMNS, PipelineResult, run_pipeline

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
    counts: Counter[str] = Counter()
    for text in pair_df.loc[pair_df["is_conflict"], "conflicts"].dropna().astype(str):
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


@st.cache_data(show_spinner="Running hybrid entity resolution pipeline...")
def execute_pipeline_cached(
    df_json: str,
    match_threshold: float,
    review_threshold: float,
) -> PipelineResult:
    df = pd.read_json(io.StringIO(df_json), orient="records")
    return run_pipeline(
        df=df,
        match_threshold=match_threshold,
        review_threshold=review_threshold,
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
        "Merge Confidence Threshold",
        min_value=0.50,
        max_value=0.95,
        value=default_merge,
        step=0.01,
        help="Minimum complete-linkage pairwise confidence required to merge listings.",
    )
    review_threshold = st.slider(
        "Review Flag Threshold",
        min_value=0.70,
        max_value=0.98,
        value=default_review,
        step=0.01,
        help="Groups with minimum pairwise confidence below this value are flagged for review.",
    )

    # Pipeline execution happens right after reading controls
    source_name = "data/listings.csv"
    try:
        if uploaded_file is not None:
            raw_df = pd.read_csv(uploaded_file)
            source_name = uploaded_file.name
        else:
            raw_df = load_default_dataset()

        result = execute_pipeline_cached(
            df_json=raw_df.to_json(orient="records"),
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
        ("Avg Confidence", f"{summary['avg_confidence_multi_groups']:.1%}", f"All: {summary['avg_confidence_all_groups']:.1%}", "#16A34A"),
        ("Review Queue", f"{summary['review_flagged_groups']:,}", "For human audit", rev_accent),
    ]
)

# ---------------------------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------------------------
tab_explore, tab_review, tab_conflicts, tab_analytics = st.tabs(
    [
        f"Explore & Compare ({summary['distinct_product_groups']})",
        f"Review Queue ({summary['review_flagged_groups']})",
        "Conflict Audit",
        "Analytics & Diagnostics",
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
            ["Largest groups", "Widest price spread", "Lowest confidence", "Group ID"],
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
    elif sort_mode == "Lowest confidence":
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
            "confidence": st.column_config.ProgressColumn("Conf.", min_value=0.0, max_value=1.0, format="%.2f", width=110),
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
        '<strong>missing/unknown attributes</strong>, <strong>borderline confidence</strong>, '
        '<strong>wide price spreads (&gt;30%)</strong>, or <strong>near-miss singletons</strong>. '
        'Record your audit decisions below and export them as CSV.'
        '</div>',
        unsafe_allow_html=True,
    )

    if "review_decisions" not in st.session_state:
        st.session_state["review_decisions"] = {}

    rev_df = group_sum_df[group_sum_df["needs_review"]].sort_values("min_pair_confidence")
    if rev_df.empty:
        st.success("All product groups are above the confidence threshold with zero review triggers.")
    else:
        decided = sum(1 for g in rev_df["group_id"] if g in st.session_state["review_decisions"])
        r1, r2, r3 = st.columns(3)
        r1.metric("Flagged Groups", len(rev_df))
        r2.metric("Reviewed This Session", f"{decided} / {len(rev_df)}")
        r3.metric(
            "Approved / Split",
            f"{sum(1 for v in st.session_state['review_decisions'].values() if v['decision'] == 'Approved')} / "
            f"{sum(1 for v in st.session_state['review_decisions'].values() if v['decision'] == 'Split')}",
        )

        rev_table = rev_df[["group_id", "canonical_product", "listing_count", "confidence", "min_pair_confidence", "price_spread_pct", "review_reasons"]].copy()
        rev_table["status"] = rev_table["group_id"].map(
            lambda g: st.session_state["review_decisions"].get(g, {}).get("decision", "Pending")
        )
        st.dataframe(
            rev_table,
            width="stretch",
            hide_index=True,
            column_config={
                "group_id": st.column_config.TextColumn("Group", width="small"),
                "canonical_product": st.column_config.TextColumn("Product", width="medium"),
                "listing_count": st.column_config.NumberColumn("Count", width="small"),
                "confidence": st.column_config.ProgressColumn("Avg Conf", min_value=0.0, max_value=1.0, format="%.2f"),
                "min_pair_confidence": st.column_config.NumberColumn("Min Pair", format="%.2f"),
                "price_spread_pct": st.column_config.NumberColumn("Spread", format="%.1f%%"),
                "review_reasons": st.column_config.TextColumn("Trigger Reason(s)", width="large"),
                "status": st.column_config.TextColumn("Audit Status", width="small"),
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
        existing = st.session_state["review_decisions"].get(chosen_rev, {"decision": "Pending", "note": ""})
        dcol1, dcol2, dcol3 = st.columns([1.8, 2.0, 0.85], gap="small")
        with dcol1:
            dec_choice = st.radio(
                "Audit decision",
                options=["Pending", "Approved", "Split"],
                index=["Pending", "Approved", "Split"].index(existing["decision"]),
                horizontal=True,
                key=f"dec_{chosen_rev}",
            )
        with dcol2:
            dec_note = st.text_input(
                "Reviewer note",
                value=existing["note"],
                placeholder="Optional note (e.g., Confirmed same SKU shade)",
                key=f"note_{chosen_rev}",
            )
        with dcol3:
            st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
            if st.button("Save", key=f"save_{chosen_rev}", type="primary", width="stretch"):
                if dec_choice == "Pending" and not dec_note.strip():
                    st.session_state["review_decisions"].pop(chosen_rev, None)
                else:
                    st.session_state["review_decisions"][chosen_rev] = {
                        "decision": dec_choice,
                        "note": dec_note.strip(),
                    }
                st.toast(f"Saved '{dec_choice}' for {chosen_rev}")
                st.rerun()

        if st.session_state["review_decisions"]:
            dec_export = pd.DataFrame(
                [
                    {"group_id": gid, "decision": val["decision"], "note": val["note"]}
                    for gid, val in st.session_state["review_decisions"].items()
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
        top_n = st.slider("Inspect top N highest-similarity blocked pairs", 10, 120, 25, 5)
        title_map = match_df.set_index("id")["title"].to_dict()
        price_map = match_df.set_index("id")["price"].to_dict()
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


# ---- TAB 4: Analytics & Diagnostics ----
with tab_analytics:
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
                    x=alt.X("confidence:Q", bin=alt.Bin(maxbins=10), title="Multi-Listing Group Confidence"),
                    y=alt.Y("count()", title="Groups"),
                    tooltip=[alt.Tooltip("count()", title="Groups")],
                )
                .properties(height=282)
            )
            st.altair_chart(c_hist, width="stretch")
