"""Shared presentation helpers for the GOLD AI Bloomberg-inspired commodity terminal.

Pure UI/CSS/HTML helpers — zero data, ML, forecasting, or SQLite mutation logic.
"""

from __future__ import annotations

import html
import streamlit as st

TERMINAL_CSS = """
<style>
/* ===== Compact workstation container & rail ===== */
@media (min-width: 900px) {
  section[data-testid="stSidebar"] {
    min-width: 236px !important;
    max-width: 248px !important;
  }
}

div[data-testid="stMainBlockContainer"] {
  padding-top: 0.65rem !important;
  padding-bottom: 1.0rem !important;
  padding-left: 1.0rem !important;
  padding-right: 1.0rem !important;
  max-width: 100% !important;
}

div[data-testid="stVerticalBlock"] {
  gap: 0.45rem !important;
}

/* Compact sidebar navigation items */
section[data-testid="stSidebar"] div[data-testid="stSidebarNav"] {
  padding-top: 0.1rem !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {
  padding-top: 0.24rem !important;
  padding-bottom: 0.24rem !important;
  padding-left: 0.45rem !important;
  padding-right: 0.45rem !important;
  border-radius: 2px !important;
  font-size: 0.80rem !important;
  min-height: 1.75rem !important;
  border-left: 2px solid transparent;
}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {
  background-color: #161F2A !important;
  border-left: 2px solid #FF9F00 !important;
  color: #FFD43B !important;
  font-weight: 600 !important;
}
section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {
  font-size: 0.64rem !important;
  letter-spacing: 0.11em !important;
  text-transform: uppercase !important;
  color: #FF9F00 !important;
  padding-top: 0.45rem !important;
  padding-bottom: 0.15rem !important;
  margin-bottom: 0 !important;
}
section[data-testid="stSidebar"] hr {
  margin: 0.35rem 0 !important;
  border-color: #1F2933 !important;
}

/* Compact top chrome suppression while preserving sidebar expand button */
header[data-testid="stHeader"] {
  background-color: #080B0F !important;
  height: 2.1rem !important;
}

/* ===== Terminal Brand Block ===== */
.term-brand {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.1rem 0 0.5rem 0;
  border-bottom: 1px solid #FF9F00;
  margin-bottom: 0.3rem;
}
.term-brand-title {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.92rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #FF9F00;
  line-height: 1.1;
}
.term-brand-sub {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.60rem;
  letter-spacing: 0.12em;
  color: #8B98A5;
  text-transform: uppercase;
  margin-top: 0.1rem;
}

.term-rail-label {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.62rem;
  font-weight: 700;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: #FF9F00;
  margin: 0.55rem 0 0.2rem 0;
  padding-bottom: 0.15rem;
  border-bottom: 1px solid #1F2933;
}

.term-rail-meta {
  margin-top: 0.5rem;
  padding: 0.45rem 0.55rem;
  background-color: #111820;
  border: 1px solid #1F2933;
  border-left: 2px solid #FF9F00;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.67rem;
  line-height: 1.5;
  color: #8B98A5;
}
.term-rail-meta strong {
  color: #F1F5F9;
  font-weight: 600;
}

/* ===== Terminal Top Status Strip ===== */
.term-topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.4rem 0.9rem;
  padding: 0.34rem 0.65rem;
  background-color: #111820;
  border: 1px solid #1F2933;
  border-top: 2px solid #FF9F00;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  color: #CBD5E1;
}
.term-topbar-left {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem 0.8rem;
}
.term-logo-pill {
  font-weight: 700;
  color: #080B0F;
  background-color: #FF9F00;
  padding: 0.08rem 0.42rem;
  font-size: 0.70rem;
  letter-spacing: 0.08em;
}
.term-status-dot {
  display: inline-block;
  width: 6px;
  height: 6px;
  background-color: #FFD43B;
  margin-right: 0.28rem;
  vertical-align: middle;
}
.term-kv-k {
  color: #8B98A5;
  font-size: 0.64rem;
  text-transform: uppercase;
  margin-right: 0.2rem;
}
.term-kv-v {
  color: #F1F5F9;
  font-weight: 600;
}
.term-kv-ylw {
  color: #FFD43B;
  font-weight: 600;
}
.term-sep {
  color: #2D3A48;
}

/* ===== Terminal Ticker Tape ===== */
.term-ticker {
  display: flex;
  flex-wrap: wrap;
  align-items: stretch;
  gap: 0;
  background-color: #0C1117;
  border: 1px solid #1F2933;
  border-top: none;
  font-family: 'JetBrains Mono', monospace;
  margin-bottom: 0.25rem;
}
.term-tick-item {
  display: flex;
  align-items: baseline;
  gap: 0.48rem;
  padding: 0.28rem 0.72rem;
  border-right: 1px solid #1F2933;
  flex: 1 1 180px;
  min-width: 0;
}
.term-tick-item:last-child {
  border-right: none;
}
.term-tick-sym {
  font-size: 0.68rem;
  font-weight: 700;
  color: #FF9F00;
  letter-spacing: 0.04em;
  white-space: nowrap;
}
.term-tick-px {
  font-size: 0.80rem;
  font-weight: 700;
  color: #F1F5F9;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.term-tick-chg {
  font-size: 0.67rem;
  font-weight: 600;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.term-pos { color: #00C176 !important; }
.term-neg { color: #FF4D5A !important; }
.term-flat { color: #8B98A5 !important; }
.term-ylw { color: #FFD43B !important; }
.term-org { color: #FF9F00 !important; }

/* ===== Dense Panel Headers (Orange Terminal Style) ===== */
.term-panel-hdr {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.3rem 0.75rem;
  padding: 0.24rem 0.5rem;
  background-color: #161F2A;
  border: 1px solid #1F2933;
  border-left: 3px solid #FF9F00;
  font-family: 'JetBrains Mono', monospace;
  margin-bottom: 0.15rem;
}
.term-panel-title {
  font-size: 0.71rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #FF9F00;
}
.term-panel-sub {
  font-size: 0.63rem;
  color: #8B98A5;
}

/* ===== Subpage Compact Header Strip ===== */
.term-page-hdr {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.4rem 1rem;
  padding: 0.38rem 0.65rem;
  margin-bottom: 0.4rem;
  background-color: #111820;
  border: 1px solid #1F2933;
  border-left: 3px solid #FF9F00;
}
.term-page-kicker {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.60rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.11em;
  color: #FF9F00;
  margin-bottom: 0.1rem;
}
.term-page-title {
  font-size: 1.08rem;
  font-weight: 700;
  color: #F1F5F9;
  margin: 0;
  line-height: 1.2;
}
.term-page-sub {
  font-size: 0.76rem;
  color: #8B98A5;
  margin: 0.1rem 0 0 0;
}
.term-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 0.3rem;
  align-items: center;
}
.term-badge {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.64rem;
  font-weight: 600;
  padding: 0.14rem 0.42rem;
  background-color: #0C1117;
  border: 1px solid #2D3A48;
  color: #CBD5E1;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.term-badge-accent { border-color: #FF9F00; color: #FFD43B; }
.term-badge-live   { border-color: #00C176; color: #00C176; }
.term-badge-warn   { border-color: #FF4D5A; color: #FF8A93; }

/* ===== Notice / Data Quality Bar ===== */
.term-notice {
  padding: 0.25rem 0.55rem;
  margin: 0.15rem 0 0.3rem 0;
  background-color: #14191F;
  border: 1px solid #2D3A48;
  border-left: 3px solid #FFD43B;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  color: #CBD5E1;
}
.term-notice strong {
  color: #FFD43B;
}

/* ===== Terminal HTML Data Tables (dense aligned monitors) ===== */
.term-table-wrap {
  width: 100%;
  overflow-x: auto;
  border: 1px solid #1F2933;
  background-color: #0C1117;
}
.term-table {
  width: 100%;
  border-collapse: collapse;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.70rem;
  font-variant-numeric: tabular-nums;
}
.term-table th {
  text-align: right;
  padding: 0.28rem 0.42rem;
  background-color: #161F2A;
  color: #FF9F00;
  font-weight: 700;
  font-size: 0.62rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  border-bottom: 1px solid #2D3A48;
  white-space: nowrap;
}
.term-table th.left, .term-table td.left {
  text-align: left;
}
.term-table td {
  text-align: right;
  padding: 0.28rem 0.42rem;
  color: #E2E8F0;
  border-bottom: 1px solid #182029;
  white-space: nowrap;
}
.term-table tr:last-child td {
  border-bottom: none;
}
.term-table tr:hover td {
  background-color: #141D28;
}
.term-table tr.row-highlight td {
  background-color: rgba(255, 159, 0, 0.07);
}
.term-table tr.row-baseline td {
  background-color: rgba(0, 193, 118, 0.06);
}

/* ===== Key-Value Compact Terminal Block ===== */
.term-kv-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 1px;
  background-color: #1F2933;
  border: 1px solid #1F2933;
  font-family: 'JetBrains Mono', monospace;
}
.term-kv-cell {
  background-color: #0C1117;
  padding: 0.30rem 0.48rem;
}
.term-kv-lbl {
  font-size: 0.59rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #8B98A5;
}
.term-kv-val {
  font-size: 0.80rem;
  font-weight: 700;
  color: #F1F5F9;
  margin-top: 0.08rem;
  font-variant-numeric: tabular-nums;
}

/* ===== Split Provenance Bar ===== */
.term-bar-track {
  display: flex;
  width: 100%;
  height: 8px;
  background-color: #1F2933;
  margin: 0.25rem 0;
  overflow: hidden;
}
.term-bar-bf {
  background-color: #FF9F00;
  height: 100%;
}
.term-bar-rec {
  background-color: #00C176;
  height: 100%;
}

/* ===== Compact Streamlit Metric Cards ===== */
div[data-testid="stMetric"] {
  background-color: #111820 !important;
  border: 1px solid #1F2933 !important;
  border-top: 2px solid #FF9F00 !important;
  border-radius: 2px !important;
  padding: 0.45rem 0.65rem !important;
}
div[data-testid="stMetricLabel"] p {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.64rem !important;
  text-transform: uppercase !important;
  letter-spacing: 0.06em !important;
  color: #FF9F00 !important;
  font-weight: 700 !important;
}
div[data-testid="stMetricValue"] {
  font-family: 'JetBrains Mono', monospace !important;
  font-variant-numeric: tabular-nums !important;
  color: #F1F5F9 !important;
}
div[data-testid="stMetricDelta"] {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.70rem !important;
}

/* Compact bordered containers (panels) */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background-color: #111820 !important;
  border-color: #1F2933 !important;
  border-radius: 2px !important;
  padding: 0.45rem 0.55rem !important;
}

/* Forecast identity strip (Price Prediction page) */
.term-forecast-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 1px;
  background-color: #1F2933;
  border: 1px solid #1F2933;
  border-left: 3px solid #FF9F00;
  font-family: 'JetBrains Mono', monospace;
  margin-bottom: 0.25rem;
}
.term-fs-cell {
  background-color: #0C1117;
  padding: 0.4rem 0.58rem;
}
.term-fs-lbl {
  font-size: 0.60rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #8B98A5;
  font-weight: 600;
}
.term-fs-val {
  font-size: 0.88rem;
  font-weight: 700;
  color: #F1F5F9;
  margin-top: 0.1rem;
  font-variant-numeric: tabular-nums;
}

/* Subtle warning/disclaimer footer box inside panels */
.term-disclaimer {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.63rem;
  line-height: 1.4;
  color: #8B98A5;
  padding: 0.28rem 0.45rem;
  background-color: #0C1117;
  border: 1px solid #1F2933;
  border-left: 2px solid #FFD43B;
  margin-top: 0.2rem;
}
</style>
"""

GOLD_BAR_SVG = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="24" height="24" fill="#171207" stroke="#FF9F00" stroke-width="1.4"/>'
    '<path d="M4.5 17.5L7.3 10.5H16.7L19.5 17.5H4.5Z" fill="#FF9F00"/>'
    '<path d="M7.3 10.5L9.2 6.5H14.8L16.7 10.5H7.3Z" fill="#FFD43B"/>'
    '</svg>'
)


def apply_platform_css() -> None:
    """Inject the compact Bloomberg-inspired terminal CSS once per run."""
    st.html(TERMINAL_CSS)


def render_sidebar_brand() -> None:
    """Render compact GOLD AI terminal identity at the top of the sidebar."""
    st.html(
        f"""
        <div class="term-brand">
          {GOLD_BAR_SVG}
          <div>
            <div class="term-brand-title">GOLD AI</div>
            <div class="term-brand-sub">Commodity Terminal</div>
          </div>
        </div>
        """
    )


def render_sidebar_section_label(text: str) -> None:
    """Render an orange uppercase terminal rail header."""
    st.html(f'<div class="term-rail-label">{html.escape(text)}</div>')


def render_panel_header(title: str, subtitle: str = "") -> None:
    """Render a tight orange Bloomberg-style panel header bar."""
    sub_html = f'<span class="term-panel-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    st.html(
        f'<div class="term-panel-hdr">'
        f'<span class="term-panel-title">{html.escape(title)}</span>'
        f'{sub_html}'
        f'</div>'
    )


def render_terminal_topbar(
    dataset_label: str,
    purity_label: str,
    latest_date: str,
    refresh_label: str,
    market_status: str = "HISTORICAL DATASET",
    is_uploaded: bool = False,
) -> None:
    """Render the top terminal status strip with real verified metadata only."""
    dot_color = "#FF4D5A" if is_uploaded else "#FFD43B"
    st.html(
        f"""
        <div class="term-topbar">
          <div class="term-topbar-left">
            <span class="term-logo-pill">GOLD AI</span>
            <span><span class="term-status-dot" style="background:{dot_color};"></span><span class="term-kv-ylw">{html.escape(market_status)}</span></span>
            <span class="term-sep">|</span>
            <span><span class="term-kv-k">SRC</span><span class="term-kv-v">{html.escape(dataset_label)}</span></span>
            <span class="term-sep">|</span>
            <span><span class="term-kv-k">PUR</span><span class="term-kv-ylw">{html.escape(purity_label)}</span></span>
          </div>
          <div class="term-topbar-left">
            <span><span class="term-kv-k">DATA AS OF</span><span class="term-kv-v">{html.escape(latest_date)}</span></span>
            <span class="term-sep">|</span>
            <span><span class="term-kv-k">FILE UPDATED</span><span class="term-kv-v">{html.escape(refresh_label)}</span></span>
          </div>
        </div>
        """
    )


def render_ticker_strip(items: list[dict[str, str]]) -> None:
    """Render a compact horizontal ticker strip from verified dataset rows only.

    Each item dict has keys: symbol, price, chg_1d, chg_1d_cls, chg_30d, chg_30d_cls.
    """
    cells = []
    for it in items:
        cells.append(
            f'<div class="term-tick-item">'
            f'<span class="term-tick-sym">{html.escape(it["symbol"])}</span>'
            f'<span class="term-tick-px">{html.escape(it["price"])}</span>'
            f'<span class="term-tick-chg {it["chg_1d_cls"]}">1D {html.escape(it["chg_1d"])}</span>'
            f'<span class="term-tick-chg {it["chg_30d_cls"]}">30D {html.escape(it["chg_30d"])}</span>'
            f'</div>'
        )
    st.html(f'<div class="term-ticker">{"".join(cells)}</div>')


def render_page_header(
    title: str,
    subtitle: str,
    kicker: str = "GOLD AI TERMINAL",
    badges: list[tuple[str, str]] | None = None,
) -> None:
    """Render a compact terminal header bar for secondary pages."""
    badge_html = ""
    if badges:
        items = []
        for label, style_key in badges:
            cls = {
                "accent": "term-badge term-badge-accent",
                "live": "term-badge term-badge-live",
                "warn": "term-badge term-badge-warn",
            }.get(style_key, "term-badge")
            items.append(f'<span class="{cls}">{html.escape(label)}</span>')
        badge_html = f'<div class="term-badges">{"".join(items)}</div>'

    st.html(
        f"""
        <div class="term-page-hdr">
          <div>
            <div class="term-page-kicker">{html.escape(kicker)}</div>
            <h1 class="term-page-title">{html.escape(title)}</h1>
            <p class="term-page-sub">{html.escape(subtitle)}</p>
          </div>
          {badge_html}
        </div>
        """
    )


def render_compact_notice(label: str, message: str) -> None:
    """Render a thin terminal data-quality/warning bar."""
    st.html(
        f'<div class="term-notice"><strong>{html.escape(label)}:</strong> {html.escape(message)}</div>'
    )


def pct_css_class(val: float) -> str:
    """Return green/red/flat terminal CSS class for a signed percentage value."""
    if val > 1e-9:
        return "term-pos"
    if val < -1e-9:
        return "term-neg"
    return "term-flat"
