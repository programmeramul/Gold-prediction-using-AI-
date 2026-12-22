"""Shared UI/UX styling helpers for the Gold AI Market Intelligence platform.

Pure presentation utilities — contains zero data, ML, forecasting, or DB logic.
"""

from __future__ import annotations

import streamlit as st

PLATFORM_CSS = """
<style>
/* Consistent refined sidebar rail (~268px) on desktop */
@media (min-width: 900px) {
  section[data-testid="stSidebar"] {
    min-width: 264px !important;
    max-width: 276px !important;
  }
}

/* Subtle institutional typography & compact header spacing */
.gold-masthead {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  justify-content: space-between;
  gap: 0.75rem 1.5rem;
  padding-bottom: 0.85rem;
  margin-bottom: 1.1rem;
  border-bottom: 1px solid #243044;
}
.gold-masthead-kicker {
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #D4AF37;
  margin-bottom: 0.25rem;
}
.gold-masthead-title {
  font-size: 1.75rem;
  font-weight: 700;
  line-height: 1.2;
  color: #F8FAFC;
  margin: 0;
  letter-spacing: -0.015em;
}
.gold-masthead-sub {
  font-size: 0.88rem;
  color: #94A3B8;
  margin: 0.25rem 0 0 0;
}
.gold-masthead-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  align-items: center;
}
.gold-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  font-size: 0.75rem;
  font-weight: 500;
  padding: 0.22rem 0.55rem;
  border: 1px solid #243044;
  border-radius: 3px;
  background-color: #111827;
  color: #CBD5E1;
  font-family: 'JetBrains Mono', monospace;
}
.gold-pill-accent {
  border-color: rgba(212, 175, 55, 0.45);
  color: #E2C562;
  background-color: rgba(212, 175, 55, 0.08);
}
.gold-pill-live {
  border-color: rgba(16, 185, 129, 0.4);
  color: #6EE7B7;
  background-color: rgba(16, 185, 129, 0.08);
}
.gold-pill-warn {
  border-color: rgba(217, 119, 6, 0.45);
  color: #FCD34D;
  background-color: rgba(217, 119, 6, 0.09);
}

/* Compact inline data-quality notice (noticeable without dominating the screen) */
.gold-notice-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem 1rem;
  padding: 0.45rem 0.75rem;
  margin: 0.4rem 0 0.9rem 0;
  border-left: 3px solid #D97706;
  background-color: #111827;
  border-top: 1px solid #243044;
  border-right: 1px solid #243044;
  border-bottom: 1px solid #243044;
  border-radius: 3px;
  font-size: 0.8rem;
  color: #CBD5E1;
}
.gold-notice-bar strong {
  color: #F5C542;
}

/* Sidebar brand block */
.gold-brand {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  padding: 0.15rem 0 0.85rem 0;
  margin-bottom: 0.4rem;
  border-bottom: 1px solid #1E293B;
}
.gold-brand-name {
  font-size: 1.02rem;
  font-weight: 700;
  color: #F8FAFC;
  line-height: 1.15;
  letter-spacing: -0.01em;
}
.gold-brand-tag {
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: #D4AF37;
  margin-top: 0.12rem;
}
.gold-sidebar-label {
  font-size: 0.68rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: #64748B;
  margin: 1.05rem 0 0.45rem 0;
}
.gold-sidebar-meta {
  margin-top: 0.9rem;
  padding: 0.65rem 0.7rem;
  border: 1px solid #1E293B;
  border-radius: 4px;
  background-color: #0D1424;
  font-size: 0.76rem;
  line-height: 1.55;
  color: #94A3B8;
}
.gold-sidebar-meta strong {
  color: #E2E8F0;
  font-weight: 600;
}

/* Refined institutional metric cards with subtle gold top accent */
div[data-testid="stMetric"] {
  border-top: 2px solid #D4AF37 !important;
  background-color: #111827 !important;
}
div[data-testid="stMetricLabel"] p {
  font-size: 0.76rem !important;
  text-transform: uppercase;
  letter-spacing: 0.055em;
  color: #94A3B8 !important;
  font-weight: 600 !important;
}
div[data-testid="stMetricValue"] {
  font-variant-numeric: tabular-nums;
}

/* Forecast identity banner inside Market Overview / Price Prediction */
.gold-forecast-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 0.75rem;
  padding: 0.75rem 0.85rem;
  margin-bottom: 0.75rem;
  background-color: #0D1424;
  border: 1px solid #243044;
  border-left: 3px solid #D4AF37;
  border-radius: 3px;
}
.gold-fs-label {
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #64748B;
  font-weight: 600;
}
.gold-fs-value {
  font-size: 0.96rem;
  font-weight: 600;
  color: #F1F5F9;
  margin-top: 0.15rem;
  font-variant-numeric: tabular-nums;
}
.gold-fs-gold {
  color: #E2C562;
}
</style>
"""

GOLD_ICON_SVG = (
    '<svg width="28" height="28" viewBox="0 0 28 28" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="28" height="28" rx="4" fill="#1A1508" stroke="#D4AF37" stroke-width="1.2"/>'
    '<path d="M7.5 19.5L10.2 12.5H17.8L20.5 19.5H7.5Z" fill="#D4AF37"/>'
    '<path d="M10.2 12.5L12.1 8.5H15.9L17.8 12.5H10.2Z" fill="#F0DC96"/>'
    '</svg>'
)


def apply_platform_css() -> None:
    """Inject the minimal institutional Gold AI stylesheet once per run."""
    st.html(PLATFORM_CSS)


def render_sidebar_brand() -> None:
    """Render compact Gold AI logo and subtitle at the top of the sidebar."""
    st.html(
        f"""
        <div class="gold-brand">
          {GOLD_ICON_SVG}
          <div>
            <div class="gold-brand-name">Gold AI</div>
            <div class="gold-brand-tag">Market Intelligence</div>
          </div>
        </div>
        """
    )


def render_sidebar_section_label(text: str) -> None:
    """Render a subtle uppercase sidebar section label without heavy divider lines."""
    st.html(f'<div class="gold-sidebar-label">{text}</div>')


def render_page_header(
    title: str,
    subtitle: str,
    kicker: str = "Gold AI Platform",
    badges: list[tuple[str, str]] | None = None,
) -> None:
    """Render a crisp financial masthead at the top of each page.

    `badges` is an optional list of (text, style_key) where style_key is
    one of 'default', 'accent', 'live', or 'warn'.
    """
    badge_html = ""
    if badges:
        items = []
        for label, style_key in badges:
            cls = {
                "accent": "gold-pill gold-pill-accent",
                "live": "gold-pill gold-pill-live",
                "warn": "gold-pill gold-pill-warn",
            }.get(style_key, "gold-pill")
            items.append(f'<span class="{cls}">{label}</span>')
        badge_html = f'<div class="gold-masthead-meta">{"".join(items)}</div>'

    st.html(
        f"""
        <div class="gold-masthead">
          <div>
            <div class="gold-masthead-kicker">{kicker}</div>
            <h1 class="gold-masthead-title">{title}</h1>
            <p class="gold-masthead-sub">{subtitle}</p>
          </div>
          {badge_html}
        </div>
        """
    )


def render_compact_notice(label: str, message: str) -> None:
    """Render a slim, noticeable data-quality/missing-date bar without dominating the layout."""
    st.html(
        f'<div class="gold-notice-bar"><span><strong>{label}:</strong> {message}</span></div>'
    )
