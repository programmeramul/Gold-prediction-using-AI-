"""Page 3: Exploratory data analysis — reuses all 5 Phase 2 Plotly visualizations."""

import streamlit as st

from utils.eda import (
    analyze_purity_relationships,
    build_monthly_comparison_plotly_figure,
    build_price_ma_plotly_figure,
    build_purity_comparison_plotly_figure,
    build_return_distribution_plotly_figure,
    build_volatility_plotly_figure,
    compare_basis_regimes,
    compute_descriptive_stats,
    compute_monthly_summary,
    compute_yearly_summary,
    detect_outliers,
)
from utils.state import format_inr, get_cached_processed_purities
from utils.theme import render_compact_notice, render_page_header

purities = get_cached_processed_purities()
render_page_header(
    title="Exploratory Analysis",
    subtitle="Trend structure, moving averages, return distribution, rolling volatility, and provenance diagnostics across the 423-row Bhavflow series.",
    kicker="GOLD AI TERMINAL · STATISTICAL DIAGNOSTICS",
    badges=[
        ("2025-10-25 → 2026-12-22", "default"),
        ("423 DAILY ROWS", "accent"),
    ],
)

with st.container(border=True):
    p_left, p_right = st.columns([1.4, 2.6], vertical_alignment="center")
    purity = p_left.segmented_control(
        "Select purity to analyze",
        ["24K", "22K", "18K"],
        default="24K",
        required=True,
        key="eda_purity_select",
    )
    p_right.caption(
        "All charts execute real Phase 2 calculations on standardized Phase 1 INR/10g datasets "
        "(missing upstream date `2025-12-09` preserved absent)."
    )

eda_df = purities[purity]
stats = compute_descriptive_stats(eda_df)
monthly_df = compute_monthly_summary(eda_df)
yearly_df = compute_yearly_summary(eda_df)
outliers_df = detect_outliers(eda_df)
basis_df = compare_basis_regimes(eda_df)
rel = analyze_purity_relationships(purities)

if purity != "24K":
    render_compact_notice(
        f"{purity} Scaled View",
        f"Derived from 24K ({purity}/24 rounded to whole INR). Relative returns, volatility, and drawdowns match 24K up to rounding.",
    )

with st.container(horizontal=True):
    st.metric("Mean price", format_inr(stats["price_mean"], decimals=0), border=True)
    st.metric("Median price", format_inr(stats["price_median"], decimals=0), border=True)
    st.metric("Annualized volatility", f"{stats['annualized_vol_pct']:.2f}%", border=True)
    st.metric("Max drawdown", f"{stats['max_drawdown_pct']:.2f}%", border=True)
    st.metric("Flagged return outliers", f"{len(outliers_df)}", border=True)

with st.card(
    f"Price & 7 / 20 / 50 / 200-day SMAs ({purity})",
    icon=":material/show_chart:",
    caption=(
        f"Valid SMA rows — 7d: {stats['ma_coverage']['ma_7']}, "
        f"20d: {stats['ma_coverage']['ma_20']}, "
        f"50d: {stats['ma_coverage']['ma_50']}, "
        f"200d: {stats['ma_coverage']['ma_200']}"
    ),
):
    fig_ma = build_price_ma_plotly_figure(eda_df, purity_label=purity, currency_symbol="₹")
    fig_ma.update_layout(height=360)
    st.plotly_chart(
        fig_ma,
        alt=f"Gold {purity} price with 7, 20, 50, and 200-day moving averages",
    )

col_l, col_r = st.columns(2, gap="small")
with col_l.card(
    "Monthly average comparison",
    icon=":material/bar_chart:",
    caption="Muted bars with * denote partial months (2025-10, 2025-12, 2026-12)",
):
    fig_mo = build_monthly_comparison_plotly_figure(monthly_df, purity_label=purity, currency_symbol="₹")
    fig_mo.update_layout(height=290)
    st.plotly_chart(
        fig_mo,
        alt=f"Monthly average gold {purity} price in INR per 10g highlighting partial months",
    )

with col_r.card(
    "Daily percentage return distribution",
    icon=":material/stacked_bar_chart:",
    caption=f"Daily mean {stats['return_mean_pct']:+.4f}%, std {stats['return_std_pct']:.3f}%, range {stats['return_min_pct']:+.2f}% to {stats['return_max_pct']:+.2f}%",
):
    fig_ret = build_return_distribution_plotly_figure(eda_df, outliers_df, purity_label=purity)
    fig_ret.update_layout(height=290)
    st.plotly_chart(
        fig_ret,
        alt=f"Histogram of daily percentage returns for {purity} gold with flagged outliers",
    )

col_v, col_p = st.columns(2, gap="small")
with col_v.card(
    "Rolling volatility (14d & 30d)",
    icon=":material/waves:",
    caption=f"Annualized with √{stats['annualization_days']} (dataset includes weekends)",
):
    fig_vol = build_volatility_plotly_figure(eda_df, purity_label=purity)
    fig_vol.update_layout(height=290)
    st.plotly_chart(
        fig_vol,
        alt=f"Rolling 14-day and 30-day annualized volatility for {purity} gold",
    )

with col_p.card(
    "Purity relationship overlay",
    icon=":material/compare:",
    caption=(
        f"Median ratios — 22K/24K: {rel['ratios']['22K/24K']['median']:.6f}, "
        f"18K/24K: {rel['ratios']['18K/24K']['median']:.6f} (correlation 1.000)"
    ),
):
    fig_pur = build_purity_comparison_plotly_figure(purities, currency_symbol="₹")
    fig_pur.update_layout(height=290)
    st.plotly_chart(
        fig_pur,
        alt="Overlay comparing 24K, 22K, and 18K Indian gold prices in INR per 10g",
    )

with st.card(
    "Yearly coverage summary (partial years)",
    icon=":material/calendar_today:",
    caption="2025 covers only 18.4% of the calendar year — do not treat as equal full-year cycles",
):
    st.dataframe(
        yearly_df,
        hide_index=True,
        column_config={
            "avg_close": st.column_config.NumberColumn("Avg close", format="₹%.0f"),
            "min_close": st.column_config.NumberColumn("Min close", format="₹%.0f"),
            "max_close": st.column_config.NumberColumn("Max close", format="₹%.0f"),
            "coverage_pct": st.column_config.NumberColumn("Coverage %", format="%.1f%%"),
            "period_return_pct": st.column_config.NumberColumn("Period return", format="%+.2f%%"),
            "annualized_vol_pct": st.column_config.NumberColumn("Ann. vol", format="%.2f%%"),
        },
        alt="Yearly gold price summary showing partial-year coverage percentages",
    )

with st.card(
    "Backfilled vs. recorded (descriptive only)",
    icon=":material/fact_check:",
    caption="No statistical significance claim is made — subsets cover different calendar windows and recorded n=53",
):
    st.dataframe(
        basis_df,
        hide_index=True,
        column_config={
            "share_pct": st.column_config.NumberColumn("Share", format="%.1f%%"),
            "avg_close": st.column_config.NumberColumn("Avg close", format="₹%.0f"),
            "median_close": st.column_config.NumberColumn("Median", format="₹%.0f"),
            "min_close": st.column_config.NumberColumn("Min", format="₹%.0f"),
            "max_close": st.column_config.NumberColumn("Max", format="₹%.0f"),
            "return_mean_pct": st.column_config.NumberColumn("Mean daily ret", format="%+.4f%%"),
            "return_std_pct": st.column_config.NumberColumn("Std daily ret", format="%.3f%%"),
            "annualized_vol_pct": st.column_config.NumberColumn("Ann. vol", format="%.2f%%"),
        },
        alt="Descriptive comparison between backfilled and recorded gold price observations",
    )

with st.expander(f"Inspect all {len(outliers_df)} flagged return outliers (preserved — not deleted)", icon=":material/warning:"):
    st.dataframe(
        outliers_df,
        hide_index=True,
        height=280,
        column_config={
            "close": st.column_config.NumberColumn("Close (₹/10g)", format="₹%.0f"),
            "daily_pct_change": st.column_config.NumberColumn("Daily change", format="%+.2f%%"),
            "return_z_score": st.column_config.NumberColumn("Z-score", format="%+.2f"),
        },
        alt="Flagged return outliers retained in the dataset without deletion",
    )
