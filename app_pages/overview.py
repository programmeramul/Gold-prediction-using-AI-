"""Page 1: Market Overview — Gold Market Intelligence command center."""

import plotly.graph_objects as go
import streamlit as st

from utils.data import get_data_summary
from utils.eda import (
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_RED,
    PLOTLY_BG,
    PLOTLY_GRID,
    PLOTLY_PANEL,
    PLOTLY_TEXT,
    build_price_ma_plotly_figure,
    prepare_eda_frame,
)
from utils.predictor import predict_next_day
from utils.state import (
    format_inr,
    format_price,
    get_active_dataset,
    get_cached_predictor,
    get_cached_processed_purities,
)
from utils.theme import render_compact_notice, render_page_header

df, source_label, warnings, meta = get_active_dataset()
summary = get_data_summary(df)
eda_frame = prepare_eda_frame(df)

badges: list[tuple[str, str]] = [
    (f"{meta.purity_label} · {meta.currency_code} {meta.unit_label}", "accent"),
]
if meta.basis_counts:
    badges.append(
        (
            f"{meta.basis_counts.get('recorded', 0)} Recorded · {meta.basis_counts.get('backfilled', 0)} Backfilled",
            "live",
        )
    )
badges.append((f"As of {summary['latest_date'].strftime('%Y-%m-%d')}", "default"))

render_page_header(
    title="Gold Market Intelligence",
    subtitle="Historical Analysis • Machine Learning • Price Forecasting",
    kicker=f"Indian Benchmark Analytics  ·  {source_label}",
    badges=badges,
)

# Subtle compact notice for missing dates instead of a tall alert box
if meta.missing_dates:
    render_compact_notice(
        "Data quality notice",
        f"Missing calendar date ({', '.join(meta.missing_dates)}) preserved unpopulated — zero fabricated records.",
    )
else:
    for msg in warnings:
        render_compact_notice("Data notice", msg)

# Four balanced institutional KPI cards
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric(
        "Latest gold price",
        format_price(summary["latest_close"], meta),
        f"{summary['day_pct'] * 100:+.2f}%",
        delta_description="daily move",
        border=True,
        chart_data=summary["sparkline_30d"],
        chart_type="area",
    )
with k2:
    st.metric(
        "30-day price change",
        f"{summary['pct_30d'] * 100:+.2f}%",
        format_price(
            summary["latest_close"] - float(df["close"].iloc[max(0, len(df) - 22)]),
            meta,
            signed=True,
        ),
        delta_description="vs. ~30 days ago",
        border=True,
        chart_data=summary["sparkline_30d"],
        chart_type="line",
    )
with k3:
    st.metric(
        "12-month high / low",
        format_price(summary["high_52w"], meta),
        f"Low {format_price(summary['low_52w'], meta)}",
        delta_description="trailing 12m range",
        delta_color="off",
        border=True,
        chart_data=summary["sparkline_90d"],
        chart_type="line",
    )
with k4:
    st.metric(
        "30-day volatility",
        f"{summary['vol_30d'] * 100:.1f}%",
        f"{summary['current_drawdown'] * 100:.1f}%",
        delta_description="drawdown from peak",
        delta_color="off",
        border=True,
        chart_data=summary["sparkline_vol"],
        chart_type="bar",
    )

# Centerpiece wide historical chart + volatility rail
st.markdown("")
main_col, side_col = st.columns([2.4, 1], gap="medium")

with main_col.card(
    f"Historical price & moving averages ({meta.purity_label})",
    icon=":material/candlestick_chart:",
    caption=f"{meta.currency_code} {meta.unit_label} · Green shaded window highlights live-recorded dates",
) as chart_card:
    horizon = chart_card.header_extras.segmented_control(
        "Window",
        ["3M", "6M", "1Y", "All"],
        default="All",
        required=True,
        key="overview_window",
        label_visibility="collapsed",
    )
    window_rows = {"3M": 90, "6M": 180, "1Y": 365, "All": len(eda_frame)}
    chart_slice = eda_frame.tail(window_rows[horizon])
    fig = build_price_ma_plotly_figure(
        chart_slice,
        purity_label=meta.purity_label,
        currency_symbol=meta.currency_symbol,
    )
    fig.update_layout(height=460, title=None, margin=dict(l=64, r=18, t=32, b=38))
    st.plotly_chart(
        fig,
        alt=(
            f"Gold {meta.purity_label} price over {horizon}, latest close "
            f"{format_price(summary['latest_close'], meta)}"
        ),
    )

with side_col:
    # Compact AI forecasting identity card
    with st.card(
        "AI forecast snapshot",
        icon=":material/psychology:",
        caption="Experimental next-day projection · is_actual = 0",
    ):
        try:
            artifact = get_cached_predictor()
            df24 = get_cached_processed_purities()["24K"]
            pred = predict_next_day(df24, artifact=artifact, purity="24K")
            move_color = ACCENT_GREEN if pred.ml_predicted_pct_change >= 0 else ACCENT_RED
            st.html(
                f"""
                <div class="gold-forecast-strip">
                  <div>
                    <div class="gold-fs-label">Model</div>
                    <div class="gold-fs-value">{pred.model_name}</div>
                  </div>
                  <div>
                    <div class="gold-fs-label">Horizon</div>
                    <div class="gold-fs-value">1 day ({pred.target_date})</div>
                  </div>
                  <div>
                    <div class="gold-fs-label">Predicted (24K)</div>
                    <div class="gold-fs-value gold-fs-gold">{format_inr(pred.ml_predicted_inr_per_10g)}</div>
                  </div>
                  <div>
                    <div class="gold-fs-label">Move vs. close</div>
                    <div class="gold-fs-value" style="color: {move_color};">{pred.ml_predicted_pct_change:+.2f}%</div>
                  </div>
                  <div>
                    <div class="gold-fs-label">Naive baseline</div>
                    <div class="gold-fs-value">{format_inr(pred.naive_baseline_inr_per_10g)}</div>
                  </div>
                  <div>
                    <div class="gold-fs-label">Approx. 80% band*</div>
                    <div class="gold-fs-value">{format_inr(pred.band_80_low_inr_per_10g, decimals=0)}–{format_inr(pred.band_80_high_inr_per_10g, decimals=0)}</div>
                  </div>
                </div>
                """
            )
            st.caption(
                "*Gaussian-approximated residual band (not a guaranteed CI). "
                "Ridge is the best ML candidate by CV RMSE but does **not** beat the naive baseline."
            )
        except Exception as exc:
            st.error(str(exc), icon=":material/error:", title="Saved predictor unavailable")

    # Clean rolling 30-day volatility panel (meaningful risk context)
    vol_slice = eda_frame.tail(window_rows[horizon]).dropna(subset=["rolling_vol_30d"])
    with st.card(
        "Rolling 30-day volatility",
        icon=":material/waves:",
        caption="Annualized return dispersion",
    ):
        if not vol_slice.empty:
            fig_v = go.Figure(
                go.Scatter(
                    x=vol_slice["date"],
                    y=vol_slice["rolling_vol_30d"] * 100.0,
                    mode="lines",
                    line=dict(color=ACCENT_BLUE, width=1.8),
                    fill="tozeroy",
                    fillcolor="rgba(96, 165, 250, 0.12)",
                    name="30d volatility",
                    hovertemplate="%{x|%Y-%m-%d}<br>Vol: %{y:.2f}%<extra></extra>",
                )
            )
            fig_v.update_layout(
                paper_bgcolor=PLOTLY_BG,
                plot_bgcolor=PLOTLY_PANEL,
                font=dict(color=PLOTLY_TEXT, size=11, family="Inter, sans-serif"),
                margin=dict(l=46, r=12, t=12, b=28),
                height=180,
                showlegend=False,
                xaxis=dict(gridcolor=PLOTLY_GRID, linecolor="#243044"),
                yaxis=dict(gridcolor=PLOTLY_GRID, linecolor="#243044", ticksuffix="%"),
            )
            st.plotly_chart(
                fig_v,
                alt=f"Rolling 30-day annualized volatility for {meta.purity_label} gold",
            )

# Bottom wide purity snapshot table
with st.card(
    "Standardized Indian gold snapshot (INR per 10 g)",
    icon=":material/diamond:",
    caption="24K is the primary reference series; 22K (22/24) and 18K (18/24) are purity-scaled views",
):
    purities = get_cached_processed_purities()
    snap_rows = []
    for p in ("24K", "22K", "18K"):
        pdf = purities[p]
        latest = float(pdf["close"].iloc[-1])
        prev = float(pdf["close"].iloc[-2])
        min_px = float(pdf["close"].min())
        max_px = float(pdf["close"].max())
        snap_rows.append(
            {
                "Purity": p,
                "Series classification": "Primary source" if p == "24K" else "Scaled view (derived from 24K)",
                "Latest (₹/10g)": latest,
                "1d change": (latest / prev - 1.0),
                "Dataset low": min_px,
                "Dataset peak": max_px,
                "As of": pdf["date"].iloc[-1].strftime("%Y-%m-%d"),
            }
        )
    st.dataframe(
        snap_rows,
        hide_index=True,
        column_config={
            "Latest (₹/10g)": st.column_config.NumberColumn("Latest (₹/10g)", format="₹%.0f"),
            "1d change": st.column_config.NumberColumn("1d change", format="percent"),
            "Dataset low": st.column_config.NumberColumn("Dataset low", format="₹%.0f"),
            "Dataset peak": st.column_config.NumberColumn("Dataset peak", format="₹%.0f"),
        },
        alt="Standardized 24K primary and 22K/18K scaled Indian gold price snapshot",
    )
