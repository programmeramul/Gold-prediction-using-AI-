"""Page 1: Market overview — KPIs, trend chart, provenance, and latest saved forecast preview."""

import streamlit as st

from utils.data import get_data_summary
from utils.eda import build_price_ma_plotly_figure, prepare_eda_frame
from utils.predictor import predict_next_day
from utils.state import (
    format_inr,
    format_price,
    get_active_dataset,
    get_cached_predictor,
    get_cached_processed_purities,
)

df, source_label, warnings, meta = get_active_dataset()

st.caption(
    f"Active dataset: **{source_label}** · Currency & unit: "
    f"**{meta.currency_code} {meta.unit_label}** · {meta.source_note}"
)

for msg in warnings:
    st.warning(msg, icon=":material/warning:")

summary = get_data_summary(df)
eda_frame = prepare_eda_frame(df)

# KPI row with consistent parts (value + delta + sparkline)
with st.container(horizontal=True):
    st.metric(
        "Latest close",
        format_price(summary["latest_close"], meta),
        f"{summary['day_pct'] * 100:+.2f}%",
        delta_description="daily move",
        border=True,
        chart_data=summary["sparkline_30d"],
        chart_type="area",
    )
    st.metric(
        "30-day change",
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
    st.metric(
        "Period range (high)",
        format_price(summary["high_52w"], meta),
        f"Low {format_price(summary['low_52w'], meta)}",
        delta_description="trailing 12m",
        delta_color="off",
        border=True,
        chart_data=summary["sparkline_90d"],
        chart_type="line",
    )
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

# Horizon filter for headline chart
horizon = st.segmented_control(
    "Chart window",
    ["3M", "6M", "1Y", "All"],
    default="All",
    required=True,
    key="overview_window",
)
window_rows = {"3M": 90, "6M": 180, "1Y": 365, "All": len(eda_frame)}
chart_slice = eda_frame.tail(window_rows[horizon])

with st.card(
    f"Gold {meta.purity_label} price & moving averages",
    icon=":material/show_chart:",
    caption=f"Historical / reference data ({meta.currency_code} {meta.unit_label}) — shaded green zone marks live-recorded dates",
):
    fig = build_price_ma_plotly_figure(
        chart_slice,
        purity_label=meta.purity_label,
        currency_symbol=meta.currency_symbol,
    )
    fig.update_layout(height=400)
    st.plotly_chart(
        fig,
        alt=(
            f"Gold {meta.purity_label} price over {horizon}, latest close "
            f"{format_price(summary['latest_close'], meta)}"
        ),
    )

# Quick purity overview & saved next-day preview (using persisted 24K Ridge artifact, zero retraining)
col_left, col_right = st.columns([1.2, 1])

with col_left.card(
    "Standardized Indian rates snapshot",
    icon=":material/diamond:",
    caption="Primary 24K series with 22K and 18K purity-scaled views (INR per 10 g)",
):
    purities = get_cached_processed_purities()
    snap_rows = []
    for p in ("24K", "22K", "18K"):
        pdf = purities[p]
        latest = float(pdf["close"].iloc[-1])
        prev = float(pdf["close"].iloc[-2])
        snap_rows.append(
            {
                "Purity": p,
                "Type": "Primary source" if p == "24K" else "Scaled view (derived)",
                "Latest (₹/10g)": latest,
                "1d change": (latest / prev - 1.0),
                "As of": pdf["date"].iloc[-1].strftime("%Y-%m-%d"),
            }
        )
    st.dataframe(
        snap_rows,
        hide_index=True,
        column_config={
            "Latest (₹/10g)": st.column_config.NumberColumn("Latest (₹/10g)", format="₹%.0f"),
            "1d change": st.column_config.NumberColumn("1d change", format="percent"),
        },
        alt="Latest Indian gold benchmark snapshot for 24K primary and 22K/18K scaled views",
    )

with col_right.card(
    "Experimental next-day forecast",
    icon=":material/psychology:",
    caption="Saved 24K Ridge artifact vs naive baseline — NOT an actual market price",
):
    try:
        artifact = get_cached_predictor()
        df24 = get_cached_processed_purities()["24K"]
        pred = predict_next_day(df24, artifact=artifact, purity="24K")
        st.metric(
            f"Projected 24K close ({pred.target_date})",
            format_inr(pred.ml_predicted_inr_per_10g),
            f"{pred.ml_predicted_pct_change:+.2f}%",
            delta_description=f"Naive baseline: {format_inr(pred.naive_baseline_inr_per_10g)}",
            delta_color="off",
        )
        st.caption(
            f"**Status:** :orange-badge[Experimental · is_actual=0]  \n"
            f"**Gaussian-approx. 80% band:** {format_inr(pred.band_80_low_inr_per_10g)} – "
            f"{format_inr(pred.band_80_high_inr_per_10g)}  \n"
            "Ridge is the best ML candidate by CV RMSE but does **not** beat the naive last-price baseline."
        )
    except Exception as exc:
        st.error(str(exc), icon=":material/error:", title="Saved predictor unavailable")
