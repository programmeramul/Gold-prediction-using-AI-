"""Market overview page: KPIs, price & moving averages, returns, and raw data."""

import streamlit as st

from utils.data import add_overview_indicators, dataframe_to_csv_bytes, get_data_summary
from utils.state import (
    column_price_format,
    echarts_price_format,
    format_price,
    get_active_dataset,
)

df, source_label, warnings, meta = get_active_dataset()
px_fmt = echarts_price_format(meta)
col_fmt = column_price_format(meta)

st.caption(
    f"Source: **{source_label}** · Prices in {meta.currency_code} {meta.unit_label}. "
    f"{meta.source_note}"
)
for msg in warnings:
    st.warning(msg, icon=":material/warning:")

summary = get_data_summary(df)
indicators = add_overview_indicators(df)

# KPI row — every metric uses delta or uniform parts so cards align evenly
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
        format_price(summary["latest_close"] - float(df["close"].iloc[max(0, len(df) - 22)]), meta, signed=True),
        delta_description="vs. ~1 month ago",
        border=True,
        chart_data=summary["sparkline_30d"],
        chart_type="line",
    )
    st.metric(
        "1-year change",
        f"{summary['pct_1y'] * 100:+.2f}%",
        format_price(summary["latest_close"] - float(df["close"].iloc[max(0, len(df) - 253)]), meta, signed=True),
        delta_description="vs. ~1 year ago",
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

# Filter toolbar for chart horizon
with st.container(horizontal=True, vertical_alignment="center"):
    horizon = st.segmented_control(
        "Time range",
        ["3M", "6M", "1Y", "3Y", "All"],
        default="1Y",
        required=True,
        key="overview_horizon",
        bind="query-params",
    )
    ma_selection = st.pills(
        "Moving averages",
        ["20-day", "50-day", "200-day"],
        default=["20-day", "50-day"],
        selection_mode="multi",
        key="overview_mas",
    )

horizon_rows = {"3M": 63, "6M": 126, "1Y": 252, "3Y": 756, "All": len(indicators)}
chart_df = indicators.tail(horizon_rows[horizon]).copy()

price_cols = ["date", "close"]
price_series: list[dict] = [
    {
        "type": "line",
        "name": "Close",
        "showSymbol": False,
        "lineStyle": {"width": 2.2},
        "encode": {"x": "date", "y": "close"},
    }
]
ma_map = {"20-day": "ma_20", "50-day": "ma_50", "200-day": "ma_200"}
for label in ma_selection:
    col_name = ma_map[label]
    if chart_df[col_name].notna().any():
        price_cols.append(col_name)
        price_series.append(
            {
                "type": "line",
                "name": f"{label} SMA",
                "showSymbol": False,
                "lineStyle": {"width": 1.4, "type": "dashed"},
                "encode": {"x": "date", "y": col_name},
            }
        )

price_source = chart_df[price_cols].copy()
numeric_price_cols = [c for c in price_cols if c != "date"]
price_source[numeric_price_cols] = price_source[numeric_price_cols].round(2)

with st.card(
    "Gold price history",
    icon=":material/show_chart:",
    caption=f"52-week range: {format_price(summary['low_52w'], meta)} – {format_price(summary['high_52w'], meta)}",
):
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": px_fmt},
            "grid": {"left": 68, "right": 24, "top": 40, "bottom": 68},
            "dataset": {"source": price_source},
            "xAxis": {"type": "time"},
            "yAxis": {"type": "value", "scale": True, "axisLabel": {"formatter": px_fmt}},
            "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 20, "bottom": 12}],
            "series": price_series,
        },
        height=390,
        alt=(
            f"Gold close price over {horizon}, moving from "
            f"{format_price(float(chart_df['close'].iloc[0]), meta)} to "
            f"{format_price(float(chart_df['close'].iloc[-1]), meta)}"
        ),
    )

col_left, col_right = st.columns(2)

with col_left.card(
    "Rolling 30-day volatility",
    icon=":material/waves:",
    caption="Annualized standard deviation of daily returns",
):
    vol_df = chart_df[["date", "volatility_30d"]].dropna().copy()
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "grid": {"left": 56, "right": 20, "top": 24, "bottom": 36},
            "dataset": {"source": vol_df},
            "xAxis": {"type": "time"},
            "yAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
            "series": [
                {
                    "type": "line",
                    "name": "30-day volatility",
                    "showSymbol": False,
                    "areaStyle": {"opacity": 0.18},
                    "encode": {"x": "date", "y": "volatility_30d"},
                }
            ],
        },
        height=270,
        alt=f"Annualized 30-day gold price volatility over {horizon}",
    )

with col_right.card(
    "Drawdown from peak",
    icon=":material/trending_down:",
    caption="Percent decline from running all-time high",
):
    dd_df = chart_df[["date", "drawdown"]].dropna().copy()
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "grid": {"left": 56, "right": 20, "top": 24, "bottom": 36},
            "dataset": {"source": dd_df},
            "xAxis": {"type": "time"},
            "yAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
            "series": [
                {
                    "type": "line",
                    "name": "Drawdown",
                    "showSymbol": False,
                    "areaStyle": {"opacity": 0.2},
                    "encode": {"x": "date", "y": "drawdown"},
                }
            ],
        },
        height=270,
        alt=f"Gold drawdown percentage from running peak over {horizon}",
    )

with st.card(
    "Historical price table",
    icon=":material/table_rows:",
    caption=f"Showing most recent {min(250, len(chart_df)):,} rows in selected window",
) as table_card:
    table_card.header_extras.download_button(
        "Export CSV",
        data=dataframe_to_csv_bytes(chart_df),
        file_name=f"gold_prices_{horizon.lower()}.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    display_cols = ["date", "close", "ma_20", "ma_50", "daily_return", "volatility_30d", "drawdown"]
    if "basis" in chart_df.columns:
        display_cols.append("basis")
    for extra in ("open", "high", "low", "volume"):
        if extra in chart_df.columns:
            display_cols.insert(1, extra)
    display_df = chart_df[display_cols].sort_values("date", ascending=False).head(250)
    st.dataframe(
        display_df,
        hide_index=True,
        height=320,
        column_config={
            "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
            "open": st.column_config.NumberColumn("Open", format=col_fmt),
            "high": st.column_config.NumberColumn("High", format=col_fmt),
            "low": st.column_config.NumberColumn("Low", format=col_fmt),
            "close": st.column_config.NumberColumn("Close", format=col_fmt),
            "volume": st.column_config.NumberColumn("Volume", format="%d"),
            "ma_20": st.column_config.NumberColumn("20-day SMA", format=col_fmt),
            "ma_50": st.column_config.NumberColumn("50-day SMA", format=col_fmt),
            "daily_return": st.column_config.NumberColumn("Daily return", format="percent"),
            "volatility_30d": st.column_config.NumberColumn("30d volatility", format="percent"),
            "drawdown": st.column_config.NumberColumn("Drawdown", format="percent"),
            "basis": st.column_config.TextColumn("Basis"),
        },
        alt="Recent historical gold prices and technical indicators",
    )

with st.expander("How the daily indicators are computed", icon=":material/menu_book:"):
    st.markdown(
        "- **Moving averages (SMA):** rolling 20-, 50-, and 200-trading-day mean close price.\n"
        "- **30-day volatility:** rolling 30-day standard deviation of daily returns annualized by √252.\n"
        "- **Drawdown:** current close divided by running cumulative peak close, minus 1.\n"
        "- Note: when using the demo dataset, prices are synthetically generated for testing and learning."
    )
