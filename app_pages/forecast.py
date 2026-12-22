"""Forecast page: recursive multi-day horizon projection with uncertainty bands."""

import numpy as np
import pandas as pd
import streamlit as st

from utils.data import dataframe_to_csv_bytes
from utils.ml import MODEL_OPTIONS, generate_forecast
from utils.state import (
    column_price_format,
    echarts_price_format,
    format_price,
    get_active_dataset,
    run_cached_training,
)

df, source_label, _, meta = get_active_dataset()
px_fmt = echarts_price_format(meta)
col_fmt = column_price_format(meta)

st.caption(
    f"Recursive multi-day forecast on **{source_label}** with empirical residual uncertainty intervals. "
    "Use for educational exploration — not financial advice."
)

# Ensure models are trained using current shared settings
active_models = tuple(st.session_state.get("selected_models") or MODEL_OPTIONS[:3])
try:
    eval_bundle = run_cached_training(
        df=df,
        selected_models=active_models,
        test_size_pct=int(st.session_state["test_size_pct"]),
        ridge_alpha=float(st.session_state["ridge_alpha"]),
        n_estimators=int(st.session_state["n_estimators"]),
        max_depth=int(st.session_state["max_depth"]),
        gb_max_depth=int(st.session_state["gb_max_depth"]),
        learning_rate=float(st.session_state["learning_rate"]),
    )
except ValueError as err:
    st.error(str(err), icon=":material/error:", title="Cannot generate forecast")
    st.stop()

results = eval_bundle["results"]
leaderboard: pd.DataFrame = eval_bundle["leaderboard"]
default_model = next(
    (name for name in leaderboard["Model"].tolist() if name in results),
    next(iter(results.keys())),
)

with st.container(border=True):
    c1, c2, c3, c4 = st.columns([2, 1.3, 1.3, 1.2], vertical_alignment="bottom")
    chosen_model_name = c1.selectbox(
        "Forecast model",
        list(results.keys()),
        index=list(results.keys()).index(default_model),
        key="forecast_model_name",
    )
    horizon_days = c2.slider(
        "Horizon (trading days)",
        min_value=5,
        max_value=90,
        value=30,
        step=5,
        key="forecast_horizon_days",
    )
    monthly_scenario = c3.slider(
        "What-if drift (%/month)",
        min_value=-5.0,
        max_value=5.0,
        value=0.0,
        step=0.25,
        help="Optional macro stress test added on top of the model's predicted daily return.",
        key="forecast_scenario_drift",
    )
    lookback_days = c4.segmented_control(
        "History shown",
        [60, 120, 252],
        default=120,
        required=True,
        format_func=lambda d: f"{d}d",
        key="forecast_lookback",
    )

chosen_result = results[chosen_model_name]
forecast_df = generate_forecast(
    df=df,
    estimator=chosen_result.estimator,
    horizon_days=int(horizon_days),
    residual_log_std=chosen_result.residual_log_std,
    monthly_scenario_pct=float(monthly_scenario),
    freq="D" if meta.is_seven_day else "B",
)

last_actual = float(df["close"].iloc[-1])
end_p50 = float(forecast_df["p50"].iloc[-1])
end_p10 = float(forecast_df["p10"].iloc[-1])
end_p90 = float(forecast_df["p90"].iloc[-1])
end_pct = end_p50 / last_actual - 1.0

with st.container(horizontal=True):
    st.metric(
        "Current close",
        format_price(last_actual, meta),
        df["date"].iloc[-1].strftime("%Y-%m-%d"),
        delta_color="off",
        border=True,
    )
    st.metric(
        f"{horizon_days}-day projected close",
        format_price(end_p50, meta),
        f"{end_pct * 100:+.2f}%",
        delta_description=f"{format_price(end_p50 - last_actual, meta, signed=True)} vs. today",
        border=True,
    )
    st.metric(
        "80% interval low (p10)",
        format_price(end_p10, meta),
        f"{(end_p10 / last_actual - 1.0) * 100:+.2f}%",
        delta_color="off",
        border=True,
    )
    st.metric(
        "80% interval high (p90)",
        format_price(end_p90, meta),
        f"{(end_p90 / last_actual - 1.0) * 100:+.2f}%",
        delta_color="off",
        border=True,
    )

# Prepare combined history + forecast dataset for ECharts fan chart
hist_tail = df[["date", "close"]].tail(int(lookback_days)).copy()
hist_tail = hist_tail.rename(columns={"close": "actual"})
hist_tail["p50"] = np.nan
hist_tail["p10"] = np.nan
hist_tail["p90"] = np.nan
hist_tail["band_80_width"] = np.nan
hist_tail["p025"] = np.nan
hist_tail["band_95_width"] = np.nan

# Bridge the last actual point onto the forecast series so the curve connects cleanly
bridge = pd.DataFrame(
    {
        "date": [hist_tail["date"].iloc[-1]],
        "actual": [np.nan],
        "p50": [last_actual],
        "p10": [last_actual],
        "p90": [last_actual],
        "band_80_width": [0.0],
        "p025": [last_actual],
        "band_95_width": [0.0],
    }
)
fc_plot = forecast_df[
    ["date", "p50", "p10", "p90", "band_80_width", "p025", "band_95_width"]
].copy()
fc_plot["actual"] = np.nan

combined = pd.concat([hist_tail, bridge, fc_plot], ignore_index=True)

hidden_band_base = {
    "type": "line",
    "showSymbol": False,
    "stackStrategy": "all",
    "tooltip": {"show": False},
    "lineStyle": {"width": 0},
}

with st.card(
    f"Gold price projection ({chosen_model_name})",
    icon=":material/query_stats:",
    caption="Historical close with median forecast plus 80% and 95% expanding empirical bands",
):
    st.echarts_chart(
        {
            "legend": {"data": ["Historical close", "Median forecast", "80% band", "95% band"]},
            "tooltip": {"trigger": "axis", "valueFormatter": px_fmt},
            "grid": {"left": 68, "right": 24, "top": 40, "bottom": 68},
            "dataset": {"source": combined},
            "xAxis": {"type": "time"},
            "yAxis": {"type": "value", "scale": True, "axisLabel": {"formatter": px_fmt}},
            "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 20, "bottom": 12}],
            "series": [
                {
                    **hidden_band_base,
                    "name": "95% band",
                    "stack": "band95",
                    "encode": {"x": "date", "y": "p025"},
                },
                {
                    **hidden_band_base,
                    "name": "95% band",
                    "stack": "band95",
                    "areaStyle": {"opacity": 0.12},
                    "encode": {"x": "date", "y": "band_95_width"},
                },
                {
                    **hidden_band_base,
                    "name": "80% band",
                    "stack": "band80",
                    "encode": {"x": "date", "y": "p10"},
                },
                {
                    **hidden_band_base,
                    "name": "80% band",
                    "stack": "band80",
                    "areaStyle": {"opacity": 0.22},
                    "encode": {"x": "date", "y": "band_80_width"},
                },
                {
                    "type": "line",
                    "name": "Historical close",
                    "showSymbol": False,
                    "lineStyle": {"width": 2.2},
                    "encode": {"x": "date", "y": "actual"},
                },
                {
                    "type": "line",
                    "name": "Median forecast",
                    "showSymbol": False,
                    "lineStyle": {"width": 2.2, "type": "dashed"},
                    "encode": {
                        "x": "date",
                        "y": "p50",
                        "tooltip": ["p90", "p50", "p10"],
                    },
                },
            ],
        },
        height=400,
        alt=(
            f"{horizon_days}-day gold price forecast from {chosen_model_name}, "
            f"median reaching {format_price(end_p50, meta)} with 80% range "
            f"{format_price(end_p10, meta)} to {format_price(end_p90, meta)}"
        ),
    )

with st.card(
    "Forecast schedule",
    icon=":material/calendar_month:",
    caption="Business-day projections with 80% (p10–p90) and 95% (p02.5–p97.5) intervals",
) as fc_card:
    export_df = forecast_df[["date", "step", "p025", "p10", "p50", "p90", "p975", "daily_return_pct"]]
    fc_card.header_extras.download_button(
        "Export forecast CSV",
        data=dataframe_to_csv_bytes(export_df),
        file_name=f"gold_forecast_{horizon_days}d.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    st.dataframe(
        export_df,
        hide_index=True,
        height=310,
        column_config={
            "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
            "step": st.column_config.NumberColumn("Day +", format="%d"),
            "p025": st.column_config.NumberColumn("95% low", format=col_fmt),
            "p10": st.column_config.NumberColumn("80% low", format=col_fmt),
            "p50": st.column_config.NumberColumn("Projected close", format=col_fmt),
            "p90": st.column_config.NumberColumn("80% high", format=col_fmt),
            "p975": st.column_config.NumberColumn("95% high", format=col_fmt),
            "daily_return_pct": st.column_config.NumberColumn("Step return", format="%+.3f%%"),
        },
        alt=f"Daily forecast values and confidence bounds over next {horizon_days} trading days",
    )

st.warning(
    "Market prices react to macroeconomic shocks, interest rates, currency moves, and geopolitical events "
    "that univariate price-history models cannot foresee. Treat forecasts as illustrative analysis only.",
    icon=":material/info:",
    title="Important disclaimer",
)
