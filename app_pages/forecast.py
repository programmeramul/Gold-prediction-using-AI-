"""Page 5: Gold price prediction — next-day and exploratory multi-day forecasts with SQLite save."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.db import save_forecast_batch, save_next_day_prediction
from utils.eda import (
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_RED,
    GOLD_24K,
    MUTED_GRAY,
    PLOTLY_BG,
    PLOTLY_GRID,
    PLOTLY_PANEL,
    PLOTLY_TEXT,
)
from utils.predictor import (
    SUPPORTED_HORIZONS,
    UNCERTAINTY_CAVEAT,
    forecast_to_csv_bytes,
    generate_experimental_forecast,
    predict_next_day,
)
from utils.state import (
    format_inr,
    get_active_dataset,
    get_cached_predictor,
    get_cached_processed_purities,
    get_latest_registered_model_run_id,
)
from utils.theme import render_compact_notice, render_page_header

active_df, source_label, _, active_meta = get_active_dataset()
is_uploaded = bool(st.session_state.get("data_is_uploaded", False))

render_page_header(
    title="Price Prediction",
    subtitle="Next-day and exploratory multi-day projections from the persisted 24K Ridge model (zero retraining). Forecasts stay strictly separate from actual prices.",
    kicker="GOLD AI TERMINAL · FORECASTING ENGINE",
    badges=[
        ("24K RIDGE · ALPHA=50", "accent"),
        ("EXPERIMENTAL · IS_ACTUAL=0", "warn"),
    ],
)

if active_meta.currency_code != "INR" and not is_uploaded:
    render_compact_notice(
        "Currency mismatch",
        f"Active sidebar dataset is {active_meta.currency_code} {active_meta.unit_label} (demo). Switch sidebar to bhavflow-daily-rates.csv for meaningful INR/10g forecasts.",
    )

try:
    artifact = get_cached_predictor()
except Exception as exc:
    st.error(str(exc), icon=":material/error:", title="Saved 24K model unavailable")
    st.stop()

# Controls row
with st.container(border=True):
    c1, c2, c3 = st.columns([1.2, 1.4, 1.2], vertical_alignment="bottom")
    purity = c1.segmented_control(
        "Output purity",
        ["24K", "22K", "18K"],
        default="24K",
        required=True,
        key="pred_purity",
    )
    horizon_days = c2.segmented_control(
        "Forecast horizon (steps)",
        list(SUPPORTED_HORIZONS),
        default=7,
        required=True,
        format_func=lambda d: "Next day (1d)" if d == 1 else f"{d}d (exploratory)",
        key="pred_horizon_days",
    )
    history_window = c3.segmented_control(
        "History shown in chart",
        [60, 120, 252],
        default=120,
        required=True,
        format_func=lambda d: f"{d}d",
        key="pred_history_window",
    )

# Use the exact primary 24K series for local Bhavflow datasets to avoid reverse-rounding drift
if not is_uploaded and "bhavflow" in active_meta.filename.lower() and active_meta.filename == "bhavflow-daily-rates.csv":
    base_df = get_cached_processed_purities()["24K"][["date", "close"]].copy()
else:
    base_df = active_df[["date", "close"]].copy()
    if active_meta.purity_label == "22K":
        base_df["close"] = base_df["close"] * (24.0 / 22.0)
    elif active_meta.purity_label == "18K":
        base_df["close"] = base_df["close"] * (24.0 / 18.0)

try:
    next_day = predict_next_day(base_df, artifact=artifact, purity=purity)
    fc_df, fc_info = generate_experimental_forecast(
        base_df, horizon_days=int(horizon_days), artifact=artifact, purity=purity
    )
except ValueError as err:
    st.error(str(err), icon=":material/error:", title="Prediction validation failed")
    st.stop()

move_color = ACCENT_GREEN if next_day.ml_predicted_pct_change >= 0 else ACCENT_RED
horizon_label = "Next calendar day (1 step)" if horizon_days == 1 else f"{horizon_days} calendar days (recursive)"

# Analytical AI Forecasting Identity strip
st.html(
    f"""
    <div class="term-forecast-strip">
      <div class="term-fs-cell">
        <div class="term-fs-lbl">SELECTED MODEL</div>
        <div class="term-fs-val term-org">{artifact.metadata.get('model_name', 'Ridge regression')}</div>
      </div>
      <div class="term-fs-cell">
        <div class="term-fs-lbl">FORECAST HORIZON</div>
        <div class="term-fs-val">{horizon_label}</div>
      </div>
      <div class="term-fs-cell">
        <div class="term-fs-lbl">NEXT-DAY PREDICTED ({purity})</div>
        <div class="term-fs-val term-ylw">{format_inr(next_day.ml_predicted_inr_per_10g)}</div>
      </div>
      <div class="term-fs-cell">
        <div class="term-fs-lbl">EXPECTED MOVE VS LAST</div>
        <div class="term-fs-val" style="color: {move_color};">{next_day.ml_predicted_pct_change:+.2f}%</div>
      </div>
      <div class="term-fs-cell">
        <div class="term-fs-lbl">NAIVE BASELINE</div>
        <div class="term-fs-val">{format_inr(next_day.naive_baseline_inr_per_10g)}</div>
      </div>
      <div class="term-fs-cell">
        <div class="term-fs-lbl">APPROX. 80% INTERVAL*</div>
        <div class="term-fs-val">{format_inr(next_day.band_80_low_inr_per_10g, decimals=0)} – {format_inr(next_day.band_80_high_inr_per_10g, decimals=0)}</div>
      </div>
    </div>
    """
)

render_compact_notice(
    "Experimental forecast — not guaranteed accuracy",
    (
        "Ridge is the best ML candidate by CV RMSE but did NOT beat the naive last-price baseline "
        "(CV RMSE ₹2,553 vs ₹2,488; test RMSE ₹2,020 vs ₹1,900). "
        + (
            f"The {horizon_days}-day horizon applies the 1-day model recursively — errors compound and Indian holidays are not modeled."
            if horizon_days > 1
            else "Single-step output uses Gaussian-approximated residual bands (*), not guaranteed confidence intervals."
        )
    ),
)

# Next-day headline KPI row
with st.container(horizontal=True):
    st.metric(
        f"Last actual ({next_day.as_of_date})",
        format_inr(next_day.last_actual_inr_per_10g),
        f"{purity} · {next_day.purity_method.replace('_', ' ')}",
        delta_color="off",
        border=True,
    )
    st.metric(
        f"Next-day ML ({next_day.target_date})",
        format_inr(next_day.ml_predicted_inr_per_10g),
        f"{next_day.ml_predicted_pct_change:+.2f}%",
        delta_description=f"{format_inr(next_day.ml_minus_naive_inr_per_10g, signed=True)} vs naive",
        border=True,
    )
    st.metric(
        "Naive baseline (last price)",
        format_inr(next_day.naive_baseline_inr_per_10g),
        "0.00% change",
        delta_description="strongest overall benchmark",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Approx. 80% residual band",
        f"{format_inr(next_day.band_80_low_inr_per_10g, decimals=0)} – {format_inr(next_day.band_80_high_inr_per_10g, decimals=0)}",
        "Gaussian-approx.",
        delta_description="not a guaranteed CI",
        delta_color="off",
        border=True,
    )

# Interactive Plotly fan chart separating historical actuals from experimental predictions
hist_tail = base_df.sort_values("date").tail(int(history_window)).copy()
scale = 1.0 if purity == "24K" else (22.0 / 24.0 if purity == "22K" else 18.0 / 24.0)
hist_tail["display_price"] = hist_tail["close"] * scale
fc_dates = pd.to_datetime(fc_df["date"])

fig = go.Figure()

# 95% Gaussian-approximated residual band
fig.add_trace(
    go.Scatter(
        x=pd.concat([fc_dates, fc_dates[::-1]], ignore_index=True),
        y=pd.concat([fc_df["band_95_high"], fc_df["band_95_low"][::-1]], ignore_index=True),
        fill="toself",
        fillcolor="rgba(77, 166, 255, 0.09)",
        line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip",
        name="95% Gaussian-approx. band",
    )
)
# 80% Gaussian-approximated residual band
fig.add_trace(
    go.Scatter(
        x=pd.concat([fc_dates, fc_dates[::-1]], ignore_index=True),
        y=pd.concat([fc_df["band_80_high"], fc_df["band_80_low"][::-1]], ignore_index=True),
        fill="toself",
        fillcolor="rgba(255, 159, 0, 0.16)",
        line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip",
        name="80% Gaussian-approx. band",
    )
)
# Historical actual/reference series
fig.add_trace(
    go.Scatter(
        x=hist_tail["date"],
        y=hist_tail["display_price"],
        name="Historical actual/reference",
        mode="lines",
        line=dict(color=GOLD_24K, width=2.2),
        hovertemplate="%{x|%Y-%m-%d}<br>Historical: ₹%{y:,.2f}<extra></extra>",
    )
)
# Bridge point to connect curve cleanly visually without overwriting actuals
bridge_x = pd.concat([pd.Series([hist_tail["date"].iloc[-1]]), fc_dates], ignore_index=True)
bridge_ml_y = pd.concat(
    [pd.Series([hist_tail["display_price"].iloc[-1]]), fc_df["ml_predicted_inr_per_10g"]],
    ignore_index=True,
)
bridge_naive_y = pd.concat(
    [pd.Series([hist_tail["display_price"].iloc[-1]]), fc_df["naive_baseline_inr_per_10g"]],
    ignore_index=True,
)

fig.add_trace(
    go.Scatter(
        x=bridge_x,
        y=bridge_ml_y,
        name=f"Experimental ML ({horizon_days}d, is_actual=0)",
        mode="lines+markers" if horizon_days <= 7 else "lines",
        line=dict(color=ACCENT_BLUE, width=2.2, dash="dash"),
        hovertemplate="%{x|%Y-%m-%d}<br>ML predicted: ₹%{y:,.2f}<extra></extra>",
    )
)
fig.add_trace(
    go.Scatter(
        x=bridge_x,
        y=bridge_naive_y,
        name="Naive baseline (last price)",
        mode="lines",
        line=dict(color=MUTED_GRAY, width=1.6, dash="dot"),
        hovertemplate="%{x|%Y-%m-%d}<br>Naive baseline: ₹%{y:,.2f}<extra></extra>",
    )
)

fig.update_layout(
    title=dict(
        text=f"{purity} GOLD: HISTORICAL VS {horizon_days}-STEP EXPERIMENTAL FORECAST (₹/10G)",
        font=dict(color="#FF9F00", size=12, family="JetBrains Mono, monospace"),
        x=0.0,
        y=0.97,
    ),
    paper_bgcolor=PLOTLY_BG,
    plot_bgcolor=PLOTLY_PANEL,
    font=dict(color=PLOTLY_TEXT, size=11, family="JetBrains Mono, monospace"),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.03,
        xanchor="left",
        x=0.0,
        bgcolor="rgba(0,0,0,0)",
        font=dict(size=10.5),
    ),
    margin=dict(l=66, r=18, t=58, b=38),
    height=395,
    hovermode="x unified",
    hoverlabel=dict(bgcolor="#111820", bordercolor="#FF9F00", font=dict(color="#F1F5F9", size=11.5, family="JetBrains Mono, monospace")),
    modebar=dict(bgcolor="rgba(8,11,15,0.82)", color="#8B98A5", activecolor="#FFD43B"),
    xaxis=dict(gridcolor=PLOTLY_GRID, linecolor="#2D3A48", zeroline=False, showgrid=True, tickfont=dict(size=10.5), automargin=True),
    yaxis=dict(
        title=dict(text="Price (₹/10g)", font=dict(size=10.5, color="#9AA6B2")),
        gridcolor=PLOTLY_GRID,
        linecolor="#2D3A48",
        zeroline=False,
        tickprefix="₹",
        tickformat=",.0f",
        tickfont=dict(size=10.5),
        automargin=True,
    ),
)

with st.card(
    "Historical vs. experimental forecast",
    icon=":material/query_stats:",
    caption=(
        f"Date steps: {fc_info['date_step_type'].replace('_', ' ')} "
        f"(Indian holidays modeled: {fc_info['indian_holidays_considered']})"
    ),
):
    st.plotly_chart(
        fig,
        alt=(
            f"Historical {purity} gold close followed by {horizon_days}-step experimental Ridge "
            f"forecast, naive baseline, and Gaussian-approximated 80% and 95% residual bands"
        ),
    )

# Forecast table + explicit export & idempotent SQLite save
with st.card(
    f"Forecast schedule ({horizon_days} step{'s' if horizon_days > 1 else ''}, is_actual = 0)",
    icon=":material/table_rows:",
    caption=f"Methodology: {fc_info['methodology']} · Reliability: {fc_info['reliability_tier']}",
) as tbl_card:
    tbl_card.header_extras.download_button(
        "Export CSV",
        data=forecast_to_csv_bytes(fc_df),
        file_name=f"gold_{purity.lower()}_forecast_{horizon_days}d.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    st.dataframe(
        fc_df[
            [
                "date",
                "step",
                "purity",
                "ml_predicted_inr_per_10g",
                "naive_baseline_inr_per_10g",
                "ml_minus_naive_inr_per_10g",
                "band_80_low",
                "band_80_high",
                "band_95_low",
                "band_95_high",
                "is_actual",
            ]
        ],
        hide_index=True,
        height=300,
        column_config={
            "ml_predicted_inr_per_10g": st.column_config.NumberColumn("ML predicted", format="₹%.2f"),
            "naive_baseline_inr_per_10g": st.column_config.NumberColumn("Naive baseline", format="₹%.2f"),
            "ml_minus_naive_inr_per_10g": st.column_config.NumberColumn("ML − naive", format="₹%+.2f"),
            "band_80_low": st.column_config.NumberColumn("80% low*", format="₹%.2f"),
            "band_80_high": st.column_config.NumberColumn("80% high*", format="₹%.2f"),
            "band_95_low": st.column_config.NumberColumn("95% low*", format="₹%.2f"),
            "band_95_high": st.column_config.NumberColumn("95% high*", format="₹%.2f"),
            "is_actual": st.column_config.CheckboxColumn("Actual?"),
        },
        alt=f"Experimental {horizon_days}-step {purity} gold predictions and naive baseline",
    )

# Explicit user-action save to SQLite (disabled when viewing an uploaded CSV to keep isolation strict!)
with st.container(border=True):
    st.markdown("#### :material/save: Save prediction to SQLite history")
    if is_uploaded:
        st.info(
            "Saving is disabled while an uploaded CSV is active so session uploads remain strictly "
            "isolated from `data/gold_ai.db`.",
            icon=":material/shield:",
        )
    elif active_meta.currency_code != "INR":
        st.info(
            "Saving is disabled for non-INR demo datasets.",
            icon=":material/shield:",
        )
    else:
        st.caption(
            "Saves strictly into the `predictions` table (`is_actual = 0`). "
            "Duplicate entries are skipped idempotently (`INSERT OR IGNORE`) — existing records are never overwritten."
        )
        if st.button(
            f"Save {purity} {horizon_days}-day forecast to SQLite",
            type="primary",
            icon=":material/database:",
            key="btn_save_forecast_db",
        ):
            model_run_id = get_latest_registered_model_run_id()
            if horizon_days == 1:
                inserted_id = save_next_day_prediction(
                    next_day,
                    model_run_id=model_run_id,
                    date_step_type=fc_info["date_step_type"],
                )
                if inserted_id is not None:
                    st.success(
                        f"Saved next-day {purity} prediction (id={inserted_id}, `is_actual=0`).",
                        icon=":material/check_circle:",
                    )
                else:
                    st.info(
                        "Identical next-day prediction already exists in SQLite — skipped without overwriting.",
                        icon=":material/info:",
                    )
            else:
                res = save_forecast_batch(fc_df, fc_info, model_run_id=model_run_id)
                st.success(
                    f"Inserted **{res['inserted']}** new row(s); skipped **{res['skipped_duplicates']}** existing duplicate(s) without overwriting.",
                    icon=":material/check_circle:",
                )

with st.expander("Uncertainty & date-step caveats", icon=":material/menu_book:"):
    st.markdown(f"- **Gaussian-approximated residual bands (`*`):** {UNCERTAINTY_CAVEAT}")
    for lim in fc_info["limitations"]:
        st.markdown(f"- {lim}")
