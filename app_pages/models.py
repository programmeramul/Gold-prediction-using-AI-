"""Model training and comparison page using leak-free time-series evaluation."""

import pandas as pd
import streamlit as st

from utils.ml import MODEL_OPTIONS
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
    f"Chronological evaluation on **{source_label}** · Models predict next-day log returns "
    "from lagged price, momentum, volatility, RSI, and calendar features."
)

# Training configuration form so hyperparameter edits don't retrain on every keystroke
with st.form("training_config_form", border=True):
    st.markdown("#### Training configuration")
    c1, c2 = st.columns([2, 1])
    selected_models = c1.pills(
        "Models to compare",
        MODEL_OPTIONS,
        default=st.session_state["selected_models"],
        selection_mode="multi",
        key="form_selected_models",
    )
    test_size_pct = c2.slider(
        "Hold-out test split (%)",
        min_value=10,
        max_value=40,
        value=int(st.session_state["test_size_pct"]),
        step=5,
        help="Latest percentage of chronological observations reserved exclusively for out-of-sample testing.",
        key="form_test_size_pct",
    )

    adv = st.expander("Hyperparameters", icon=":material/tune:")
    with adv:
        p1, p2, p3, p4, p5 = st.columns(5)
        ridge_alpha = p1.number_input(
            "Ridge alpha",
            min_value=0.1,
            max_value=500.0,
            value=float(st.session_state["ridge_alpha"]),
            step=1.0,
            key="form_ridge_alpha",
        )
        n_estimators = p2.number_input(
            "Tree count",
            min_value=50,
            max_value=500,
            value=int(st.session_state["n_estimators"]),
            step=50,
            key="form_n_estimators",
        )
        max_depth = p3.number_input(
            "Forest max depth",
            min_value=3,
            max_value=20,
            value=int(st.session_state["max_depth"]),
            step=1,
            key="form_max_depth",
        )
        gb_max_depth = p4.number_input(
            "Boosting max depth",
            min_value=2,
            max_value=8,
            value=int(st.session_state["gb_max_depth"]),
            step=1,
            key="form_gb_max_depth",
        )
        learning_rate = p5.number_input(
            "Boosting learn rate",
            min_value=0.01,
            max_value=0.3,
            value=float(st.session_state["learning_rate"]),
            step=0.01,
            format="%.2f",
            key="form_learning_rate",
        )

    submitted = st.form_submit_button(
        "Train and evaluate models",
        type="primary",
        icon=":material/play_arrow:",
    )

if submitted:
    if not selected_models:
        st.error(
            "Choose at least one model to train and compare.",
            icon=":material/error:",
            title="No model selected",
        )
        st.stop()
    st.session_state["selected_models"] = list(selected_models)
    st.session_state["test_size_pct"] = int(test_size_pct)
    st.session_state["ridge_alpha"] = float(ridge_alpha)
    st.session_state["n_estimators"] = int(n_estimators)
    st.session_state["max_depth"] = int(max_depth)
    st.session_state["gb_max_depth"] = int(gb_max_depth)
    st.session_state["learning_rate"] = float(learning_rate)

active_models = tuple(st.session_state["selected_models"])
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
    st.error(str(err), icon=":material/error:", title="Training failed")
    st.stop()

results = eval_bundle["results"]
leaderboard: pd.DataFrame = eval_bundle["leaderboard"]
best_ml_name = next(
    (name for name in leaderboard["Model"].tolist() if name in results),
    next(iter(results.keys())),
)
best_res = results[best_ml_name]
baseline = eval_bundle["baseline"]

st.caption(
    f"**Train window:** {eval_bundle['train_start'].strftime('%Y-%m-%d')} → "
    f"{eval_bundle['train_end'].strftime('%Y-%m-%d')} ({eval_bundle['train_rows']:,} rows) · "
    f"**Test window:** {eval_bundle['test_start'].strftime('%Y-%m-%d')} → "
    f"{eval_bundle['test_end'].strftime('%Y-%m-%d')} ({eval_bundle['test_rows']:,} rows)"
)

with st.container(horizontal=True):
    st.metric(
        "Top ML model",
        best_res.name,
        format_price(best_res.rmse - baseline["rmse"], meta, signed=True),
        delta_description="RMSE vs. naive baseline",
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "Out-of-sample MAE",
        format_price(best_res.mae, meta),
        f"{best_res.mape * 100:.2f}%",
        delta_description="MAPE",
        delta_color="off",
        border=True,
    )
    st.metric(
        "R² score (price)",
        f"{best_res.r2:.4f}",
        f"{best_res.directional_accuracy * 100:.1f}%",
        delta_description="direction accuracy",
        delta_color="off",
        border=True,
    )

with st.card(
    "Model leaderboard",
    icon=":material/leaderboard:",
    caption=f"Sorted by lowest out-of-sample RMSE in {meta.currency_code} (includes zero-return naive baseline)",
):
    st.dataframe(
        leaderboard,
        hide_index=True,
        column_config={
            "Model": st.column_config.TextColumn("Model"),
            "MAE ($)": st.column_config.NumberColumn(f"MAE ({meta.currency_symbol})", format=col_fmt),
            "RMSE ($)": st.column_config.NumberColumn(f"RMSE ({meta.currency_symbol})", format=col_fmt),
            "MAPE": st.column_config.NumberColumn("MAPE", format="percent"),
            "R²": st.column_config.NumberColumn("R²", format="%.4f"),
            "Direction accuracy": st.column_config.NumberColumn(
                "Direction accuracy", format="percent"
            ),
        },
        alt="Out-of-sample error metrics comparing trained models against naive baseline",
    )

inspected_name = st.segmented_control(
    "Inspect model details",
    list(results.keys()),
    default=best_ml_name,
    required=True,
    key="inspected_model_name",
)
inspected = results[inspected_name]
preds = inspected.predictions

with st.card(
    f"Actual vs. predicted ({inspected_name})",
    icon=":material/compare:",
    caption="Out-of-sample one-step-ahead close price predictions on the held-out test window",
):
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": px_fmt},
            "grid": {"left": 68, "right": 24, "top": 40, "bottom": 68},
            "dataset": {"source": preds[["date", "actual", "predicted"]]},
            "xAxis": {"type": "time"},
            "yAxis": {"type": "value", "scale": True, "axisLabel": {"formatter": px_fmt}},
            "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 20, "bottom": 12}],
            "series": [
                {
                    "type": "line",
                    "name": "Actual close",
                    "showSymbol": False,
                    "lineStyle": {"width": 2.1},
                    "encode": {"x": "date", "y": "actual"},
                },
                {
                    "type": "line",
                    "name": "Predicted close",
                    "showSymbol": False,
                    "lineStyle": {"width": 1.8, "type": "dashed"},
                    "encode": {"x": "date", "y": "predicted"},
                },
            ],
        },
        height=350,
        alt=f"Actual versus predicted gold close price for {inspected_name} on the test split",
    )

c_left, c_right = st.columns(2)

with c_left.card(
    "Feature importance",
    icon=":material/bar_chart:",
    caption="Top 10 normalized predictors (absolute standardized coefficients for Ridge)",
):
    top_imp = inspected.feature_importance.head(10).sort_values("importance", ascending=True)
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "grid": {"left": 148, "right": 28, "top": 18, "bottom": 32},
            "dataset": {"source": top_imp},
            "xAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "name": "Importance",
                    "encode": {"x": "importance", "y": "feature"},
                }
            ],
        },
        height=300,
        alt=f"Top 10 feature importances for {inspected_name}",
    )

with c_right.card(
    "Prediction residuals",
    icon=":material/scatter_plot:",
    caption=f"Actual minus predicted price ({meta.currency_symbol}); centered around zero indicates unbiased predictions",
):
    res_df = preds[["date", "error"]].copy()
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": px_fmt},
            "grid": {"left": 68, "right": 20, "top": 24, "bottom": 36},
            "dataset": {"source": res_df},
            "xAxis": {"type": "time"},
            "yAxis": {"type": "value", "axisLabel": {"formatter": px_fmt}},
            "series": [
                {
                    "type": "bar",
                    "name": f"Error ({meta.currency_symbol})",
                    "encode": {"x": "date", "y": "error"},
                    "markLine": {"data": [{"yAxis": 0}], "symbol": "none"},
                }
            ],
        },
        height=300,
        alt=f"Test-set prediction errors over time for {inspected_name}",
    )

with st.expander("Leak-free evaluation notes", icon=":material/verified_user:"):
    st.markdown(
        "- **Why predict log returns?** Tree ensembles cannot extrapolate beyond the highest training price. "
        "Predicting next-day log return and compounding from today's close allows realistic behavior at all-time highs.\n"
        "- **No random shuffling:** The test split is strictly chronological so future prices never leak into training.\n"
        "- **Baseline check:** Always compare MAE/RMSE against the naive last-price baseline — daily financial prices are noisy, "
        "so beating the baseline consistently is genuinely hard."
    )
