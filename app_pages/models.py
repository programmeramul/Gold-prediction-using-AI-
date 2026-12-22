"""Page 4: AI model comparison — displays saved Phase 3 24K Ridge evaluation & diagnostics."""

import pandas as pd
import streamlit as st

from utils.ml import (
    MODEL_OPTIONS,
    build_actual_vs_predicted_figure,
    build_feature_importance_figure,
    build_model_comparison_figure,
    build_residual_figure,
)
from utils.state import (
    format_inr,
    get_cached_processed_purities,
    get_cached_saved_ridge_diagnostics,
    run_cached_training,
)
from utils.theme import render_compact_notice, render_page_header

try:
    diag = get_cached_saved_ridge_diagnostics()
except Exception as exc:
    render_page_header(
        title="Model Comparison",
        subtitle="Persisted Phase 3 evaluation diagnostics and naive baseline benchmark.",
        kicker="Machine Learning Evaluation",
    )
    st.error(str(exc), icon=":material/error:", title="Saved model artifact could not be loaded")
    st.stop()

meta = diag["metadata"]
ridge_res = diag["result"]
m = meta["metrics"]
b = meta["baseline"]

render_page_header(
    title="Model Comparison",
    subtitle="Persisted Phase 3 primary 24K evaluation (zero retraining on load). 22K and 18K scaled views share identical relative error (MAPE, R²).",
    kicker="GOLD AI TERMINAL · MODEL INTELLIGENCE",
    badges=[
        (meta["model_name"], "accent"),
        ("BELOW NAIVE BASELINE", "warn"),
    ],
)

render_compact_notice(
    f"Selection scope ({meta['selection_scope']})",
    meta["selection_note"],
)

with st.container(horizontal=True):
    st.metric(
        "Saved ML candidate",
        meta["model_name"],
        format_inr(m["cv_rmse_mean"] - b["cv_rmse"], decimals=0, signed=True),
        delta_description="CV RMSE vs. naive baseline",
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "Hold-out test RMSE",
        format_inr(m["test_rmse"], decimals=0),
        format_inr(b["test_rmse"], decimals=0),
        delta_description="naive baseline RMSE",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Hold-out test MAE",
        format_inr(m["test_mae"], decimals=0),
        f"{m['test_mape'] * 100:.2f}% MAPE",
        delta_description=f"naive: {b['test_mape'] * 100:.2f}%",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Price-level R² (caveat)",
        f"{m['test_r2']:.4f}",
        f"{m['directional_accuracy'] * 100:.1f}%",
        delta_description="direction accuracy",
        delta_color="off",
        border=True,
    )

st.caption(
    f"**Train:** feature `{meta['train_start']}` → `{meta['train_end']}` "
    f"(target end `{meta['train_target_end']}`, **{meta['train_rows']}** rows: "
    f"`{meta['train_basis_counts']}`) · "
    f"**Test:** `{meta['test_start']}` → `{meta['test_end']}` "
    f"(**{meta['test_rows']}** rows: `{meta['test_basis_counts']}`) · "
    f"**Excluded calendar-gap rows:** `{meta.get('excluded_gap_rows', 0)}`"
)

# Saved model vs naive baseline summary table
saved_table = pd.DataFrame(
    [
        {
            "Model": "Naive baseline (last price) — best overall",
            "CV RMSE (₹)": b["cv_rmse"],
            "Test MAE (₹)": b["test_mae"],
            "Test RMSE (₹)": b["test_rmse"],
            "MAPE": b["test_mape"],
            "Price R²": b["test_r2"],
        },
        {
            "Model": f"{meta['model_name']} (saved ML candidate)",
            "CV RMSE (₹)": m["cv_rmse_mean"],
            "Test MAE (₹)": m["test_mae"],
            "Test RMSE (₹)": m["test_rmse"],
            "MAPE": m["test_mape"],
            "Price R²": m["test_r2"],
        },
    ]
)

with st.card(
    "Saved model vs. naive last-price baseline",
    icon=":material/leaderboard:",
    caption="Computed on the exact same 81 chronological hold-out rows (INR per 10 g)",
):
    st.dataframe(
        saved_table,
        hide_index=True,
        column_config={
            "CV RMSE (₹)": st.column_config.NumberColumn("CV RMSE (₹)", format="₹%.0f"),
            "Test MAE (₹)": st.column_config.NumberColumn("Test MAE (₹)", format="₹%.0f"),
            "Test RMSE (₹)": st.column_config.NumberColumn("Test RMSE (₹)", format="₹%.0f"),
            "MAPE": st.column_config.NumberColumn("MAPE", format="percent"),
            "Price R²": st.column_config.NumberColumn("Price R²", format="%.4f"),
        },
        alt="Comparison between naive last-price baseline and saved 24K Ridge model",
    )

with st.card(
    "Actual vs. predicted (saved 24K Ridge)",
    icon=":material/compare:",
    caption="Zero-retraining inference of saved model on the 81 held-out test rows",
):
    fig_avp = build_actual_vs_predicted_figure(ridge_res, currency_symbol="₹")
    fig_avp.update_layout(height=350)
    st.plotly_chart(
        fig_avp,
        alt="Actual versus predicted 24K gold price for saved Ridge model on hold-out test set",
    )

c_left, c_right = st.columns(2, gap="small")
with c_left.card(
    "Feature importance (saved Ridge)",
    icon=":material/bar_chart:",
    caption="Normalized absolute standardized coefficients across the 11 lean predictors",
):
    fig_imp = build_feature_importance_figure(ridge_res)
    fig_imp.update_layout(height=310)
    st.plotly_chart(
        fig_imp,
        alt="Normalized feature importance for the saved 24K Ridge regression model",
    )

with c_right.card(
    "Prediction residuals (saved Ridge)",
    icon=":material/scatter_plot:",
    caption="Actual minus predicted price (₹/10g) across the 81 test observations",
):
    fig_res = build_residual_figure(ridge_res, currency_symbol="₹")
    fig_res.update_layout(height=310)
    st.plotly_chart(
        fig_res,
        alt="Hold-out test residuals over time for the saved 24K Ridge model",
    )

# Optional read-only in-memory comparison of all 4 Phase 3 models (does NOT overwrite saved artifact or DB)
with st.expander("Optional: compare all 4 Phase 3 models in memory (read-only)", icon=":material/science:"):
    st.caption(
        "Re-runs Phase 3's exact chronological 5-fold `TimeSeriesSplit` evaluation in memory only. "
        "Does **not** modify `models/gold_24k_best_model.joblib` or SQLite `data/gold_ai.db`."
    )
    run_cmp = st.button(
        "Run read-only 4-model comparison",
        icon=":material/play_arrow:",
        key="run_readonly_model_cmp",
    )
    if run_cmp or st.session_state.get("readonly_cmp_ready"):
        st.session_state["readonly_cmp_ready"] = True
        df24 = get_cached_processed_purities()["24K"]
        bundle = run_cached_training(df24, tuple(MODEL_OPTIONS), 20)
        fig_cmp = build_model_comparison_figure(bundle["leaderboard"], currency_symbol="₹")
        fig_cmp.update_layout(height=340)
        st.plotly_chart(
            fig_cmp,
            alt="TimeSeriesSplit CV RMSE and test RMSE comparison across all 4 ML models and naive baseline",
        )
        st.dataframe(
            bundle["leaderboard"],
            hide_index=True,
            column_config={
                "CV RMSE": st.column_config.NumberColumn("CV RMSE (₹)", format="₹%.0f"),
                "Train RMSE": st.column_config.NumberColumn("Train RMSE (₹)", format="₹%.0f"),
                "MAE ($)": st.column_config.NumberColumn("Test MAE (₹)", format="₹%.0f"),
                "RMSE ($)": st.column_config.NumberColumn("Test RMSE (₹)", format="₹%.0f"),
                "MAPE": st.column_config.NumberColumn("MAPE", format="percent"),
                "R²": st.column_config.NumberColumn("Price R²", format="%.4f"),
                "Direction accuracy": st.column_config.NumberColumn("Dir. acc.", format="percent"),
                "Overfit ratio": st.column_config.NumberColumn("Test/Train RMSE", format="%.3f"),
            },
            alt="Leaderboard comparing all 4 Phase 3 ML models against naive last-price baseline",
        )

with st.expander("Why price-level R² ≈ 0.95+ is misleading", icon=":material/menu_book:"):
    st.markdown(
        "- Because next-day price is reconstructed from today's close (`base_close × exp(predicted_return)`), "
        "even predicting **zero change** (`naive baseline`) reaches **`R² = 0.9581`**.\n"
        "- Real forecasting value requires **beating the naive baseline** on `CV RMSE` and hold-out `RMSE`. "
        "On this 401-row gap-free univariate series, **none** of the 4 ML models beat the naive baseline."
    )
