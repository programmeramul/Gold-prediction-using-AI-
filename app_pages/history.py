"""Page 6: Prediction history — inspect SQLite datasets, model runs, and stored predictions."""

import streamlit as st

from utils.data import dataframe_to_csv_bytes
from utils.db import list_datasets, list_model_runs, query_predictions
from utils.state import get_db_table_counts
from utils.theme import render_page_header

counts = get_db_table_counts()
if counts is None:
    render_page_header(
        title="Prediction History",
        subtitle="Audit log of stored forecasts, model runs, and dataset provenance in local SQLite (data/gold_ai.db).",
        kicker="SQLite Audit Log",
        badges=[("Not Initialized", "warn")],
    )
    st.warning(
        "Local SQLite database `data/gold_ai.db` was not found. Run `seed_database_from_project()` "
        "or save a forecast from **Price Prediction** to initialize it.",
        icon=":material/database:",
        title="Database not initialized",
    )
    st.stop()

render_page_header(
    title="Prediction History",
    subtitle="Read-only view of local SQLite (data/gold_ai.db). Stored predictions carry is_actual = 0 and are strictly isolated from historical_gold_prices.",
    kicker="GOLD AI TERMINAL · SQLITE AUDIT LOG",
    badges=[
        (f"{counts['predictions']:,} PREDICTIONS", "accent"),
        ("CHECK (IS_ACTUAL = 0)", "live"),
    ],
)

with st.container(horizontal=True):
    st.metric("Registered datasets", f"{counts['datasets']:,}", border=True)
    st.metric("Historical price rows", f"{counts['historical_gold_prices']:,}", border=True)
    st.metric("Stored model runs", f"{counts['model_runs']:,}", border=True)
    st.metric("Stored predictions (is_actual=0)", f"{counts['predictions']:,}", border=True)

all_preds = query_predictions()
if all_preds.empty:
    st.info("No predictions are stored in SQLite yet.", icon=":material/info:")
else:
    with st.container(border=True):
        f1, f2, f3 = st.columns(3, vertical_alignment="bottom")
        purity_choice = f1.segmented_control(
            "Filter purity",
            ["All", "24K", "22K", "18K"],
            default="All",
            required=True,
            key="hist_db_purity",
        )
        horizons = sorted(all_preds["horizon_days"].dropna().astype(int).unique().tolist())
        horizon_choice = f2.selectbox(
            "Filter horizon (days)",
            ["All"] + horizons,
            key="hist_db_horizon",
        )
        as_of_dates = sorted(all_preds["as_of_date"].dropna().astype(str).unique().tolist(), reverse=True)
        as_of_choice = f3.selectbox(
            "Filter as-of date",
            ["All"] + as_of_dates,
            key="hist_db_as_of",
        )

    filtered = query_predictions(
        purity=None if purity_choice == "All" else purity_choice,
        horizon_days=None if horizon_choice == "All" else int(horizon_choice),
        as_of_date=None if as_of_choice == "All" else as_of_choice,
    )

    with st.card(
        "Stored predictions (`predictions` table)",
        icon=":material/history:",
        caption=f"Showing {len(filtered):,} record(s) — every row is enforced non-actual by SQLite CHECK(is_actual = 0)",
    ) as card:
        card.header_extras.download_button(
            "Export CSV",
            data=dataframe_to_csv_bytes(filtered),
            file_name="sqlite_prediction_history.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        show_cols = [
            "id",
            "generated_at",
            "as_of_date",
            "forecast_date",
            "horizon_step",
            "horizon_days",
            "purity",
            "purity_method",
            "ml_predicted_inr_per_10g",
            "naive_baseline_inr_per_10g",
            "band_80_low",
            "band_80_high",
            "methodology",
            "reliability_tier",
            "model_name",
            "model_version",
            "is_actual",
        ]
        present_cols = [c for c in show_cols if c in filtered.columns]
        st.dataframe(
            filtered[present_cols],
            hide_index=True,
            height=360,
            column_config={
                "ml_predicted_inr_per_10g": st.column_config.NumberColumn("ML predicted", format="₹%.2f"),
                "naive_baseline_inr_per_10g": st.column_config.NumberColumn("Naive baseline", format="₹%.2f"),
                "band_80_low": st.column_config.NumberColumn("80% low*", format="₹%.2f"),
                "band_80_high": st.column_config.NumberColumn("80% high*", format="₹%.2f"),
                "is_actual": st.column_config.CheckboxColumn("Actual?"),
            },
            alt="Stored SQLite gold price predictions separated from actual historical observations",
        )

runs_df = list_model_runs()
with st.card(
    "Registered model runs (`model_runs` table)",
    icon=":material/model_training:",
    caption="Protected by UNIQUE (dataset_id, model_version) constraint",
):
    run_cols = [
        "id",
        "model_name",
        "model_version",
        "purity",
        "selection_scope",
        "train_start",
        "train_target_end",
        "test_start",
        "test_end",
        "cv_rmse",
        "baseline_cv_rmse",
        "test_rmse",
        "baseline_test_rmse",
        "beats_baseline_cv",
    ]
    st.dataframe(
        runs_df[[c for c in run_cols if c in runs_df.columns]],
        hide_index=True,
        column_config={
            "cv_rmse": st.column_config.NumberColumn("CV RMSE", format="₹%.0f"),
            "baseline_cv_rmse": st.column_config.NumberColumn("Baseline CV", format="₹%.0f"),
            "test_rmse": st.column_config.NumberColumn("Test RMSE", format="₹%.0f"),
            "baseline_test_rmse": st.column_config.NumberColumn("Baseline Test", format="₹%.0f"),
            "beats_baseline_cv": st.column_config.CheckboxColumn("Beats CV?"),
        },
        alt="Registered SQLite model run records and baseline comparisons",
    )

datasets_df = list_datasets()
with st.expander("Registered dataset metadata (`datasets` table)", icon=":material/dataset:"):
    st.dataframe(
        datasets_df,
        hide_index=True,
        alt="Dataset provenance records stored in SQLite",
    )
