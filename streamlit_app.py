"""Main entrypoint for the Gold Price Prediction AI dashboard."""

import streamlit as st

from utils.data import dataframe_to_csv_bytes
from utils.state import (
    get_cached_sample_data,
    get_local_entries,
    init_default_state,
    load_local_entry_bytes,
    parse_cached_dataset,
)

init_default_state()

# Shared data source controls in sidebar so every page stays synchronized
with st.sidebar:
    st.markdown("### :material/diamond: Gold AI studio")
    st.caption("Historical analysis, scikit-learn model comparison, and multi-day forecasting.")
    st.divider()

    source_mode = st.segmented_control(
        "Data source",
        ["Local dataset", "Upload CSV"],
        default=st.session_state.get("data_source_mode_default", "Local dataset"),
        required=True,
        key="data_source_mode",
    )

    if source_mode == "Local dataset":
        entries = get_local_entries()
        if entries:
            entry_map = {entry.dataset_id: entry for entry in entries}
            default_id = st.session_state.get("selected_local_id", entries[0].dataset_id)
            if default_id not in entry_map:
                default_id = entries[0].dataset_id
            chosen_id = st.selectbox(
                "Dataset file",
                list(entry_map.keys()),
                index=list(entry_map.keys()).index(default_id),
                format_func=lambda key: entry_map[key].label,
                key="selected_local_id",
            )
            chosen_entry = entry_map[chosen_id]
            raw_bytes = load_local_entry_bytes(chosen_entry)
            # Probe available purities cleanly before selecting
            _, probe_meta, _ = parse_cached_dataset(
                raw_bytes,
                filename=chosen_entry.dataset_id,
                purity=st.session_state.get("selected_purity"),
                is_synthetic=chosen_entry.is_synthetic,
            )
            chosen_purity: str | None = None
            if probe_meta.available_purities:
                if st.session_state.get("selected_purity") not in probe_meta.available_purities:
                    st.session_state["selected_purity"] = probe_meta.available_purities[0]
                chosen_purity = st.segmented_control(
                    "Gold purity",
                    list(probe_meta.available_purities),
                    required=True,
                    key="selected_purity",
                )
            parsed_df, parsed_meta, warnings = parse_cached_dataset(
                raw_bytes,
                filename=chosen_entry.dataset_id,
                purity=chosen_purity,
                is_synthetic=chosen_entry.is_synthetic,
            )
            st.session_state["active_df"] = parsed_df
            st.session_state["data_meta"] = parsed_meta
            st.session_state["data_source_label"] = (
                f"{parsed_meta.filename} ({parsed_meta.purity_label})"
                if parsed_meta.available_purities
                else parsed_meta.filename
            )
            st.session_state["data_warnings"] = warnings
            st.session_state["data_is_synthetic"] = parsed_meta.is_synthetic

            if parsed_meta.is_synthetic:
                st.info(
                    "Using deterministic USD/oz demo data for testing.",
                    icon=":material/info:",
                    title="Demo dataset active",
                )
            elif parsed_meta.basis_counts:
                bf = parsed_meta.basis_counts.get("backfilled", 0)
                rec = parsed_meta.basis_counts.get("recorded", 0)
                st.info(
                    f"{bf:,} backfilled (reconstructed reference) · {rec:,} recorded (live-captured).",
                    icon=":material/info:",
                    title="Data provenance",
                )
            st.download_button(
                "Download active series CSV",
                data=dataframe_to_csv_bytes(parsed_df),
                file_name=f"gold_{parsed_meta.purity_label.lower().replace(' ', '_')}.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        else:
            df_s, meta_s = get_cached_sample_data()
            st.session_state["active_df"] = df_s
            st.session_state["data_meta"] = meta_s
            st.session_state["data_source_label"] = "Synthetic sample (2019–2026)"
            st.session_state["data_warnings"] = []
            st.session_state["data_is_synthetic"] = True
    else:
        uploaded = st.file_uploader(
            "Gold price CSV file",
            type=["csv"],
            help="Requires a date column and a price column (e.g. 'close', 'price', 'gold24_inr_per_10g').",
            key="gold_csv_uploader",
        )
        if uploaded is not None:
            try:
                parsed_df, parsed_meta, warnings = parse_cached_dataset(
                    uploaded.getvalue(),
                    filename=uploaded.name,
                    purity=st.session_state.get("upload_purity"),
                )
                if parsed_meta.available_purities:
                    chosen_up = st.segmented_control(
                        "Gold purity (uploaded)",
                        list(parsed_meta.available_purities),
                        default=parsed_meta.purity_label,
                        required=True,
                        key="upload_purity",
                    )
                    parsed_df, parsed_meta, warnings = parse_cached_dataset(
                        uploaded.getvalue(),
                        filename=uploaded.name,
                        purity=chosen_up,
                    )
                st.session_state["active_df"] = parsed_df
                st.session_state["data_meta"] = parsed_meta
                st.session_state["data_source_label"] = (
                    f"Uploaded: {uploaded.name} ({parsed_meta.purity_label})"
                    if parsed_meta.available_purities
                    else f"Uploaded: {uploaded.name}"
                )
                st.session_state["data_warnings"] = warnings
                st.session_state["data_is_synthetic"] = False
                st.success(
                    f"Loaded {len(parsed_df):,} daily rows.",
                    icon=":material/check_circle:",
                    title="CSV validated",
                )
            except ValueError as err:
                st.error(
                    str(err),
                    icon=":material/error:",
                    title="Could not load CSV",
                )
        else:
            st.caption(
                "Upload a CSV with at least 120 rows containing `date` and price columns. "
                "Keeping the previous dataset active until a valid file is uploaded."
            )

    active_df = st.session_state["active_df"]
    active_meta = st.session_state["data_meta"]
    st.divider()
    st.caption(
        f"**Currency / unit:** {active_meta.currency_code} {active_meta.unit_label}  \n"
        f"**Purity:** {active_meta.purity_label}  \n"
        f"**Active rows:** {len(active_df):,}  \n"
        f"**Range:** {active_df['date'].iloc[0].strftime('%Y-%m-%d')} → "
        f"{active_df['date'].iloc[-1].strftime('%Y-%m-%d')}"
    )

page = st.navigation(
    [
        st.Page(
            "app_pages/overview.py",
            title="Market overview",
            icon=":material/monitoring:",
            help=(
                "Explore historical gold prices, moving averages, volatility, drawdowns, "
                "and raw records for the active dataset."
            ),
        ),
        st.Page(
            "app_pages/models.py",
            title="Model comparison",
            icon=":material/model_training:",
            help=(
                "Train and compare scikit-learn regressors using a chronological train/test "
                "split, error metrics, directional accuracy, and feature importance."
            ),
        ),
        st.Page(
            "app_pages/forecast.py",
            title="Price forecast",
            icon=":material/trending_up:",
            help=(
                "Generate recursive multi-day gold price forecasts with empirical 80% and "
                "95% uncertainty bands, what-if drift adjustments, and CSV export."
            ),
        ),
    ],
    position="top",
)

st.title(page.title, icon=page.icon, anchor=False)
page.run()
