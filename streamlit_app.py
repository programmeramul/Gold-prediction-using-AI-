"""Main entrypoint for the 7-page Indian Gold Price Forecasting AI dashboard."""

import streamlit as st

from utils.data import dataframe_to_csv_bytes
from utils.state import (
    get_cached_sample_data,
    get_db_table_counts,
    get_local_entries,
    init_default_state,
    load_local_entry_bytes,
    parse_cached_dataset,
)

init_default_state()

# Define 7-page sidebar navigation (reuses Phase 1-5 modules without modifying originals)
page = st.navigation(
    {
        "Market & analysis": [
            st.Page(
                "app_pages/overview.py",
                title="Market overview",
                url_path="overview",
                icon=":material/monitoring:",
                default=True,
                help=(
                    "Headline KPIs for 24K/22K/18K gold in INR per 10 g, price trend, "
                    "provenance breakdown, and latest saved next-day ML vs baseline preview."
                ),
            ),
            st.Page(
                "app_pages/historical.py",
                title="Historical prices",
                url_path="historical",
                icon=":material/history:",
                help=(
                    "Compare 24K primary rates with 22K and 18K purity-scaled views, "
                    "filter by date or basis (backfilled vs recorded), and export CSV."
                ),
            ),
            st.Page(
                "app_pages/eda.py",
                title="Exploratory analysis",
                url_path="eda",
                icon=":material/analytics:",
                help=(
                    "Interactive Plotly EDA: SMAs, monthly/yearly trends with partial flags, "
                    "return distribution, flagged outliers, volatility, and basis comparison."
                ),
            ),
        ],
        "AI forecasting & data": [
            st.Page(
                "app_pages/models.py",
                title="Model comparison",
                url_path="models",
                icon=":material/model_training:",
                help=(
                    "Evaluate the persisted 24K Ridge model against the naive last-price "
                    "baseline and run optional read-only comparison of all 4 Phase 3 models."
                ),
            ),
            st.Page(
                "app_pages/forecast.py",
                title="Price prediction",
                url_path="forecast",
                icon=":material/trending_up:",
                help=(
                    "Next-day and exploratory 7/30/90-day forecasts using the saved 24K Ridge "
                    "model with Gaussian-approximated residual bands and optional SQLite save."
                ),
            ),
            st.Page(
                "app_pages/history.py",
                title="Prediction history",
                url_path="history",
                icon=":material/database:",
                help=(
                    "Inspect stored SQLite model runs and generated predictions (is_actual=0) "
                    "strictly separated from historical market observations."
                ),
            ),
        ],
        "Documentation": [
            st.Page(
                "app_pages/about.py",
                title="About project",
                url_path="about",
                icon=":material/info:",
                help=(
                    "Academic overview, system architecture diagram, dataset provenance, "
                    "methodology limitations, and disclaimer."
                ),
            ),
        ],
    },
    position="sidebar",
)

# Shared sidebar data controls (kept strictly isolated from SQLite and original files)
with st.sidebar:
    st.divider()
    st.markdown("#### :material/dataset: Data source")

    source_mode = st.segmented_control(
        "Data source",
        ["Local dataset", "Upload CSV"],
        default="Local dataset",
        required=True,
        key="data_source_mode",
        label_visibility="collapsed",
    )

    if source_mode == "Local dataset":
        entries = get_local_entries()
        if entries:
            entry_map = {entry.dataset_id: entry for entry in entries}
            if st.session_state.get("selected_local_id") not in entry_map:
                st.session_state["selected_local_id"] = entries[0].dataset_id
            chosen_id = st.selectbox(
                "Dataset file",
                list(entry_map.keys()),
                format_func=lambda key: entry_map[key].label,
                key="selected_local_id",
            )
            chosen_entry = entry_map[chosen_id]
            raw_bytes = load_local_entry_bytes(chosen_entry)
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
            st.session_state["data_is_uploaded"] = False

            st.download_button(
                "Export active CSV",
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
            st.session_state["data_is_uploaded"] = False
    else:
        uploaded = st.file_uploader(
            "Upload CSV (session only)",
            type=["csv"],
            help=(
                "Kept strictly in memory for this session. Uploaded files never modify "
                "original datasets or SQLite data/gold_ai.db."
            ),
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
                    if st.session_state.get("upload_purity") not in parsed_meta.available_purities:
                        st.session_state["upload_purity"] = parsed_meta.available_purities[0]
                    chosen_up = st.segmented_control(
                        "Gold purity (uploaded)",
                        list(parsed_meta.available_purities),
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
                    f"Uploaded (isolated): {uploaded.name} ({parsed_meta.purity_label})"
                    if parsed_meta.available_purities
                    else f"Uploaded (isolated): {uploaded.name}"
                )
                st.session_state["data_warnings"] = warnings
                st.session_state["data_is_synthetic"] = False
                st.session_state["data_is_uploaded"] = True
                st.success(
                    f"Loaded {len(parsed_df):,} rows in memory only (isolated from SQLite).",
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
                "Upload a CSV with `date` and price columns (min 120 rows). "
                "Uploads stay isolated in memory and never alter SQLite or original files."
            )

    active_df = st.session_state["active_df"]
    active_meta = st.session_state["data_meta"]
    db_counts = get_db_table_counts()
    st.divider()
    st.caption(
        f"**Active:** {active_meta.currency_code} {active_meta.unit_label} · "
        f"{active_meta.purity_label} · {len(active_df):,} rows"
    )
    if active_meta.basis_counts:
        bf = active_meta.basis_counts.get("backfilled", 0)
        rec = active_meta.basis_counts.get("recorded", 0)
        st.caption(f"**Provenance:** {bf:,} backfilled · {rec:,} recorded")
    if db_counts is not None:
        st.caption(
            f"**SQLite DB:** {db_counts['historical_gold_prices']:,} hist · "
            f"{db_counts['model_runs']} run · {db_counts['predictions']} pred"
        )
    else:
        st.caption("**SQLite DB:** Not initialized yet")

st.title(page.title, icon=page.icon, anchor=False)
page.run()
