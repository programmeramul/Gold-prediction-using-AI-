"""Main entrypoint for the Gold AI Market Intelligence & Forecasting platform."""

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
from utils.theme import (
    apply_platform_css,
    render_sidebar_brand,
    render_sidebar_section_label,
)

# Unlock full screen width and consistent expanded sidebar across all 7 pages
st.set_page_config(
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_platform_css()
init_default_state()

# Brand header at the top of the sidebar rail
with st.sidebar:
    render_sidebar_brand()

# Define 7-page sidebar navigation (reuses Phase 1-5 modules untouched)
page = st.navigation(
    {
        "Market & Analysis": [
            st.Page(
                "app_pages/overview.py",
                title="Market Overview",
                url_path="overview",
                icon=":material/monitoring:",
                default=True,
                help=(
                    "Gold Market Intelligence: headline KPIs, centerpiece price & SMA chart, "
                    "provenance breakdown, and experimental next-day AI forecast."
                ),
            ),
            st.Page(
                "app_pages/historical.py",
                title="Historical Prices",
                url_path="historical",
                icon=":material/history:",
                help=(
                    "Compare 24K primary rates with 22K and 18K purity-scaled views, "
                    "filter by date or basis (backfilled vs recorded), and export CSV."
                ),
            ),
            st.Page(
                "app_pages/eda.py",
                title="Exploratory Analysis",
                url_path="eda",
                icon=":material/analytics:",
                help=(
                    "Interactive Plotly EDA: SMAs, monthly/yearly trends, return distribution, "
                    "flagged outliers, rolling volatility, and basis comparison."
                ),
            ),
        ],
        "AI Forecasting": [
            st.Page(
                "app_pages/models.py",
                title="Model Comparison",
                url_path="models",
                icon=":material/model_training:",
                help=(
                    "Saved 24K Ridge evaluation vs naive last-price baseline and optional "
                    "read-only comparison of all 4 Phase 3 models."
                ),
            ),
            st.Page(
                "app_pages/forecast.py",
                title="Price Prediction",
                url_path="forecast",
                icon=":material/trending_up:",
                help=(
                    "Next-day and exploratory 7/30/90-day forecasts using the saved 24K Ridge "
                    "model with Gaussian-approximated residual bands and idempotent SQLite save."
                ),
            ),
            st.Page(
                "app_pages/history.py",
                title="Prediction History",
                url_path="history",
                icon=":material/database:",
                help=(
                    "Inspect stored SQLite model runs and generated predictions (is_actual=0) "
                    "strictly separated from historical market observations."
                ),
            ),
        ],
        "Reference": [
            st.Page(
                "app_pages/about.py",
                title="About Project",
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

# Shared sidebar data controls with subtle label spacing (no excessive divider clutter)
with st.sidebar:
    render_sidebar_section_label("Data Controls")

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
                "Dataset",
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
                    "Purity",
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
                        "Purity (uploaded)",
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
                    f"Uploaded: {uploaded.name} ({parsed_meta.purity_label})"
                    if parsed_meta.available_purities
                    else f"Uploaded: {uploaded.name}"
                )
                st.session_state["data_warnings"] = warnings
                st.session_state["data_is_synthetic"] = False
                st.session_state["data_is_uploaded"] = True
                st.success(
                    f"Loaded {len(parsed_df):,} rows in memory only.",
                    icon=":material/check_circle:",
                    title="Isolated upload",
                )
            except ValueError as err:
                st.error(
                    str(err),
                    icon=":material/error:",
                    title="Could not load CSV",
                )
        else:
            st.caption("Upload a CSV with `date` and price columns (min 120 rows). Session-only.")

    active_df = st.session_state["active_df"]
    active_meta = st.session_state["data_meta"]
    db_counts = get_db_table_counts()
    basis_line = ""
    if active_meta.basis_counts:
        bf = active_meta.basis_counts.get("backfilled", 0)
        rec = active_meta.basis_counts.get("recorded", 0)
        basis_line = f"<br><strong>Basis:</strong> {bf:,} backfilled · {rec:,} recorded"
    db_line = (
        f"{db_counts['historical_gold_prices']:,} hist · "
        f"{db_counts['model_runs']} run · {db_counts['predictions']} pred"
        if db_counts is not None
        else "Not initialized"
    )
    st.html(
        f"""
        <div class="gold-sidebar-meta">
          <strong>Unit:</strong> {active_meta.currency_code} {active_meta.unit_label}<br>
          <strong>Purity:</strong> {active_meta.purity_label} · {len(active_df):,} rows
          {basis_line}<br>
          <strong>SQLite:</strong> {db_line}
        </div>
        """
    )

page.run()
