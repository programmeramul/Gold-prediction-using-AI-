"""Main entrypoint for the GOLD AI Bloomberg-inspired Commodity Terminal."""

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

# Full-width dense workstation layout across all 7 pages
st.set_page_config(
    page_title="GOLD AI | Commodity Terminal",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_platform_css()
init_default_state()

# Define the 7 existing terminal pages (zero routes removed)
p_overview = st.Page(
    "app_pages/overview.py",
    title="Market Overview",
    url_path="overview",
    icon=":material/monitoring:",
    default=True,
    help="6-panel workstation: Gold Market Monitor, Price Chart, AI Forecast, Analytics, Model Intelligence, Data Provenance.",
)
p_historical = st.Page(
    "app_pages/historical.py",
    title="Historical Prices",
    url_path="historical",
    icon=":material/history:",
    help="Compare 24K primary rates with 22K and 18K purity-scaled views, filter by date/basis, export CSV.",
)
p_eda = st.Page(
    "app_pages/eda.py",
    title="Exploratory Analysis",
    url_path="eda",
    icon=":material/analytics:",
    help="Interactive Plotly EDA: SMAs, monthly/yearly trends, returns, outliers, volatility, basis comparison.",
)
p_models = st.Page(
    "app_pages/models.py",
    title="Model Comparison",
    url_path="models",
    icon=":material/model_training:",
    help="Saved 24K Ridge evaluation vs naive baseline and optional read-only 4-model comparison.",
)
p_forecast = st.Page(
    "app_pages/forecast.py",
    title="Price Prediction",
    url_path="forecast",
    icon=":material/trending_up:",
    help="Next-day and exploratory 7/30/90-day forecasts with Gaussian-approximated residual bands and SQLite save.",
)
p_history = st.Page(
    "app_pages/history.py",
    title="Prediction History",
    url_path="history",
    icon=":material/database:",
    help="Read-only inspection of stored SQLite model runs and predictions (is_actual=0).",
)
p_about = st.Page(
    "app_pages/about.py",
    title="About Project",
    url_path="about",
    icon=":material/info:",
    help="System architecture, dataset provenance, limitations, and academic disclaimer.",
)

# Plain-English command jump map (no fake Bloomberg function codes)
CMD_TARGETS = {
    "overview": p_overview,
    "market": p_overview,
    "market overview": p_overview,
    "home": p_overview,
    "terminal": p_overview,
    "historical": p_historical,
    "history price": p_historical,
    "prices": p_historical,
    "historical prices": p_historical,
    "eda": p_eda,
    "analysis": p_eda,
    "exploratory": p_eda,
    "exploratory analysis": p_eda,
    "volatility": p_eda,
    "models": p_models,
    "model": p_models,
    "model comparison": p_models,
    "compare": p_models,
    "ml": p_models,
    "ridge": p_models,
    "forecast": p_forecast,
    "predict": p_forecast,
    "prediction": p_forecast,
    "price prediction": p_forecast,
    "ai": p_forecast,
    "history": p_history,
    "db": p_history,
    "sqlite": p_history,
    "prediction history": p_history,
    "log": p_history,
    "about": p_about,
    "project": p_about,
    "about project": p_about,
    "docs": p_about,
}


def _handle_command_jump() -> None:
    raw = str(st.session_state.get("term_cmd_input", "")).strip().lower()
    st.session_state["term_cmd_input"] = ""
    if not raw:
        return
    if raw in CMD_TARGETS:
        st.session_state["_term_pending_page"] = CMD_TARGETS[raw]
        st.session_state["_term_cmd_error"] = ""
        return
    for kw, target in CMD_TARGETS.items():
        if raw in kw or kw in raw:
            st.session_state["_term_pending_page"] = target
            st.session_state["_term_cmd_error"] = ""
            return
    st.session_state["_term_cmd_error"] = f"Unknown view: '{raw}'"


with st.sidebar:
    render_sidebar_brand()
    st.text_input(
        "Quick Jump",
        placeholder="Jump: forecast, eda, models…",
        key="term_cmd_input",
        on_change=_handle_command_jump,
        label_visibility="collapsed",
        help="Type a section name (overview, historical, eda, models, forecast, history, about) and press Enter.",
    )
    if st.session_state.get("_term_cmd_error"):
        st.caption(f":orange[{st.session_state['_term_cmd_error']}]")

pending_page = st.session_state.pop("_term_pending_page", None)
if pending_page is not None:
    st.switch_page(pending_page)

page = st.navigation(
    {
        "MARKET & DATA": [p_overview, p_historical, p_eda],
        "AI & MODELS": [p_models, p_forecast, p_history],
        "SYSTEM": [p_about],
    },
    position="sidebar",
)

# Compact sidebar data controls
with st.sidebar:
    render_sidebar_section_label("DATA FEED")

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
                    f"Loaded {len(parsed_df):,} rows (in-memory only).",
                    icon=":material/check_circle:",
                )
            except ValueError as err:
                st.error(str(err), icon=":material/error:")
        else:
            st.caption("Upload a CSV with `date` and price columns (min 120 rows).")

    active_df = st.session_state["active_df"]
    active_meta = st.session_state["data_meta"]
    db_counts = get_db_table_counts()
    basis_line = ""
    if active_meta.basis_counts:
        bf = active_meta.basis_counts.get("backfilled", 0)
        rec = active_meta.basis_counts.get("recorded", 0)
        basis_line = f"<br><strong>BASIS:</strong> {bf:,} BF · {rec:,} REC"
    db_line = (
        f"{db_counts['historical_gold_prices']:,}H / {db_counts['model_runs']}R / {db_counts['predictions']}P"
        if db_counts is not None
        else "UNINIT"
    )
    st.html(
        f"""
        <div class="term-rail-meta">
          <strong>UNIT:</strong> {active_meta.currency_code} {active_meta.unit_label}<br>
          <strong>ROWS:</strong> {len(active_df):,} ({active_meta.purity_label})
          {basis_line}<br>
          <strong>SQLITE:</strong> {db_line}
        </div>
        """
    )

page.run()
