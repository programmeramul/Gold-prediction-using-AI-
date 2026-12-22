"""Page 2: Historical gold prices — 24K primary and 22K/18K purity-scaled views."""

import pandas as pd
import streamlit as st

from utils.data import dataframe_to_csv_bytes
from utils.eda import build_purity_comparison_plotly_figure
from utils.state import (
    column_price_format,
    format_price,
    get_active_dataset,
    get_cached_processed_purities,
)
from utils.theme import render_compact_notice, render_page_header

df, source_label, warnings, meta = get_active_dataset()
is_uploaded = bool(st.session_state.get("data_is_uploaded", False))

badges: list[tuple[str, str]] = [
    (meta.purity_label, "accent"),
    (f"{len(df):,} rows", "default"),
]
if is_uploaded:
    badges.append(("Upload Session (Isolated)", "warn"))
else:
    badges.append(("Actual / Reference Only", "live"))

render_page_header(
    title="Historical Prices",
    subtitle=f"Verified historical actual and reference series from {source_label} — zero predicted values.",
    kicker="GOLD AI TERMINAL · MARKET DATA",
    badges=badges,
)

if is_uploaded:
    st.info(
        "Showing your uploaded CSV strictly in memory. Original project datasets and SQLite are untouched.",
        icon=":material/upload_file:",
        title="Isolated upload session",
    )

for msg in warnings:
    st.warning(msg, icon=":material/warning:")

if meta.missing_dates:
    render_compact_notice(
        "Upstream calendar gap",
        f"Missing date(s) preserved unpopulated (zero fabrication): {', '.join(meta.missing_dates)}.",
    )

# Multi-purity comparison uses standardized Phase 1 Bhavflow CSVs when not viewing an uploaded CSV
if not is_uploaded and "bhavflow" in meta.filename.lower():
    purities = get_cached_processed_purities()
    with st.card(
        "24K vs. 22K vs. 18K comparison (INR per 10 g)",
        icon=":material/compare_arrows:",
        caption="24K is the primary reference series; 22K (22/24) and 18K (18/24) are purity-scaled views (not independent retail quotes)",
    ):
        fig_pur = build_purity_comparison_plotly_figure(purities, currency_symbol="₹")
        fig_pur.update_layout(height=360)
        st.plotly_chart(
            fig_pur,
            alt="Historical INR per 10g overlay comparing 24K primary gold with 22K and 18K scaled views",
        )

# Interactive date and basis filters
min_dt = pd.Timestamp(df["date"].min()).date()
max_dt = pd.Timestamp(df["date"].max()).date()

with st.container(border=True):
    f1, f2, f3 = st.columns([2, 1.4, 1], vertical_alignment="bottom")
    date_range = f1.date_input(
        "Date range",
        value=(min_dt, max_dt),
        min_value=min_dt,
        max_value=max_dt,
        key="hist_date_range",
    )
    basis_options = ["All"]
    if "basis" in df.columns:
        basis_options.extend(sorted(df["basis"].dropna().unique().tolist()))
    basis_choice = f2.segmented_control(
        "Data basis filter",
        basis_options,
        default="All",
        required=True,
        key="hist_basis_filter",
    )
    sort_order = f3.segmented_control(
        "Table order",
        ["Newest", "Oldest"],
        default="Newest",
        required=True,
        key="hist_sort_order",
    )

filtered = df.copy()
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = date_range
    filtered = filtered[
        (filtered["date"].dt.date >= start_d) & (filtered["date"].dt.date <= end_d)
    ]
if basis_choice != "All" and "basis" in filtered.columns:
    filtered = filtered[filtered["basis"] == basis_choice]

if filtered.empty:
    st.warning("No historical records match the selected filters.", icon=":material/filter_alt_off:")
    st.stop()

with st.container(horizontal=True):
    st.metric("Filtered rows", f"{len(filtered):,}", border=True)
    st.metric("Minimum price", format_price(float(filtered["close"].min()), meta), border=True)
    st.metric("Median price", format_price(float(filtered["close"].median()), meta), border=True)
    st.metric("Maximum price", format_price(float(filtered["close"].max()), meta), border=True)

display_df = filtered.sort_values("date", ascending=(sort_order == "Oldest")).copy()
if "purity" not in display_df.columns:
    display_df["purity"] = meta.purity_label
if meta.available_purities and meta.purity_label in ("22K", "18K"):
    display_df["view_type"] = "Scaled view (derived from 24K)"
elif meta.available_purities:
    display_df["view_type"] = "Primary series"

col_fmt = column_price_format(meta)
column_config: dict = {
    "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
    "close": st.column_config.NumberColumn(f"Price ({meta.currency_symbol} {meta.unit_label})", format=col_fmt),
    "open": st.column_config.NumberColumn("Open", format=col_fmt),
    "high": st.column_config.NumberColumn("High", format=col_fmt),
    "low": st.column_config.NumberColumn("Low", format=col_fmt),
    "volume": st.column_config.NumberColumn("Volume", format="%d"),
    "basis": st.column_config.TextColumn("Basis"),
    "purity": st.column_config.TextColumn("Purity"),
    "view_type": st.column_config.TextColumn("View type"),
}
for col in display_df.columns:
    if col.startswith("gold") and col not in column_config:
        column_config[col] = st.column_config.NumberColumn(col, format="₹%.0f")
    elif "silver" in col.lower() and col not in column_config:
        column_config[col] = st.column_config.NumberColumn(col, format="₹%.0f")

with st.card(
    "Historical records table",
    icon=":material/table_rows:",
    caption=f"Displaying {len(display_df):,} observations ({meta.currency_code} {meta.unit_label})",
) as card:
    card.header_extras.download_button(
        "Export CSV",
        data=dataframe_to_csv_bytes(display_df),
        file_name=f"historical_gold_{meta.purity_label.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    st.dataframe(
        display_df,
        hide_index=True,
        height=400,
        column_config=column_config,
        alt=f"Filtered historical gold prices for {meta.purity_label}",
    )
