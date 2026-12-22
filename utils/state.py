"""Cached data, metadata formatting, and model helpers shared across pages."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from utils.data import (
    DatasetMetadata,
    LocalDatasetEntry,
    discover_local_datasets,
    generate_sample_data,
    load_gold_dataset,
    read_local_dataset_bytes,
)
from utils.ml import MODEL_OPTIONS, train_and_evaluate


@st.cache_data(show_spinner="Generating sample gold price history...")
def get_cached_sample_data(seed: int = 42) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Return the deterministic synthetic sample gold dataset and metadata."""
    df = generate_sample_data(seed=seed)
    meta = DatasetMetadata(
        filename="sample_gold_prices.csv",
        currency_code="USD",
        currency_symbol="$",
        unit_label="per troy oz",
        purity_label="Unspecified purity",
        available_purities=(),
        selected_column="close",
        is_synthetic=True,
        is_seven_day=False,
        source_note="Synthetic demo dataset (USD/oz) generated for testing and learning.",
        decimals=2,
    )
    return df, meta


@st.cache_data(show_spinner="Loading dataset...")
def parse_cached_dataset(
    file_bytes: bytes,
    filename: str,
    purity: str | None = None,
    is_synthetic: bool = False,
) -> tuple[pd.DataFrame, DatasetMetadata, list[str]]:
    """Parse and validate a CSV dataset once per unique bytes + purity selection."""
    return load_gold_dataset(
        file_bytes,
        filename=filename,
        purity=purity,
        is_synthetic=is_synthetic,
    )


def get_local_entries() -> list[LocalDatasetEntry]:
    """Return discovered local CSV and ZIP daily datasets."""
    return discover_local_datasets()


def load_local_entry_bytes(entry: LocalDatasetEntry) -> bytes:
    """Read raw CSV bytes from a discovered local dataset entry."""
    return read_local_dataset_bytes(entry)


@st.cache_data(show_spinner="Training and evaluating models...")
def run_cached_training(
    df: pd.DataFrame,
    selected_models: tuple[str, ...],
    test_size_pct: int,
    ridge_alpha: float,
    n_estimators: int,
    max_depth: int,
    gb_max_depth: int,
    learning_rate: float,
) -> dict[str, Any]:
    """Train and evaluate the selected scikit-learn models on the active dataset."""
    params = {
        "ridge_alpha": ridge_alpha,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "gb_max_depth": gb_max_depth,
        "learning_rate": learning_rate,
    }
    return train_and_evaluate(
        df=df,
        selected_models=list(selected_models),
        test_size_pct=test_size_pct,
        model_params=params,
    )


def format_price(value: float, meta: DatasetMetadata, signed: bool = False) -> str:
    """Format a price scalar using the active dataset's verified currency and precision."""
    sign = "+" if signed and value >= 0 else ("-" if value < 0 else "")
    abs_val = abs(value)
    if meta.decimals == 0:
        return f"{sign}{meta.currency_symbol}{abs_val:,.0f}"
    return f"{sign}{meta.currency_symbol}{abs_val:,.2f}"


def echarts_price_format(meta: DatasetMetadata) -> str:
    """Return a JSON-safe Streamlit ECharts number format string matching currency."""
    if meta.currency_code == "USD":
        return "dollar"
    return f"{meta.currency_symbol}%.0f" if meta.decimals == 0 else f"{meta.currency_symbol}%.2f"


def column_price_format(meta: DatasetMetadata) -> str:
    """Return a Streamlit NumberColumn format string matching currency."""
    if meta.currency_code == "INR":
        return f"₹%.{meta.decimals}f"
    return f"$%.{meta.decimals}f"


def get_active_dataset() -> tuple[pd.DataFrame, str, list[str], DatasetMetadata]:
    """Retrieve the active DataFrame, display label, warnings, and metadata."""
    return (
        st.session_state["active_df"],
        st.session_state["data_source_label"],
        st.session_state["data_warnings"],
        st.session_state["data_meta"],
    )


def init_default_state() -> None:
    """Initialize shared session state keys once per session, preferring real local data."""
    if "active_df" not in st.session_state:
        entries = get_local_entries()
        if entries:
            first = entries[0]
            try:
                raw_bytes = load_local_entry_bytes(first)
                df, meta, warnings = parse_cached_dataset(
                    raw_bytes,
                    filename=first.dataset_id,
                    purity="24K",
                    is_synthetic=first.is_synthetic,
                )
                st.session_state["active_df"] = df
                st.session_state["data_meta"] = meta
                st.session_state["data_source_label"] = f"{meta.filename} ({meta.purity_label})"
                st.session_state["data_warnings"] = warnings
                st.session_state["data_is_synthetic"] = meta.is_synthetic
                st.session_state["selected_local_id"] = first.dataset_id
                st.session_state["selected_purity"] = meta.purity_label
            except Exception:
                df, meta = get_cached_sample_data()
                st.session_state["active_df"] = df
                st.session_state["data_meta"] = meta
                st.session_state["data_source_label"] = "Synthetic sample (2019–2026)"
                st.session_state["data_warnings"] = []
                st.session_state["data_is_synthetic"] = True
        else:
            df, meta = get_cached_sample_data()
            st.session_state["active_df"] = df
            st.session_state["data_meta"] = meta
            st.session_state["data_source_label"] = "Synthetic sample (2019–2026)"
            st.session_state["data_warnings"] = []
            st.session_state["data_is_synthetic"] = True

    if "selected_models" not in st.session_state:
        st.session_state["selected_models"] = list(MODEL_OPTIONS[:3])
    if "test_size_pct" not in st.session_state:
        st.session_state["test_size_pct"] = 20
    if "ridge_alpha" not in st.session_state:
        st.session_state["ridge_alpha"] = 10.0
    if "n_estimators" not in st.session_state:
        st.session_state["n_estimators"] = 200
    if "max_depth" not in st.session_state:
        st.session_state["max_depth"] = 8
    if "gb_max_depth" not in st.session_state:
        st.session_state["gb_max_depth"] = 3
    if "learning_rate" not in st.session_state:
        st.session_state["learning_rate"] = 0.05
