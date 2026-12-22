"""Cached data, predictor, SQLite, and formatting helpers shared across all 7 pages."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from utils.data import (
    DATA_DIR,
    PROJECT_ROOT,
    DatasetMetadata,
    LocalDatasetEntry,
    discover_local_datasets,
    generate_sample_data,
    load_gold_dataset,
    read_local_dataset_bytes,
)
from utils.db import DEFAULT_DB_PATH
from utils.eda import load_processed_purity_series, prepare_eda_frame
from utils.ml import (
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    MODEL_OPTIONS,
    TrainedModelResult,
    build_supervised_dataset,
    train_and_evaluate,
)
from utils.predictor import (
    DEFAULT_META_PATH,
    DEFAULT_MODEL_PATH,
    LoadedPredictorArtifact,
    load_validated_predictor,
)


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


@st.cache_resource(show_spinner=False)
def get_cached_predictor(
    model_path: str = str(DEFAULT_MODEL_PATH),
    meta_path: str = str(DEFAULT_META_PATH),
) -> LoadedPredictorArtifact:
    """Load the persisted Phase 3 24K Ridge estimator and metadata once."""
    return load_validated_predictor(Path(model_path), Path(meta_path))


@st.cache_data(show_spinner="Loading standardized Indian gold series...")
def get_cached_processed_purities() -> dict[str, pd.DataFrame]:
    """Load all three Phase 1 standardized INR/10g purity series prepared for EDA."""
    return {
        purity: prepare_eda_frame(load_processed_purity_series(purity))
        for purity in ("24K", "22K", "18K")
    }


@st.cache_data(show_spinner="Loading dataset manifest...")
def get_cached_manifest() -> dict[str, Any]:
    """Read Phase 1 dataset_manifest.json if present."""
    manifest_path = DATA_DIR / "processed" / "dataset_manifest.json"
    if not manifest_path.is_file():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Computing diagnostics from saved 24K Ridge model...")
def get_cached_saved_ridge_diagnostics() -> dict[str, Any]:
    """Evaluate the saved 24K Ridge artifact on the exact 81 hold-out rows (zero retraining)."""
    artifact = load_validated_predictor()
    meta = artifact.metadata
    df24 = load_processed_purity_series("24K")
    supervised = build_supervised_dataset(df24, exclude_gap_transitions=True)

    train_rows = int(meta["train_rows"])
    test_df = supervised.iloc[train_rows:].copy().reset_index(drop=True)
    x_test = test_df[FEATURE_COLUMNS]
    y_test_ret = test_df["target_log_ret"].to_numpy(dtype=float)
    base_close = test_df["close"].to_numpy(dtype=float)
    actual_close = test_df["next_close"].to_numpy(dtype=float)

    pred_ret = np.clip(np.asarray(artifact.estimator.predict(x_test), dtype=float), -0.10, 0.10)
    pred_close = base_close * np.exp(pred_ret)

    pred_df = pd.DataFrame(
        {
            "date": pd.to_datetime(test_df["next_date"]).values,
            "actual": np.round(actual_close, 2),
            "predicted": np.round(pred_close, 2),
            "naive_baseline": np.round(base_close, 2),
            "error": np.round(actual_close - pred_close, 2),
            "abs_pct_error": np.abs((actual_close - pred_close) / actual_close),
            "basis": test_df["next_basis"].values if "next_basis" in test_df.columns else "unspecified",
        }
    )

    model_step = artifact.estimator.named_steps["model"]
    raw_coef = np.abs(np.asarray(model_step.coef_, dtype=float))
    total = float(raw_coef.sum())
    imp_df = (
        pd.DataFrame(
            {
                "feature": [FEATURE_LABELS[c] for c in FEATURE_COLUMNS],
                "feature_key": FEATURE_COLUMNS,
                "importance": raw_coef / total if total > 0 else raw_coef,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    metrics = meta["metrics"]
    result = TrainedModelResult(
        name=str(meta["model_name"]),
        estimator=artifact.estimator,
        mae=float(mean_absolute_error(actual_close, pred_close)),
        rmse=float(np.sqrt(mean_squared_error(actual_close, pred_close))),
        mape=float(np.mean(np.abs((actual_close - pred_close) / actual_close))),
        r2=float(r2_score(actual_close, pred_close)),
        directional_accuracy=float(np.mean(np.sign(pred_ret) == np.sign(y_test_ret))),
        residual_log_std=float(metrics["residual_log_std"]),
        predictions=pred_df,
        feature_importance=imp_df,
        train_mae=float(metrics.get("train_mae", 0.0)),
        train_rmse=float(metrics.get("train_rmse", 0.0)),
        train_r2=float(metrics.get("train_r2", 0.0)),
        cv_mae_mean=float(metrics.get("cv_mae_mean", 0.0)),
        cv_rmse_mean=float(metrics.get("cv_rmse_mean", 0.0)),
        cv_rmse_std=float(metrics.get("cv_rmse_std", 0.0)),
        overfit_ratio=float(metrics.get("overfit_ratio", 1.0)),
    )
    return {
        "metadata": meta,
        "result": result,
        "test_rows": len(test_df),
        "train_rows": train_rows,
    }


@st.cache_data(show_spinner="Running in-memory comparison of all 4 Phase 3 models...")
def run_cached_training(
    df: pd.DataFrame,
    selected_models: tuple[str, ...],
    test_size_pct: int,
    ridge_alpha: float = 50.0,
    n_estimators: int = 150,
    max_depth: int = 4,
    gb_max_depth: int = 2,
    learning_rate: float = 0.03,
) -> dict[str, Any]:
    """Run read-only in-memory comparison without modifying saved models or SQLite."""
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


def get_db_table_counts(db_path: Path = DEFAULT_DB_PATH) -> dict[str, int] | None:
    """Return read-only row counts for SQLite tables, or None if DB file does not exist."""
    if not Path(db_path).is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
        try:
            return {
                t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
                for t in ("datasets", "historical_gold_prices", "model_runs", "predictions")
            }
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def get_latest_registered_model_run_id(db_path: Path = DEFAULT_DB_PATH) -> int | None:
    """Look up the latest model_runs.id read-only without mutating SQLite."""
    if not Path(db_path).is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT id FROM model_runs ORDER BY id DESC LIMIT 1").fetchone()
            return int(row[0]) if row is not None else None
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def format_price(value: float, meta: DatasetMetadata, signed: bool = False) -> str:
    """Format a price scalar using the active dataset's verified currency and precision."""
    sign = "+" if signed and value >= 0 else ("-" if value < 0 else "")
    abs_val = abs(value)
    if meta.decimals == 0:
        return f"{sign}{meta.currency_symbol}{abs_val:,.0f}"
    return f"{sign}{meta.currency_symbol}{abs_val:,.2f}"


def format_inr(value: float, decimals: int = 2, signed: bool = False) -> str:
    """Format an INR per 10g scalar consistently."""
    sign = "+" if signed and value >= 0 else ("-" if value < 0 else "")
    return f"{sign}₹{abs(value):,.{decimals}f}"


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
    """Initialize shared session state keys once per session, preferring primary 24K dataset."""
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
                st.session_state["data_is_uploaded"] = False
                st.session_state["selected_local_id"] = first.dataset_id
                st.session_state["selected_purity"] = meta.purity_label
            except Exception:
                df, meta = get_cached_sample_data()
                st.session_state["active_df"] = df
                st.session_state["data_meta"] = meta
                st.session_state["data_source_label"] = "Synthetic sample (2019–2026)"
                st.session_state["data_warnings"] = []
                st.session_state["data_is_synthetic"] = True
                st.session_state["data_is_uploaded"] = False
        else:
            df, meta = get_cached_sample_data()
            st.session_state["active_df"] = df
            st.session_state["data_meta"] = meta
            st.session_state["data_source_label"] = "Synthetic sample (2019–2026)"
            st.session_state["data_warnings"] = []
            st.session_state["data_is_synthetic"] = True
            st.session_state["data_is_uploaded"] = False

    if "data_is_uploaded" not in st.session_state:
        st.session_state["data_is_uploaded"] = False
    if "selected_models" not in st.session_state:
        st.session_state["selected_models"] = list(MODEL_OPTIONS)
    if "test_size_pct" not in st.session_state:
        st.session_state["test_size_pct"] = 20
