"""SQLite database integration using Python's built-in sqlite3 module.

Stores dataset metadata, historical gold price observations (actual/backfilled),
model run records, and generated predictions in separate normalized tables with
parameterized SQL queries and safe transaction handling.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from utils.data import DATA_DIR, PROJECT_ROOT
from utils.predictor import NextDayPrediction

DEFAULT_DB_PATH = DATA_DIR / "gold_ai.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class DatabaseError(RuntimeError):
    """Raised when SQLite connection, initialization, or query execution fails."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connect_db(db_path: Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a foreign-key-enabled SQLite connection with atomic commit/rollback."""
    path = Path(db_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
    except (OSError, sqlite3.Error) as exc:
        raise DatabaseError(f"Failed to connect to SQLite database at {path}: {exc}") from exc

    try:
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        raise DatabaseError(f"SQLite transaction failed: {exc}") from exc
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DEFAULT_DB_PATH, schema_path: Path = SCHEMA_PATH) -> Path:
    """Create the SQLite database file (if missing) and apply schema idempotently."""
    schema_file = Path(schema_path)
    if not schema_file.is_file():
        raise FileNotFoundError(f"SQL schema file not found: {schema_file}")

    schema_sql = schema_file.read_text(encoding="utf-8")
    with connect_db(db_path) as conn:
        conn.executescript(schema_sql)
    return Path(db_path)


def upsert_dataset(
    dataset_name: str,
    source_file: str,
    row_count: int,
    sha256: str | None = None,
    currency: str = "INR",
    unit: str = "per 10g",
    primary_purity: str = "24K",
    date_start: str | None = None,
    date_end: str | None = None,
    backfilled_rows: int = 0,
    recorded_rows: int = 0,
    missing_dates: list[str] | None = None,
    notes: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Insert or update a dataset metadata record and return its primary key id."""
    init_db(db_path)
    now = _utc_now_iso()
    missing_json = json.dumps(missing_dates or [])
    with connect_db(db_path) as conn:
        conn.execute(
            """
            INSERT INTO datasets (
                dataset_name, source_file, sha256, currency, unit, primary_purity,
                row_count, date_start, date_end, backfilled_rows, recorded_rows,
                missing_dates_json, notes, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(dataset_name) DO UPDATE SET
                source_file = excluded.source_file,
                sha256 = excluded.sha256,
                currency = excluded.currency,
                unit = excluded.unit,
                primary_purity = excluded.primary_purity,
                row_count = excluded.row_count,
                date_start = excluded.date_start,
                date_end = excluded.date_end,
                backfilled_rows = excluded.backfilled_rows,
                recorded_rows = excluded.recorded_rows,
                missing_dates_json = excluded.missing_dates_json,
                notes = excluded.notes
            """,
            (
                dataset_name,
                source_file,
                sha256,
                currency,
                unit,
                primary_purity,
                int(row_count),
                date_start,
                date_end,
                int(backfilled_rows),
                int(recorded_rows),
                missing_json,
                notes,
                now,
            ),
        )
        row = conn.execute(
            "SELECT id FROM datasets WHERE dataset_name = ?",
            (dataset_name,),
        ).fetchone()
        assert row is not None
        return int(row["id"])


def get_dataset_by_name(
    dataset_name: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch a single dataset metadata record by unique name."""
    if not Path(db_path).is_file():
        return None
    with connect_db(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM datasets WHERE dataset_name = ?",
            (dataset_name,),
        ).fetchone()
    return dict(row) if row is not None else None


def list_datasets(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return all registered dataset metadata records."""
    if not Path(db_path).is_file():
        return pd.DataFrame()
    with connect_db(db_path) as conn:
        rows = conn.execute("SELECT * FROM datasets ORDER BY id ASC").fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def update_dataset_notes(
    dataset_id: int,
    notes: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> bool:
    """Update the notes field on an existing dataset record."""
    if not Path(db_path).is_file():
        return False
    with connect_db(db_path) as conn:
        cur = conn.execute(
            "UPDATE datasets SET notes = ? WHERE id = ?",
            (notes, int(dataset_id)),
        )
        return cur.rowcount > 0


def insert_historical_prices(
    dataset_id: int,
    prices_df: pd.DataFrame,
    purity: str = "24K",
    is_scaled_view: bool = False,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    """Insert historical gold price rows while preventing duplicates via UNIQUE constraint.

    Accepts either 'price_inr_per_10g' or 'close' as the price column.
    Returns counts of inserted rows and skipped duplicate rows.
    """
    if prices_df.empty:
        return {"inserted": 0, "skipped_duplicates": 0}

    price_col = "price_inr_per_10g" if "price_inr_per_10g" in prices_df.columns else "close"
    if "date" not in prices_df.columns or price_col not in prices_df.columns:
        raise ValueError("prices_df must include 'date' and 'price_inr_per_10g' (or 'close').")

    norm_purity = purity.strip().upper()
    if norm_purity not in ("24K", "22K", "18K"):
        raise ValueError(f"Unsupported purity '{purity}'. Choose from ('24K', '22K', '18K').")

    now = _utc_now_iso()
    payload: list[tuple[Any, ...]] = []
    for _, row in prices_df.iterrows():
        dt_str = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
        price_val = float(row[price_col])
        if price_val <= 0:
            raise ValueError(f"Non-positive historical price encountered on {dt_str}: {price_val}")
        basis_val = str(row["basis"]).strip().lower() if "basis" in prices_df.columns else "unspecified"
        if basis_val not in ("backfilled", "recorded", "synthetic", "unspecified"):
            basis_val = "unspecified"
        payload.append(
            (
                int(dataset_id),
                dt_str,
                norm_purity,
                price_val,
                basis_val,
                1 if is_scaled_view else 0,
                now,
            )
        )

    with connect_db(db_path) as conn:
        before = conn.total_changes
        conn.executemany(
            """
            INSERT OR IGNORE INTO historical_gold_prices (
                dataset_id, price_date, purity, price_inr_per_10g,
                basis, is_scaled_view, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        inserted = conn.total_changes - before

    return {"inserted": int(inserted), "skipped_duplicates": int(len(payload) - inserted)}


def query_historical_prices(
    dataset_id: int | None = None,
    purity: str | None = "24K",
    basis: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Query historical market observations with optional safe parameterized filters."""
    if not Path(db_path).is_file():
        return pd.DataFrame()

    clauses: list[str] = []
    params: list[Any] = []
    if dataset_id is not None:
        clauses.append("dataset_id = ?")
        params.append(int(dataset_id))
    if purity is not None:
        clauses.append("purity = ?")
        params.append(purity.strip().upper())
    if basis is not None:
        clauses.append("basis = ?")
        params.append(basis.strip().lower())
    if start_date is not None:
        clauses.append("price_date >= ?")
        params.append(start_date)
    if end_date is not None:
        clauses.append("price_date <= ?")
        params.append(end_date)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT id, dataset_id, price_date, purity, price_inr_per_10g, basis, is_scaled_view, created_at
        FROM historical_gold_prices
        {where_sql}
        ORDER BY price_date ASC, purity ASC
    """
    with connect_db(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def record_model_run(
    metadata: dict[str, Any],
    dataset_id: int | None = None,
    model_version: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Insert a model training/evaluation run record from saved model metadata JSON."""
    init_db(db_path)
    metrics = metadata.get("metrics", {})
    baseline = metadata.get("baseline", {})
    version = model_version or str(metadata.get("saved_at_utc", _utc_now_iso()))
    now = _utc_now_iso()

    ds_id_val = int(dataset_id) if dataset_id is not None else None
    with connect_db(db_path) as conn:
        existing = conn.execute(
            """
            SELECT id FROM model_runs
            WHERE dataset_id IS ? AND model_version = ?
            """,
            (ds_id_val, version),
        ).fetchone()
        if existing is not None:
            return int(existing["id"])

        cur = conn.execute(
            """
            INSERT OR IGNORE INTO model_runs (
                dataset_id, model_name, model_version, purity, selection_scope,
                train_start, train_end, train_target_end, test_start, test_end,
                train_rows, test_rows, cv_rmse, test_mae, test_rmse, test_mape,
                test_r2, baseline_cv_rmse, baseline_test_rmse, beats_baseline_cv,
                beats_baseline_test, residual_log_std, metadata_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ds_id_val,
                str(metadata["model_name"]),
                version,
                str(metadata.get("purity", "24K")),
                str(metadata.get("selection_scope", "best_ml_candidate_below_naive_baseline")),
                str(metadata["train_start"]),
                str(metadata["train_end"]),
                str(metadata.get("train_target_end", metadata["train_end"])),
                str(metadata["test_start"]),
                str(metadata["test_end"]),
                int(metadata["train_rows"]),
                int(metadata["test_rows"]),
                float(metrics["cv_rmse_mean"]) if "cv_rmse_mean" in metrics else None,
                float(metrics["test_mae"]) if "test_mae" in metrics else None,
                float(metrics["test_rmse"]) if "test_rmse" in metrics else None,
                float(metrics["test_mape"]) if "test_mape" in metrics else None,
                float(metrics["test_r2"]) if "test_r2" in metrics else None,
                float(baseline["cv_rmse"]) if "cv_rmse" in baseline else None,
                float(baseline["test_rmse"]) if "test_rmse" in baseline else None,
                1 if metadata.get("beats_baseline_cv") else 0,
                1 if metadata.get("beats_baseline_test") else 0,
                float(metrics["residual_log_std"]) if "residual_log_std" in metrics else None,
                json.dumps(metadata),
                now,
            ),
        )
        if cur.rowcount > 0:
            return int(cur.lastrowid)
        row = conn.execute(
            "SELECT id FROM model_runs WHERE dataset_id IS ? AND model_version = ?",
            (ds_id_val, version),
        ).fetchone()
        assert row is not None
        return int(row["id"])


def list_model_runs(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return all recorded model runs, newest first."""
    if not Path(db_path).is_file():
        return pd.DataFrame()
    with connect_db(db_path) as conn:
        rows = conn.execute("SELECT * FROM model_runs ORDER BY id DESC").fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def save_next_day_prediction(
    prediction: NextDayPrediction,
    model_run_id: int | None = None,
    date_step_type: str = "calendar_days_includes_weekends_and_holidays",
    db_path: Path = DEFAULT_DB_PATH,
) -> int | None:
    """Persist a NextDayPrediction strictly into the predictions table (is_actual=0)."""
    init_db(db_path)
    now = _utc_now_iso()
    with connect_db(db_path) as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO predictions (
                model_run_id, generated_at, as_of_date, forecast_date,
                horizon_step, horizon_days, purity, purity_method,
                currency, unit, ml_predicted_inr_per_10g, naive_baseline_inr_per_10g,
                band_80_low, band_80_high, band_95_low, band_95_high,
                methodology, reliability_tier, uncertainty_basis, date_step_type, is_actual
            )
            VALUES (?, ?, ?, ?, 1, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                int(model_run_id) if model_run_id is not None else None,
                now,
                prediction.as_of_date,
                prediction.target_date,
                prediction.purity,
                prediction.purity_method,
                prediction.currency,
                prediction.unit,
                float(prediction.ml_predicted_inr_per_10g),
                float(prediction.naive_baseline_inr_per_10g),
                float(prediction.band_80_low_inr_per_10g),
                float(prediction.band_80_high_inr_per_10g),
                float(prediction.band_95_low_inr_per_10g),
                float(prediction.band_95_high_inr_per_10g),
                "direct_one_step_projection",
                "experimental_single_step_only",
                prediction.uncertainty_basis,
                date_step_type,
            ),
        )
        return int(cur.lastrowid) if cur.rowcount > 0 else None


def save_forecast_batch(
    forecast_df: pd.DataFrame,
    forecast_info: dict[str, Any],
    model_run_id: int | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    """Persist a multi-step experimental forecast batch strictly as predictions (is_actual=0)."""
    if forecast_df.empty:
        return {"inserted": 0, "skipped_duplicates": 0}

    init_db(db_path)
    now = _utc_now_iso()
    payload = [
        (
            int(model_run_id) if model_run_id is not None else None,
            now,
            str(forecast_info["as_of_date"]),
            str(row["date"]),
            int(row["step"]),
            int(forecast_info["horizon_days"]),
            str(row["purity"]),
            str(forecast_info["purity_method"]),
            str(row["currency"]),
            str(row["unit"]),
            float(row["ml_predicted_inr_per_10g"]),
            float(row["naive_baseline_inr_per_10g"]),
            float(row["band_80_low"]),
            float(row["band_80_high"]),
            float(row["band_95_low"]),
            float(row["band_95_high"]),
            str(forecast_info["methodology"]),
            str(forecast_info["reliability_tier"]),
            str(forecast_info["uncertainty_basis"]),
            str(forecast_info.get("date_step_type", "calendar_days_includes_weekends_and_holidays")),
        )
        for _, row in forecast_df.iterrows()
    ]

    with connect_db(db_path) as conn:
        before = conn.total_changes
        conn.executemany(
            """
            INSERT OR IGNORE INTO predictions (
                model_run_id, generated_at, as_of_date, forecast_date,
                horizon_step, horizon_days, purity, purity_method,
                currency, unit, ml_predicted_inr_per_10g, naive_baseline_inr_per_10g,
                band_80_low, band_80_high, band_95_low, band_95_high,
                methodology, reliability_tier, uncertainty_basis, date_step_type, is_actual
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            payload,
        )
        inserted = conn.total_changes - before

    return {"inserted": int(inserted), "skipped_duplicates": int(len(payload) - inserted)}


def query_predictions(
    purity: str | None = None,
    horizon_days: int | None = None,
    as_of_date: str | None = None,
    model_run_id: int | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Query saved prediction history with safe parameterized filters."""
    if not Path(db_path).is_file():
        return pd.DataFrame()

    clauses: list[str] = []
    params: list[Any] = []
    if purity is not None:
        clauses.append("p.purity = ?")
        params.append(purity.strip().upper())
    if horizon_days is not None:
        clauses.append("p.horizon_days = ?")
        params.append(int(horizon_days))
    if as_of_date is not None:
        clauses.append("p.as_of_date = ?")
        params.append(as_of_date)
    if model_run_id is not None:
        clauses.append("p.model_run_id = ?")
        params.append(int(model_run_id))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT p.*, m.model_name, m.model_version, m.selection_scope
        FROM predictions p
        LEFT JOIN model_runs m ON p.model_run_id = m.id
        {where_sql}
        ORDER BY p.generated_at DESC, p.horizon_step ASC
    """
    with connect_db(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def delete_predictions_by_run(model_run_id: int, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Delete predictions associated with a specific model_run_id."""
    if not Path(db_path).is_file():
        return 0
    with connect_db(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM predictions WHERE model_run_id = ?",
            (int(model_run_id),),
        )
        return int(cur.rowcount)


def seed_database_from_project(
    db_path: Path = DEFAULT_DB_PATH,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Populate SQLite with Phase 1 cleaned CSVs, Phase 3 model metadata, and initial 1d forecasts."""
    from utils.eda import load_processed_purity_series
    from utils.predictor import load_validated_predictor, predict_next_day

    init_db(db_path)
    proc_dir = project_root / "data" / "processed"
    manifest = json.loads((proc_dir / "dataset_manifest.json").read_text(encoding="utf-8"))

    dataset_id = upsert_dataset(
        dataset_name="bhavflow-daily-rates",
        source_file=manifest["primary_source_file"],
        sha256=manifest["primary_source_sha256"],
        currency=manifest["currency"],
        unit=manifest["unit"],
        primary_purity="24K",
        row_count=manifest["rows"],
        date_start=manifest["date_start"],
        date_end=manifest["date_end"],
        backfilled_rows=manifest["basis_counts"].get("backfilled", 0),
        recorded_rows=manifest["basis_counts"].get("recorded", 0),
        missing_dates=manifest["missing_calendar_dates"],
        notes="Primary Indian benchmark series; 22K and 18K stored as purity-scaled views (is_scaled_view=1).",
        db_path=db_path,
    )

    inserted_counts: dict[str, dict[str, int]] = {}
    for purity in ("24K", "22K", "18K"):
        pdf = load_processed_purity_series(purity, processed_dir=proc_dir)
        inserted_counts[purity] = insert_historical_prices(
            dataset_id=dataset_id,
            prices_df=pdf,
            purity=purity,
            is_scaled_view=(purity != "24K"),
            db_path=db_path,
        )

    model_path = project_root / "models" / "gold_24k_best_model.joblib"
    meta_path = project_root / "models" / "gold_24k_best_model_metadata.json"
    artifact = load_validated_predictor(model_path, meta_path)
    model_run_id = record_model_run(
        metadata=artifact.metadata,
        dataset_id=dataset_id,
        model_version="phase3-ridge-v1",
        db_path=db_path,
    )

    df24 = load_processed_purity_series("24K", processed_dir=proc_dir)
    saved_preds: dict[str, int | None] = {}
    for purity in ("24K", "22K", "18K"):
        pred = predict_next_day(df24, artifact=artifact, purity=purity)
        saved_preds[purity] = save_next_day_prediction(
            pred,
            model_run_id=model_run_id,
            db_path=db_path,
        )

    return {
        "db_path": str(db_path),
        "dataset_id": dataset_id,
        "historical_inserted": inserted_counts,
        "model_run_id": model_run_id,
        "saved_prediction_ids": saved_preds,
    }
