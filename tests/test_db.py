"""Unit tests for Phase 5 SQLite database integration, constraints, and error handling."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from utils.db import (
    DatabaseError,
    connect_db,
    delete_predictions_by_run,
    get_dataset_by_name,
    init_db,
    insert_historical_prices,
    list_datasets,
    list_model_runs,
    query_historical_prices,
    query_predictions,
    record_model_run,
    save_forecast_batch,
    save_next_day_prediction,
    seed_database_from_project,
    update_dataset_notes,
    upsert_dataset,
)
from utils.eda import load_processed_purity_series
from utils.predictor import generate_experimental_forecast, load_validated_predictor, predict_next_day


class TestPhase5SQLiteDB(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_gold_ai.db"
        self.df24 = load_processed_purity_series("24K").tail(60).reset_index(drop=True)
        self.artifact = load_validated_predictor()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_init_db_creates_schema_and_tables(self) -> None:
        init_db(self.db_path)
        self.assertTrue(self.db_path.is_file())
        with connect_db(self.db_path) as conn:
            tables = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
        self.assertEqual(
            tables,
            {"datasets", "historical_gold_prices", "model_runs", "predictions"},
        )

    def test_dataset_crud_and_historical_duplicate_prevention(self) -> None:
        ds_id = upsert_dataset(
            dataset_name="test-bhavflow",
            source_file="bhavflow-daily-rates.csv",
            row_count=len(self.df24),
            backfilled_rows=7,
            recorded_rows=53,
            db_path=self.db_path,
        )
        self.assertGreater(ds_id, 0)

        rec = get_dataset_by_name("test-bhavflow", db_path=self.db_path)
        self.assertIsNotNone(rec)
        self.assertTrue(update_dataset_notes(ds_id, "Updated academic note", db_path=self.db_path))
        self.assertEqual(
            get_dataset_by_name("test-bhavflow", db_path=self.db_path)["notes"],
            "Updated academic note",
        )
        self.assertEqual(len(list_datasets(db_path=self.db_path)), 1)

        # First insert succeeds, second insert skips all duplicates
        first = insert_historical_prices(
            ds_id, self.df24, purity="24K", is_scaled_view=False, db_path=self.db_path
        )
        second = insert_historical_prices(
            ds_id, self.df24, purity="24K", is_scaled_view=False, db_path=self.db_path
        )
        self.assertEqual(first["inserted"], len(self.df24))
        self.assertEqual(second["inserted"], 0)
        self.assertEqual(second["skipped_duplicates"], len(self.df24))

        queried = query_historical_prices(
            dataset_id=ds_id, purity="24K", basis="recorded", db_path=self.db_path
        )
        self.assertEqual(len(queried), int((self.df24["basis"] == "recorded").sum()))
        self.assertTrue((queried["is_scaled_view"] == 0).all())

    def test_predictions_are_stored_separately_and_enforced_not_actual(self) -> None:
        ds_id = upsert_dataset(
            dataset_name="ds-pred",
            source_file="bhavflow-daily-rates.csv",
            row_count=len(self.df24),
            db_path=self.db_path,
        )
        insert_historical_prices(ds_id, self.df24, purity="24K", db_path=self.db_path)
        run_id = record_model_run(
            self.artifact.metadata,
            dataset_id=ds_id,
            model_version="test-v1",
            db_path=self.db_path,
        )
        self.assertEqual(len(list_model_runs(db_path=self.db_path)), 1)

        pred = predict_next_day(self.df24, artifact=self.artifact, purity="24K")
        pred_id = save_next_day_prediction(pred, model_run_id=run_id, db_path=self.db_path)
        self.assertIsNotNone(pred_id)
        # Re-inserting identical forecast is skipped by UNIQUE constraint
        self.assertIsNone(save_next_day_prediction(pred, model_run_id=run_id, db_path=self.db_path))

        # Historical table must NOT contain the future forecast date
        hist_after = query_historical_prices(
            dataset_id=ds_id, start_date=pred.target_date, db_path=self.db_path
        )
        self.assertTrue(hist_after.empty)

        # Multi-step batch storage & query
        fc7, info7 = generate_experimental_forecast(
            self.df24, horizon_days=7, artifact=self.artifact, purity="22K"
        )
        res = save_forecast_batch(fc7, info7, model_run_id=run_id, db_path=self.db_path)
        self.assertEqual(res["inserted"], 7)

        stored_7d = query_predictions(purity="22K", horizon_days=7, db_path=self.db_path)
        self.assertEqual(len(stored_7d), 7)
        self.assertTrue((stored_7d["is_actual"] == 0).all())
        self.assertTrue((stored_7d["purity_method"] == "scaled_from_24k_model").all())

        # SQLite CHECK constraint must reject any attempt to store is_actual = 1 in predictions
        with self.assertRaises(DatabaseError):
            with connect_db(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO predictions (
                        model_run_id, generated_at, as_of_date, forecast_date,
                        horizon_step, horizon_days, purity, purity_method,
                        ml_predicted_inr_per_10g, naive_baseline_inr_per_10g,
                        methodology, reliability_tier, uncertainty_basis, is_actual
                    ) VALUES (?, '2026-12-22T00:00:00Z', '2026-12-22', '2026-12-30',
                              1, 1, '24K', 'primary_24k_model', 124000, 123832,
                              'direct_one_step_projection', 'experimental_single_step_only',
                              'gaussian_approximated_residual_bands', 1)
                    """,
                    (run_id,),
                )

        deleted = delete_predictions_by_run(run_id, db_path=self.db_path)
        self.assertEqual(deleted, 8)

    def test_missing_db_and_invalid_inputs_handled_safely(self) -> None:
        missing = Path(self._tmp.name) / "does_not_exist.db"
        self.assertTrue(list_datasets(db_path=missing).empty)
        self.assertTrue(query_historical_prices(db_path=missing).empty)
        self.assertTrue(query_predictions(db_path=missing).empty)
        self.assertIsNone(get_dataset_by_name("x", db_path=missing))

        # Invalid SQLite path (directory path) raises DatabaseError
        with self.assertRaises(DatabaseError):
            init_db(Path(self._tmp.name))

        # Non-positive historical price rejected before DB insert
        init_db(self.db_path)
        ds_id = upsert_dataset("ds-bad", "bad.csv", 1, db_path=self.db_path)
        bad_df = pd.DataFrame({"date": ["2026-01-01"], "price_inr_per_10g": [-100.0]})
        with self.assertRaises(ValueError):
            insert_historical_prices(ds_id, bad_df, db_path=self.db_path)

    def test_seed_database_from_project_is_idempotent_on_prices_and_predictions(self) -> None:
        summary = seed_database_from_project(db_path=self.db_path)
        self.assertEqual(summary["historical_inserted"]["24K"]["inserted"], 423)
        self.assertEqual(summary["historical_inserted"]["22K"]["inserted"], 423)
        self.assertEqual(summary["historical_inserted"]["18K"]["inserted"], 423)

        hist24 = query_historical_prices(purity="24K", db_path=self.db_path)
        hist22 = query_historical_prices(purity="22K", db_path=self.db_path)
        self.assertEqual(len(hist24), 423)
        self.assertTrue((hist24["is_scaled_view"] == 0).all())
        self.assertTrue((hist22["is_scaled_view"] == 1).all())

        preds = query_predictions(db_path=self.db_path)
        self.assertEqual(len(preds), 3)  # 24K, 22K, 18K next-day predictions
        self.assertTrue((preds["is_actual"] == 0).all())


if __name__ == "__main__":
    unittest.main()
