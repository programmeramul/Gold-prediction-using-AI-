"""Phase 7 end-to-end integration tests across data, EDA, ML, predictor, and SQLite."""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from utils.data import PROJECT_ROOT, dataframe_to_csv_bytes, load_gold_dataset
from utils.db import (
    DEFAULT_DB_PATH,
    list_model_runs,
    query_historical_prices,
    query_predictions,
    save_forecast_batch,
    save_next_day_prediction,
    seed_database_from_project,
)
from utils.eda import (
    compute_monthly_summary,
    compute_yearly_summary,
    load_processed_purity_series,
    prepare_eda_frame,
)
from utils.predictor import (
    SUPPORTED_HORIZONS,
    forecast_to_csv_bytes,
    generate_experimental_forecast,
    load_validated_predictor,
    predict_next_day,
)


class TestPhase7Integration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_db = Path(self._tmp.name) / "qa_gold_ai.db"
        self.df24 = load_processed_purity_series("24K")
        self.artifact = load_validated_predictor()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_full_pipeline_seed_predict_save_idempotent_and_separated(self) -> None:
        seed = seed_database_from_project(db_path=self.tmp_db)
        run_id = seed["model_run_id"]

        hist_before = query_historical_prices(purity="24K", db_path=self.tmp_db)
        self.assertEqual(len(hist_before), 423)

        # Next-day repeated save must skip duplicates and leave existing value untouched
        p1 = predict_next_day(self.df24, artifact=self.artifact, purity="24K")
        self.assertIsNone(save_next_day_prediction(p1, model_run_id=run_id, db_path=self.tmp_db))

        # Test all multi-step horizons (7, 30, 90) save + repeat-save idempotency
        for horizon in (7, 30, 90):
            fc_df, fc_info = generate_experimental_forecast(
                self.df24, horizon_days=horizon, artifact=self.artifact, purity="24K"
            )
            self.assertEqual(len(fc_df), horizon)
            first_save = save_forecast_batch(fc_df, fc_info, model_run_id=run_id, db_path=self.tmp_db)
            second_save = save_forecast_batch(fc_df, fc_info, model_run_id=run_id, db_path=self.tmp_db)
            self.assertEqual(first_save["inserted"], horizon)
            self.assertEqual(first_save["skipped_duplicates"], 0)
            self.assertEqual(second_save["inserted"], 0)
            self.assertEqual(second_save["skipped_duplicates"], horizon)

            # CSV export must round-trip cleanly with exact row count
            csv_bytes = forecast_to_csv_bytes(fc_df)
            self.assertGreater(len(csv_bytes), 50)
            self.assertEqual(len(pd.read_csv(pd.io.common.BytesIO(csv_bytes))), horizon)

        # All stored predictions must have is_actual = 0; historical table stays at 423 (24K)
        all_preds = query_predictions(db_path=self.tmp_db)
        self.assertEqual(len(all_preds), 3 + 7 + 30 + 90)
        self.assertTrue((all_preds["is_actual"] == 0).all())
        hist_after = query_historical_prices(purity="24K", db_path=self.tmp_db)
        self.assertEqual(len(hist_after), 423)
        self.assertEqual(list_model_runs(db_path=self.tmp_db).iloc[0]["id"], run_id)

    def test_csv_upload_validation_rejects_bad_files_without_touching_sqlite(self) -> None:
        real_size_before = DEFAULT_DB_PATH.stat().st_size

        # Corrupt / missing headers / short / non-positive CSV payloads
        bad_payloads = [
            (b"", "empty.csv"),
            (b"foo,bar\n1,2\n", "missing_cols.csv"),
            (b"date,close\n2026-01-01,100\n2026-01-02,101\n", "too_short.csv"),
        ]
        for payload, fname in bad_payloads:
            with self.assertRaises(ValueError):
                load_gold_dataset(payload, filename=fname)

        # Valid CSV round-trip
        valid_bytes = dataframe_to_csv_bytes(self.df24)
        parsed, meta, warnings = load_gold_dataset(valid_bytes, filename="upload_test.csv")
        self.assertEqual(len(parsed), 423)
        self.assertEqual(meta.currency_code, "INR")
        self.assertTrue(any("2025-12-09" in w for w in warnings))

        # Real SQLite DB must stay untouched
        self.assertEqual(DEFAULT_DB_PATH.stat().st_size, real_size_before)

    def test_eda_and_purity_scaling_integration(self) -> None:
        p24 = predict_next_day(self.df24, artifact=self.artifact, purity="24K")
        p22 = predict_next_day(self.df24, artifact=self.artifact, purity="22K")
        p18 = predict_next_day(self.df24, artifact=self.artifact, purity="18K")
        self.assertAlmostEqual(
            p22.ml_predicted_inr_per_10g / p24.ml_predicted_inr_per_10g, 22 / 24, places=5
        )
        self.assertAlmostEqual(
            p18.ml_predicted_inr_per_10g / p24.ml_predicted_inr_per_10g, 18 / 24, places=5
        )

        eda = prepare_eda_frame(self.df24)
        self.assertEqual(len(compute_monthly_summary(eda)), 15)
        self.assertEqual(len(compute_yearly_summary(eda)), 2)

    def test_real_db_and_model_artifact_integrity(self) -> None:
        self.assertTrue(DEFAULT_DB_PATH.is_file())
        conn = sqlite3.connect(f"file:{DEFAULT_DB_PATH.as_posix()}?mode=ro", uri=True)
        try:
            counts = {
                t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
                for t in ("datasets", "historical_gold_prices", "model_runs", "predictions")
            }
            self.assertEqual(
                counts,
                {"datasets": 1, "historical_gold_prices": 1269, "model_runs": 1, "predictions": 3},
            )
            bad_actuals = int(
                conn.execute("SELECT COUNT(*) FROM predictions WHERE is_actual != 0").fetchone()[0]
            )
            self.assertEqual(bad_actuals, 0)
            gap_rows = int(
                conn.execute(
                    "SELECT COUNT(*) FROM historical_gold_prices WHERE price_date = '2025-12-09'"
                ).fetchone()[0]
            )
            self.assertEqual(gap_rows, 0)
        finally:
            conn.close()

        # Model artifact loads cleanly & matches exact metadata contract
        self.assertEqual(self.artifact.metadata["model_name"], "Ridge regression")
        self.assertEqual(
            self.artifact.metadata["selection_scope"], "best_ml_candidate_below_naive_baseline"
        )
        self.assertEqual(tuple(SUPPORTED_HORIZONS), (1, 7, 30, 90))

    def test_temp_copy_of_real_db_survives_reseed_without_duplicates(self) -> None:
        copy_db = Path(self._tmp.name) / "real_copy.db"
        shutil.copy2(DEFAULT_DB_PATH, copy_db)
        res = seed_database_from_project(db_path=copy_db)
        self.assertEqual(res["model_run_id"], 1)
        self.assertEqual(res["saved_prediction_ids"], {"24K": None, "22K": None, "18K": None})
        self.assertEqual(len(query_predictions(db_path=copy_db)), 3)
        self.assertEqual(len(query_historical_prices(purity="24K", db_path=copy_db)), 423)


if __name__ == "__main__":
    unittest.main()
