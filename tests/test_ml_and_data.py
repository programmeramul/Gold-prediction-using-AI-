"""Unit tests for data validation, Bhavflow dataset handling, ML evaluation, and forecasting."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from utils.data import (
    PROJECT_ROOT,
    add_overview_indicators,
    discover_local_datasets,
    generate_sample_data,
    get_data_summary,
    load_csv_data,
    load_gold_dataset,
    read_local_dataset_bytes,
)
from utils.ml import MODEL_OPTIONS, build_supervised_dataset, generate_forecast, train_and_evaluate


class TestDataModule(unittest.TestCase):
    def test_generate_sample_data_shape_and_monotonic_dates(self) -> None:
        df = generate_sample_data(seed=42)
        self.assertGreater(len(df), 1000)
        self.assertTrue(df["date"].is_monotonic_increasing)
        self.assertTrue((df["close"] > 0).all())
        for col in ("date", "open", "high", "low", "close", "volume"):
            self.assertIn(col, df.columns)

    def test_load_csv_data_accepts_flexible_headers_and_currency_strings(self) -> None:
        dates = pd.bdate_range("2025-01-02", periods=140)
        rows = [f"{dt.strftime('%Y-%m-%d')},\"${2000 + i * 2.5:,.2f}\"" for i, dt in enumerate(dates)]
        csv_bytes = ("Date,Price\n" + "\n".join(rows)).encode("utf-8")

        parsed, warnings = load_csv_data(csv_bytes, "prices.csv")
        self.assertEqual(len(parsed), 140)
        self.assertEqual(warnings, [])
        self.assertAlmostEqual(float(parsed["close"].iloc[0]), 2000.0)

    def test_load_csv_data_rejects_short_file(self) -> None:
        csv_bytes = b"date,close\n2025-01-01,2000\n2025-01-02,2010\n"
        with self.assertRaises(ValueError):
            load_csv_data(csv_bytes, "tiny.csv")

    def test_indicators_and_summary(self) -> None:
        df = generate_sample_data(seed=7)
        ind = add_overview_indicators(df)
        self.assertIn("ma_20", ind.columns)
        self.assertIn("volatility_30d", ind.columns)
        summary = get_data_summary(df)
        self.assertEqual(summary["row_count"], len(df))
        self.assertGreater(summary["latest_close"], 0.0)
        self.assertEqual(len(summary["sparkline_30d"]), 30)


class TestPhase1BhavflowDatasets(unittest.TestCase):
    def test_discover_local_datasets_finds_root_csv_zip_and_sample(self) -> None:
        entries = discover_local_datasets(PROJECT_ROOT)
        ids = [e.dataset_id for e in entries]
        self.assertIn("bhavflow-daily-rates.csv", ids)
        self.assertIn("archive.zip::bhavflow-daily-rates.csv", ids)
        self.assertIn("data/sample_gold_prices.csv", ids)
        # Monthly summary should be excluded from daily training candidates
        self.assertFalse(any("monthly" in i.lower() for i in ids))
        # Primary real dataset should appear first
        self.assertEqual(ids[0], "bhavflow-daily-rates.csv")

    def test_bhavflow_metadata_purities_basis_and_missing_date(self) -> None:
        root_csv = PROJECT_ROOT / "bhavflow-daily-rates.csv"
        raw_bytes = root_csv.read_bytes()

        df24, meta24, warnings24 = load_gold_dataset(raw_bytes, filename=root_csv.name, purity="24K")
        df22, meta22, _ = load_gold_dataset(raw_bytes, filename=root_csv.name, purity="22K")
        df18, meta18, _ = load_gold_dataset(raw_bytes, filename=root_csv.name, purity="18K")

        self.assertEqual(len(df24), 423)
        self.assertEqual(meta24.currency_code, "INR")
        self.assertEqual(meta24.currency_symbol, "₹")
        self.assertEqual(meta24.unit_label, "per 10g")
        self.assertEqual(meta24.available_purities, ("24K", "22K", "18K"))
        self.assertEqual(meta24.purity_label, "24K")
        self.assertEqual(meta22.purity_label, "22K")
        self.assertEqual(meta18.purity_label, "18K")
        self.assertTrue(meta24.is_seven_day)
        self.assertEqual(meta24.basis_counts, {"backfilled": 370, "recorded": 53})

        # 2025-12-09 must stay missing (no fabricated rows)
        self.assertEqual(meta24.missing_dates, ("2025-12-09",))
        self.assertNotIn(pd.Timestamp("2025-12-09"), set(df24["date"]))
        self.assertTrue(any("2025-12-09" in w for w in warnings24))

        # Verify exact algebraic purity scaling
        r22 = df22["close"].to_numpy() / df24["close"].to_numpy()
        r18 = df18["close"].to_numpy() / df24["close"].to_numpy()
        self.assertTrue(((r22 >= 0.9166) & (r22 <= 0.9167)).all())
        self.assertTrue(((r18 >= 0.7499) & (r18 <= 0.7501)).all())

    def test_archive_zip_entry_reads_cleanly_without_extracting(self) -> None:
        entries = {e.dataset_id: e for e in discover_local_datasets(PROJECT_ROOT)}
        zip_entry = entries["archive.zip::bhavflow-daily-rates.csv"]
        raw = read_local_dataset_bytes(zip_entry)
        df_zip, meta_zip, _ = load_gold_dataset(raw, filename=zip_entry.dataset_id, purity="24K")
        self.assertEqual(len(df_zip), 418)
        self.assertEqual(meta_zip.currency_code, "INR")
        self.assertEqual(meta_zip.missing_dates, ("2025-12-09",))

    def test_processed_outputs_and_manifest_are_valid(self) -> None:
        proc_dir = PROJECT_ROOT / "data" / "processed"
        manifest_path = proc_dir / "dataset_manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["rows"], 423)
        self.assertEqual(manifest["fabricated_rows"], 0)
        self.assertEqual(manifest["basis_counts"], {"backfilled": 370, "recorded": 53})
        self.assertEqual(manifest["missing_calendar_dates"], ["2025-12-09"])

        for purity in ("24K", "22K", "18K"):
            out_path = PROJECT_ROOT / manifest["exported_files"][purity]
            self.assertTrue(out_path.is_file())
            df_proc, meta_proc, _ = load_gold_dataset(out_path.read_bytes(), filename=out_path.name)
            self.assertEqual(len(df_proc), 423)
            self.assertEqual(meta_proc.currency_code, "INR")
            self.assertEqual(meta_proc.unit_label, "per 10g")
            self.assertEqual(meta_proc.purity_label, purity)


class TestMLModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = generate_sample_data(seed=42).tail(400).reset_index(drop=True)

    def test_supervised_dataset_is_chronological_and_leak_free(self) -> None:
        sup = build_supervised_dataset(self.df)
        self.assertGreater(len(sup), 200)
        self.assertTrue((sup["next_date"] > sup["date"]).all())
        self.assertFalse(sup.isna().any().any())

    def test_train_and_evaluate_returns_metrics_and_baseline(self) -> None:
        bundle = train_and_evaluate(
            self.df,
            selected_models=MODEL_OPTIONS[:2],
            test_size_pct=20,
            model_params={"n_estimators": 20, "max_depth": 4, "ridge_alpha": 5.0},
        )
        self.assertEqual(set(bundle["results"].keys()), set(MODEL_OPTIONS[:2]))
        self.assertEqual(len(bundle["leaderboard"]), 3)
        self.assertLess(bundle["train_end"], bundle["test_start"])

        for res in bundle["results"].values():
            self.assertGreaterEqual(res.mae, 0.0)
            self.assertGreaterEqual(res.rmse, res.mae)
            self.assertEqual(len(res.predictions), bundle["test_rows"])
            self.assertAlmostEqual(float(res.feature_importance["importance"].sum()), 1.0, places=5)

    def test_generate_forecast_horizon_and_interval_ordering(self) -> None:
        bundle = train_and_evaluate(
            self.df,
            selected_models=["Ridge regression"],
            test_size_pct=20,
        )
        res = bundle["results"]["Ridge regression"]
        fc = generate_forecast(
            self.df,
            estimator=res.estimator,
            horizon_days=15,
            residual_log_std=res.residual_log_std,
            monthly_scenario_pct=1.0,
        )
        self.assertEqual(len(fc), 15)
        self.assertTrue((fc["p025"] <= fc["p10"]).all())
        self.assertTrue((fc["p10"] <= fc["p50"]).all())
        self.assertTrue((fc["p50"] <= fc["p90"]).all())
        self.assertTrue((fc["p90"] <= fc["p975"]).all())


if __name__ == "__main__":
    unittest.main()
