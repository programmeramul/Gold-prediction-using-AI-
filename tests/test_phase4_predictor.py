"""Unit tests for Phase 4 prediction engine, validation, purity scaling, and edge cases."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from utils.eda import load_processed_purity_series
from utils.ml import FEATURE_COLUMNS, build_feature_frame
from utils.predictor import (
    DEFAULT_META_PATH,
    DEFAULT_MODEL_PATH,
    SUPPORTED_HORIZONS,
    forecast_to_csv_bytes,
    generate_experimental_forecast,
    load_validated_predictor,
    predict_next_day,
    validate_prediction_input,
)


class TestPhase4Predictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df24 = load_processed_purity_series("24K")
        cls.artifact = load_validated_predictor(DEFAULT_MODEL_PATH, DEFAULT_META_PATH)

    def test_load_validated_predictor_checks_paths_and_metadata(self) -> None:
        self.assertEqual(self.artifact.metadata["purity"], "24K")
        self.assertEqual(
            self.artifact.metadata["selection_scope"],
            "best_ml_candidate_below_naive_baseline",
        )
        with self.assertRaises(FileNotFoundError):
            load_validated_predictor(Path("nonexistent.joblib"), DEFAULT_META_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            bad_meta = Path(tmp) / "bad_meta.json"
            bad_meta.write_text(json.dumps({"model_name": "Ridge"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_validated_predictor(DEFAULT_MODEL_PATH, bad_meta)

    def test_next_day_prediction_matches_saved_estimator_and_includes_baseline(self) -> None:
        pred = predict_next_day(self.df24, artifact=self.artifact, purity="24K")

        # Independently verify exact formula from saved estimator
        latest_x = build_feature_frame(self.df24)[FEATURE_COLUMNS].iloc[[-1]]
        expected_log_ret = float(np.clip(self.artifact.estimator.predict(latest_x)[0], -0.10, 0.10))
        last_close = float(self.df24["close"].iloc[-1])
        expected_price = round(last_close * float(np.exp(expected_log_ret)), 2)

        self.assertEqual(pred.as_of_date, "2026-12-22")
        self.assertEqual(pred.target_date, "2026-12-23")
        self.assertEqual(pred.currency, "INR")
        self.assertEqual(pred.unit, "per 10g")
        self.assertFalse(pred.is_actual)
        self.assertFalse(pred.beats_baseline_cv)
        self.assertFalse(pred.beats_baseline_test)
        self.assertEqual(pred.selection_scope, "best_ml_candidate_below_naive_baseline")
        self.assertEqual(pred.naive_baseline_inr_per_10g, round(last_close, 2))
        self.assertAlmostEqual(pred.ml_predicted_inr_per_10g, expected_price, places=2)
        self.assertLessEqual(pred.band_95_low_inr_per_10g, pred.band_80_low_inr_per_10g)
        self.assertLessEqual(pred.band_80_low_inr_per_10g, pred.ml_predicted_inr_per_10g)
        self.assertLessEqual(pred.ml_predicted_inr_per_10g, pred.band_80_high_inr_per_10g)
        self.assertLessEqual(pred.band_80_high_inr_per_10g, pred.band_95_high_inr_per_10g)

    def test_purity_scaling_22k_and_18k_and_invalid_purity(self) -> None:
        p24 = predict_next_day(self.df24, artifact=self.artifact, purity="24K")
        p22 = predict_next_day(self.df24, artifact=self.artifact, purity="22K")
        p18 = predict_next_day(self.df24, artifact=self.artifact, purity="18K")

        self.assertEqual(p24.purity_method, "primary_24k_model")
        self.assertEqual(p22.purity_method, "scaled_from_24k_model")
        self.assertEqual(p18.purity_method, "scaled_from_24k_model")
        self.assertAlmostEqual(
            p22.ml_predicted_inr_per_10g, p24.ml_predicted_inr_per_10g * (22 / 24), delta=0.02
        )
        self.assertAlmostEqual(
            p18.ml_predicted_inr_per_10g, p24.ml_predicted_inr_per_10g * (18 / 24), delta=0.02
        )
        with self.assertRaises(ValueError):
            predict_next_day(self.df24, artifact=self.artifact, purity="14K")

    def test_supported_horizons_and_recursive_warning(self) -> None:
        for h in SUPPORTED_HORIZONS:
            fc, info = generate_experimental_forecast(
                self.df24, horizon_days=h, artifact=self.artifact, purity="24K"
            )
            self.assertEqual(len(fc), h)
            self.assertFalse(fc["is_actual"].any())
            self.assertTrue((fc["band_95_low"] <= fc["band_80_low"]).all())
            self.assertTrue((fc["band_80_low"] <= fc["ml_predicted_inr_per_10g"]).all())
            self.assertTrue((fc["ml_predicted_inr_per_10g"] <= fc["band_80_high"]).all())
            self.assertTrue((fc["band_80_high"] <= fc["band_95_high"]).all())
            if h == 1:
                self.assertEqual(info["methodology"], "direct_one_step_projection")
            else:
                self.assertEqual(info["methodology"], "experimental_recursive_one_step")
                self.assertEqual(info["reliability_tier"], "exploratory_only_compounds_error")

        # CSV serialization check
        csv_bytes = forecast_to_csv_bytes(fc)
        self.assertIn(b"ml_predicted_inr_per_10g", csv_bytes)
        self.assertIn(b"naive_baseline_inr_per_10g", csv_bytes)

        for bad_h in (0, -5, 14, 120):
            with self.assertRaises(ValueError):
                generate_experimental_forecast(self.df24, horizon_days=bad_h, artifact=self.artifact)

    def test_invalid_inputs_and_edge_cases(self) -> None:
        # Empty DataFrame
        with self.assertRaises(ValueError):
            validate_prediction_input(pd.DataFrame())
        # Missing columns
        with self.assertRaises(ValueError):
            validate_prediction_input(pd.DataFrame({"date": ["2026-01-01"], "price": [100.0]}))
        # Too few rows
        with self.assertRaises(ValueError):
            validate_prediction_input(self.df24.tail(15))
        # Duplicate dates
        dup_df = pd.concat([self.df24.tail(25), self.df24.tail(1)], ignore_index=True)
        with self.assertRaises(ValueError):
            validate_prediction_input(dup_df)
        # NaN price
        nan_df = self.df24.tail(25).copy()
        nan_df.iloc[-1, nan_df.columns.get_loc("close")] = np.nan
        with self.assertRaises(ValueError):
            validate_prediction_input(nan_df)
        # Negative price
        neg_df = self.df24.tail(25).copy()
        neg_df.iloc[-1, neg_df.columns.get_loc("close")] = -100.0
        with self.assertRaises(ValueError):
            validate_prediction_input(neg_df)
        # Unparseable date
        bad_dt = self.df24.tail(25).copy()
        bad_dt["date"] = bad_dt["date"].astype(object)
        bad_dt.iloc[-1, bad_dt.columns.get_loc("date")] = "not-a-date"
        with self.assertRaises(ValueError):
            validate_prediction_input(bad_dt)

    def test_unsorted_valid_input_produces_identical_prediction(self) -> None:
        shuffled = self.df24.sample(frac=1.0, random_state=123).reset_index(drop=True)
        p_sorted = predict_next_day(self.df24, artifact=self.artifact)
        p_shuffled = predict_next_day(shuffled, artifact=self.artifact)
        self.assertEqual(p_sorted.target_date, p_shuffled.target_date)
        self.assertEqual(p_sorted.ml_predicted_inr_per_10g, p_shuffled.ml_predicted_inr_per_10g)


if __name__ == "__main__":
    unittest.main()
