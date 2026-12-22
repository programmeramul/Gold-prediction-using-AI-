"""Unit tests for Phase 3 ML features, leakage prevention, CV metrics, and persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from utils.eda import load_processed_purity_series
from utils.ml import (
    FEATURE_COLUMNS,
    MODEL_OPTIONS,
    MODELS_DIR,
    build_actual_vs_predicted_figure,
    build_feature_frame,
    build_feature_importance_figure,
    build_model_comparison_figure,
    build_residual_figure,
    build_supervised_dataset,
    load_saved_model,
    save_trained_model,
    train_and_evaluate,
)


class TestPhase3ML(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df24 = load_processed_purity_series("24K")
        cls.bundle = train_and_evaluate(cls.df24, selected_models=MODEL_OPTIONS, test_size_pct=20)

    def test_feature_generation_lean_and_includes_reference_lags(self) -> None:
        feat = build_feature_frame(self.df24)
        self.assertEqual(len(FEATURE_COLUMNS), 11)
        for col in FEATURE_COLUMNS:
            self.assertIn(col, feat.columns)
        for ref_col in ("lag_1_price", "lag_2_price", "lag_3_price", "ma_7", "ma_14", "ma_20"):
            self.assertIn(ref_col, feat.columns)
            self.assertNotIn(ref_col, FEATURE_COLUMNS)

    def test_strict_no_future_leakage(self) -> None:
        modified = self.df24.copy()
        cutoff = 200
        # Shock future prices wildly; features at or before cutoff must NOT change
        modified.loc[cutoff + 1 :, "close"] = modified.loc[cutoff + 1 :, "close"] * 3.0

        f_orig = build_feature_frame(self.df24)
        f_mod = build_feature_frame(modified)
        pd_orig = f_orig.loc[:cutoff, FEATURE_COLUMNS].to_numpy(dtype=float)
        pd_mod = f_mod.loc[:cutoff, FEATURE_COLUMNS].to_numpy(dtype=float)
        np.testing.assert_allclose(pd_orig, pd_mod, equal_nan=True, rtol=1e-12, atol=1e-12)

    def test_chronological_split_and_identical_test_window_across_models(self) -> None:
        sup = build_supervised_dataset(self.df24)
        self.assertEqual(self.bundle["supervised_rows"], len(sup))
        self.assertLess(self.bundle["train_end"], self.bundle["test_start"])
        self.assertEqual(self.bundle["train_rows"] + self.bundle["test_rows"], len(sup))

        ref_dates = None
        for res in self.bundle["results"].values():
            dates = res.predictions["date"].tolist()
            if ref_dates is None:
                ref_dates = dates
            else:
                self.assertEqual(dates, ref_dates)

    def test_metrics_cv_and_baseline_honesty(self) -> None:
        self.assertIn("Naive baseline (last price)", self.bundle["leaderboard"]["Model"].tolist())
        self.assertEqual(self.bundle["test_basis_counts"], {"recorded": 53, "backfilled": 28})
        for res in self.bundle["results"].values():
            self.assertGreater(res.cv_rmse_mean, 0.0)
            self.assertGreater(res.train_rmse, 0.0)
            self.assertGreaterEqual(res.rmse, res.mae)
            self.assertGreaterEqual(res.mape, 0.0)
            self.assertGreater(res.overfit_ratio, 0.0)

    def test_model_save_and_load_round_trip(self) -> None:
        best = self.bundle["results"][self.bundle["best_ml_model"]]
        sample_x = build_supervised_dataset(self.df24)[FEATURE_COLUMNS].tail(10)
        expected_preds = best.estimator.predict(sample_x)

        with tempfile.TemporaryDirectory() as tmp:
            m_path, meta_path = save_trained_model(
                best,
                self.bundle,
                purity="24K",
                output_dir=Path(tmp),
            )
            loaded_est, loaded_meta = load_saved_model(m_path, meta_path)
            loaded_preds = loaded_est.predict(sample_x)
            np.testing.assert_allclose(expected_preds, loaded_preds, rtol=1e-12, atol=1e-12)
            self.assertEqual(loaded_meta["feature_columns"], FEATURE_COLUMNS)
            self.assertEqual(loaded_meta["model_name"], best.name)

    def test_no_supervised_sample_crosses_missing_calendar_day(self) -> None:
        sup_all = build_supervised_dataset(self.df24, exclude_gap_transitions=False)
        sup_clean = build_supervised_dataset(self.df24, exclude_gap_transitions=True)

        # Raw shift(-1) exposes the 2025-12-08 -> 2025-12-10 gap transition
        gaps_raw = sup_all[sup_all["is_gap_transition"]]
        self.assertEqual(len(gaps_raw), 1)
        self.assertEqual(gaps_raw["date"].iloc[0].strftime("%Y-%m-%d"), "2025-12-08")
        self.assertEqual(gaps_raw["next_date"].iloc[0].strftime("%Y-%m-%d"), "2025-12-10")

        # Clean supervised set must have strictly 1-calendar-day steps
        self.assertEqual(len(sup_clean), len(sup_all) - 1)
        step_days = (sup_clean["next_date"] - sup_clean["date"]).dt.days
        self.assertTrue((step_days == 1).all())
        self.assertEqual(self.bundle["excluded_gap_rows"], 1)

    def test_persisted_repo_model_artifact_loads_cleanly(self) -> None:
        m_path = MODELS_DIR / "gold_24k_best_model.joblib"
        meta_path = MODELS_DIR / "gold_24k_best_model_metadata.json"
        self.assertTrue(m_path.is_file())
        self.assertTrue(meta_path.is_file())
        est, meta = load_saved_model(m_path, meta_path)
        self.assertEqual(meta["purity"], "24K")
        self.assertEqual(meta["currency"], "INR")
        self.assertEqual(meta["selection_scope"], "best_ml_candidate_below_naive_baseline")
        self.assertIn("does NOT beat the naive", meta["selection_note"])
        self.assertEqual(meta["train_target_end"], "2026-10-02")
        self.assertEqual(meta["excluded_gap_rows"], 1)
        self.assertEqual(meta["supervised_rows"], 401)
        self.assertEqual(len(meta["feature_columns"]), len(FEATURE_COLUMNS))
        x_latest = build_supervised_dataset(self.df24)[FEATURE_COLUMNS].tail(1)
        pred = est.predict(x_latest)
        self.assertEqual(len(pred), 1)

    def test_ml_diagnostic_plotly_figures(self) -> None:
        best = self.bundle["results"][self.bundle["best_ml_model"]]
        figs = [
            build_actual_vs_predicted_figure(best),
            build_residual_figure(best),
            build_feature_importance_figure(best),
            build_model_comparison_figure(self.bundle["leaderboard"]),
        ]
        for fig in figs:
            self.assertIsInstance(fig, go.Figure)
            self.assertGreater(len(fig.data), 0)


if __name__ == "__main__":
    unittest.main()
