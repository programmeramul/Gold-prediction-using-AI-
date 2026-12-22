"""Unit tests for Phase 2 EDA calculations and interactive Plotly visualizations."""

from __future__ import annotations

import unittest

import plotly.graph_objects as go

from utils.eda import (
    analyze_purity_relationships,
    build_monthly_comparison_plotly_figure,
    build_price_ma_plotly_figure,
    build_purity_comparison_plotly_figure,
    build_return_distribution_plotly_figure,
    build_volatility_plotly_figure,
    compare_basis_regimes,
    compute_descriptive_stats,
    compute_monthly_summary,
    compute_yearly_summary,
    detect_outliers,
    load_processed_purity_series,
    prepare_eda_frame,
)


class TestEDAModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.purity_dfs = {
            p: prepare_eda_frame(load_processed_purity_series(p))
            for p in ("24K", "22K", "18K")
        }
        cls.eda24 = cls.purity_dfs["24K"]

    def test_moving_averages_respect_min_periods(self) -> None:
        self.assertEqual(int(self.eda24["ma_7"].notna().sum()), 423 - 6)
        self.assertEqual(int(self.eda24["ma_20"].notna().sum()), 423 - 19)
        self.assertEqual(int(self.eda24["ma_50"].notna().sum()), 423 - 49)
        self.assertEqual(int(self.eda24["ma_200"].notna().sum()), 423 - 199)
        self.assertEqual(int(self.eda24["follows_gap"].sum()), 1)

    def test_descriptive_stats_across_purities(self) -> None:
        s24 = compute_descriptive_stats(self.purity_dfs["24K"])
        s22 = compute_descriptive_stats(self.purity_dfs["22K"])
        s18 = compute_descriptive_stats(self.purity_dfs["18K"])

        self.assertEqual(s24["rows"], 423)
        self.assertEqual(s24["price_min_date"], "2025-10-29")
        self.assertEqual(s24["price_max_date"], "2026-01-28")
        # Relative metrics match closely across rounded purity multiples
        self.assertAlmostEqual(s24["annualized_vol_pct"], s22["annualized_vol_pct"], places=2)
        self.assertAlmostEqual(s24["annualized_vol_pct"], s18["annualized_vol_pct"], places=2)
        self.assertLess(s18["price_mean"], s22["price_mean"])
        self.assertLess(s22["price_mean"], s24["price_mean"])

    def test_monthly_and_yearly_partial_flags(self) -> None:
        monthly = compute_monthly_summary(self.eda24)
        self.assertEqual(len(monthly), 15)
        partial_months = set(monthly.loc[monthly["is_partial"], "month"])
        self.assertEqual(partial_months, {"2025-10", "2025-12", "2026-12"})

        yearly = compute_yearly_summary(self.eda24)
        self.assertEqual(list(yearly["year"]), [2025, 2026])
        self.assertTrue(yearly["is_partial_year"].all())
        self.assertEqual(int(yearly.loc[yearly["year"] == 2025, "days_observed"].iloc[0]), 67)
        self.assertEqual(int(yearly.loc[yearly["year"] == 2026, "days_observed"].iloc[0]), 356)

    def test_outliers_flagged_without_deleting_rows(self) -> None:
        original_len = len(self.eda24)
        outliers = detect_outliers(self.eda24, z_threshold=3.0, iqr_multiplier=1.5)
        self.assertEqual(len(self.eda24), original_len)  # never mutated/deleted
        self.assertGreater(len(outliers), 0)
        extreme = outliers[outliers["return_z_score"].abs() >= 3.0]
        self.assertEqual(len(extreme), 5)
        self.assertIn("2026-05-13", set(extreme["date"]))
        self.assertEqual(int(outliers["follows_gap"].sum()), 0)

    def test_basis_comparison_and_purity_relationships(self) -> None:
        basis_df = compare_basis_regimes(self.eda24)
        counts = dict(zip(basis_df["basis"], basis_df["rows"]))
        self.assertEqual(counts, {"backfilled": 370, "recorded": 53})

        rel = analyze_purity_relationships(self.purity_dfs)
        self.assertEqual(rel["aligned_rows"], 423)
        self.assertAlmostEqual(rel["ratios"]["22K/24K"]["median"], 22 / 24, places=5)
        self.assertAlmostEqual(rel["ratios"]["18K/24K"]["median"], 18 / 24, places=5)
        self.assertLess(rel["max_daily_return_diff_pct"]["22K vs 24K"], 0.01)

    def test_plotly_figure_builders_return_valid_figures(self) -> None:
        monthly = compute_monthly_summary(self.eda24)
        outliers = detect_outliers(self.eda24)
        figs = [
            build_price_ma_plotly_figure(self.eda24),
            build_monthly_comparison_plotly_figure(monthly),
            build_return_distribution_plotly_figure(self.eda24, outliers),
            build_volatility_plotly_figure(self.eda24),
            build_purity_comparison_plotly_figure(self.purity_dfs),
        ]
        for fig in figs:
            self.assertIsInstance(fig, go.Figure)
            self.assertGreater(len(fig.data), 0)


if __name__ == "__main__":
    unittest.main()
