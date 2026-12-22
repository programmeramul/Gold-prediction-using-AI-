# Phase 3 Machine Learning Model Evaluation Report

**Primary model dataset:** `data/processed/gold_24k_inr_per_10g.csv` (`423` daily observations, `2025-10-25` → `2026-12-22`, INR per 10 g)  
**Purity policy:** **24K** is the single primary modeling dataset. **22K** and **18K** are **purity-scaled views** (`22/24` and `18/24`, differing by at most `₹1` due to rounding); no separate independent ML models are trained for them because they add no additional predictive signal.  
**Target:** Next-day log return `log(close_{t+1} / close_t)`, reconstructed to INR/10g price via `base_close * exp(pred_ret)`

---

## 1. Chronological Split, Gap Policy & Provenance

| Split | Feature Date Range | Target Date Range (`next_date`) | Supervised Rows | `backfilled` | `recorded` |
| --- | --- | --- | ---: | ---: | ---: |
| **Train** | `2025-11-14` → `2026-10-01` | `2025-11-15` → `2026-10-02` | 320 (80%) | 320 (100%) | 0 |
| **Hold-out Test** | `2026-10-02` → `2026-12-21` | `2026-10-03` → `2026-12-22` | 81 (20%) | 28 (34.6%) | **53 (65.4%)** |

- **No random shuffling:** Split is strictly chronological; all 5 models were evaluated on the **exact same 81 test rows**.
- **Calendar-gap exclusion:** `2025-12-09` is missing upstream, so the single 2-day jump row **`2025-12-08 → 2025-12-10`** is flagged (`is_gap_transition = True`) and **excluded** across training, CV, and test evaluation (no fabrication or interpolation).
- **Row accounting:** `423` raw rows − `21` rolling warm-up / target-shift rows − `1` excluded gap row = **`401` strictly 1-calendar-day supervised rows** (`320` train / `81` test).
- **Data limitation:** All training data is `backfilled` (reconstructed reference prices), while 65.4% of the test set is live `recorded` — creating an unavoidable real-world regime shift.

---

## 2. Lean Feature Set (11 Stationary Predictors)

Raw lag prices (`lag_1_price..lag_3_price`) and raw SMAs (`ma_7`, `ma_14`, `ma_20`) are retained as reference columns outside `FEATURE_COLUMNS` so tree ensembles cannot make brittle splits on absolute rupee levels.

Model inputs (`FEATURE_COLUMNS`):
- Returns: `daily_pct_change`, `lag_1_ret`, `lag_2_ret`, `lag_3_ret`
- Moving-average ratios: `ma_ratio_7`, `ma_ratio_14`, `ma_ratio_20` (`close / SMA - 1`)
- Volatility: `rolling_vol_14d`, `rolling_vol_20d`
- Cyclical calendar: `dow_sin`, `dow_cos` (7-day cycle)

---

## 3. Model Comparison — 24K Gold (INR per 10 g)

Sorted by **5-fold expanding-window `TimeSeriesSplit` CV RMSE** (computed strictly inside the 320-row training window; zero gap-crossing rows).

| Model | CV RMSE (₹) | Train RMSE (₹) | Test MAE (₹) | Test RMSE (₹) | Test MAPE | Price R² | Dir. Acc. | Overfit Ratio (Test/Train) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Naive baseline (last price)** | **₹2,488** | — | **₹1,312** | **₹1,900** | **0.98%** | **0.9581** | 50.0% | — |
| **Ridge regression** *(best ML candidate)* | ₹2,553 ± ₹563 | ₹2,331 | ₹1,440 | ₹2,020 | 1.08% | 0.9527 | 42.0% | 0.866 |
| Extra trees | ₹2,575 | ₹2,222 | ₹1,347 | ₹1,943 | 1.01% | 0.9562 | 49.4% | 0.875 |
| Gradient boosting | ₹2,600 | ₹2,161 | ₹1,371 | ₹1,962 | 1.03% | 0.9554 | 49.4% | 0.908 |
| Random forest | ₹2,615 | ₹2,123 | ₹1,377 | ₹1,941 | 1.03% | 0.9563 | 48.1% | 0.914 |

### Honest Performance Verdict
1. **No ML model beat the naive last-price baseline** on either `TimeSeriesSplit` CV RMSE (`₹2,488`) or hold-out test RMSE (`₹1,900`).
2. **Why `R² ≈ 0.95+` is misleading:** Reconstructing price as `today_close × exp(predicted_return)` guarantees a high price-level `R²` simply because tomorrow's gold price sits close to today's price (`naive baseline` itself achieves `R² = 0.9581`). It does **not** prove predictive edge over a random walk.
3. **Why Ridge regression was saved:** `selection_scope` is explicitly recorded as `"best_ml_candidate_below_naive_baseline"`. Among the 4 ML algorithms, conservatively regularized `Ridge` (`alpha=50`) achieved the **lowest `TimeSeriesSplit` CV RMSE** (`₹2,553`) — **not** the best overall predictor (the naive last-price baseline remains best overall).
4. **Effect of excluding `2025-12-08 → 2025-12-10`:** Minimal numeric shift (`Ridge` CV RMSE `₹2,552.36 → ₹2,553.33`, test RMSE `₹2,019.43 → ₹2,019.89`, baseline completely unchanged).
5. **Why test RMSE (`₹1,900–₹2,020`) is lower than train RMSE (`₹2,123–₹2,331`):** Training contains extreme January/May 2026 volatility spikes (`₹174,899` peak, `+8.25%` / `-6.61%` days), whereas the Oct–Dec 2026 test window had smaller rupee swings.

---

## 4. Purity Views Policy (`24K` Primary, `22K` / `18K` Scaled)

- **24K** is the single primary modeling dataset (`models/gold_24k_best_model.joblib`).
- **22K** and **18K** are **exact purity-scaled views** (`22/24` and `18/24`, differing from `round(24K × ratio)` by at most `₹1` across all 423 rows). Relative metrics (`MAPE`, `R²`) are identical to 24K, so separate independent models are **not** saved or trained unnecessarily.

---

## 5. Feature Importance (24K Saved Ridge Model)

Normalized absolute standardized coefficients:

1. `lag_1_ret` (Lag-1 return) — `18.6%`
2. `rolling_vol_14d` (14-day volatility) — `16.3%`
3. `lag_3_ret` (Lag-3 return) — `13.4%`
4. `lag_2_ret` (Lag-2 return) — `12.7%`
5. `ma_ratio_14` (Price vs. 14-day SMA) — `12.2%`
6. `dow_cos` (Day of week cos) — `10.0%`
7. `ma_ratio_7` (Price vs. 7-day SMA) — `7.0%`
8. Remaining (`daily_pct_change`, `rolling_vol_20d`, `ma_ratio_20`, `dow_sin`) — `9.8%` combined

---

## 6. Model Persistence & Diagnostics

- **Saved model:** `models/gold_24k_best_model.joblib` (`1,746` bytes, `Pipeline(StandardScaler, Ridge(alpha=50))`)
- **Saved metadata:** `models/gold_24k_best_model_metadata.json` (`selection_scope: "best_ml_candidate_below_naive_baseline"`, `train_target_end: "2026-10-02"`, `excluded_gap_rows: 1`, feature names, train/test dates, basis counts, CV/train/test metrics, baseline comparison, disclaimer)
- **Diagnostic Plotly builders (`utils/ml.py`):**
  - `build_actual_vs_predicted_figure()`
  - `build_residual_figure()`
  - `build_feature_importance_figure()`
  - `build_model_comparison_figure()`

---

## 7. Key Academic Limitations

1. **Univariate price history cannot see macro drivers** (USD/INR, COMEX spot, RBI/Fed rates, tariffs, geopolitical news).
2. **Short sample (`402` supervised rows):** Only ~1 year of learning data, insufficient for robust hyperparameter tuning.
3. **Weak directional signal:** Consistent with financial time-series theory (near-random-walk daily returns), ML does not outperform a simple last-price benchmark on next-day gold rates here.
4. **Do not claim reliable real-world market prediction.** Treat outputs strictly as experimental academic baselines.
