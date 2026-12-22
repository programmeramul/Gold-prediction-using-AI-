# Phase 4 Prediction Engine Methodology & Limitations

**Module:** `utils/predictor.py`  
**Persisted model:** `models/gold_24k_best_model.joblib` (`Pipeline(StandardScaler, Ridge(alpha=50))`)  
**Metadata:** `models/gold_24k_best_model_metadata.json` (`selection_scope: "best_ml_candidate_below_naive_baseline"`)

---

## 1. Core Prediction Pipeline

1. **Artifact loading & validation (`load_validated_predictor`):**
   - Verifies both `.joblib` and metadata `.json` exist on disk.
   - Checks required metadata fields (`model_name`, `purity`, `currency`, `unit`, `feature_columns`, `metrics`, `baseline`).
   - Enforces exact feature ordering (`metadata["feature_columns"] == utils.ml.FEATURE_COLUMNS`).
   - Verifies `metrics["residual_log_std"]` is finite and strictly positive.
2. **Input validation (`validate_prediction_input`):**
   - Requires `date` and `close` columns.
   - Rejects empty frames, invalid/unparseable dates, duplicate dates, NaN/non-finite prices, zero/negative prices, and histories shorter than **`21` rows** (minimum required so trailing 20-day SMAs and rolling volatility are defined).
   - Never fabricates or interpolates missing calendar days.
3. **Next-day (1-step) prediction (`predict_next_day`):**
   - Calls `utils.ml.build_feature_frame()` to compute the exact same 11 stationary features used in Phase 3.
   - Predicts next-day log return `r_hat`, clips extreme outputs to `[-0.10, +0.10]`, and reconstructs INR/10g price via `last_close × exp(r_hat)`.
   - Always returns the **naive last-price baseline** (`naive_baseline_inr_per_10g = last_close`) alongside `ml_minus_naive_inr_per_10g`.
   - Tags every output with `is_actual = False` and `prediction_type = "experimental_next_day_projection"`.

## 2. Multi-Step Forecast Horizons (`1, 7, 30, 90` Days) & Date Generation

- **Only `1-day` ahead is directly validated against the Phase 3 hold-out test set.**
- **`7`, `30`, and `90` day horizons (`generate_experimental_forecast`)** are provided strictly as **exploratory academic demonstrations** (`methodology = "experimental_recursive_one_step"`, `reliability_tier = "exploratory_only_compounds_error"`):
  - At each step, the predicted 24K close is appended to history and `build_feature_frame()` is recomputed to predict the next step.
  - Because predicted returns replace actual future returns, **prediction error compounds at every step**, and moving-average/volatility features drift away from true market dynamics.
  - **Do not present 7-, 30-, or 90-day recursive outputs as reliable forecasts.**

### Date-Generation Audit (Calendar Days vs. Trading Days)
- `_detect_step_freq()` inspects the input history's weekend share:
  - When **≥ 15%** of input rows fall on Saturday/Sunday (true for Bhavflow daily rates, which include weekends), steps use **consecutive calendar days (`freq = "D"`)**.
  - Otherwise (weekday-only datasets such as the synthetic demo CSV), steps use Monday–Friday **business days (`freq = "B"`)**.
- **Why the 7-step example runs `2026-12-23` → `2026-12-29`:** After `2026-12-22` (Tuesday), `freq = "D"` generates **7 consecutive calendar days**: `2026-12-23` (Wed), `24` (Thu), `25` (Fri), **`26` (Sat)**, **`27` (Sun)**, `28` (Mon), and `29` (Tue).
- **Market holiday caveat:** **Weekends are included** in Bhavflow calendar-day forecasts, and **Indian market holidays (MCX/IBJA/bullion closures, plus holidays like Dec 25) are NOT modeled or excluded.** Do not treat generated future dates as verified trading sessions.

## 3. Purity Handling

- **24K** uses the saved primary model directly (`purity_method = "primary_24k_model"`).
- **22K** and **18K** scale 24K projections by exact purity ratios (`22/24`, `18/24`) and are tagged `purity_method = "scaled_from_24k_model"`. No separate independent models are used.

## 4. Gaussian-Approximated Residual Bands & Honest Caveats

- These **Gaussian-approximated residual bands** use the **measured out-of-sample 24K test-set residual log-return standard deviation** (`residual_log_std = 0.014895` from `gold_24k_best_model_metadata.json`), **not** arbitrary invented percentages:
  - `80% band (approx.)`: `exp(ln(pred) ± 1.2816 · σ_1 · √h)`
  - `95% band (approx.)`: `exp(ln(pred) ± 1.9600 · σ_1 · √h)`
- **Limitations of these bands:**
  - Assumes Gaussian, independent daily errors — **gold returns are heavy-tailed** (Phase 2 recorded `-6.61%` and `+8.25%` single-day moves, well beyond `±1.96σ`).
  - Therefore these bands are **approximate only**, **underestimate tail risk**, and are **NOT guaranteed confidence intervals**.

## 5. Key Limitations Summary

1. **Ridge does NOT beat the naive last-price baseline** (`CV RMSE ₹2,553` vs `₹2,488`; `test RMSE ₹2,020` vs `₹1,900`).
2. **No macroeconomic inputs:** Univariate price history ignores USD/INR, COMEX/LBMA spot, interest rates, import duties, and geopolitical shocks.
3. **Dataset provenance:** Trained on `320` `backfilled` rows; evaluated on `28 backfilled + 53 recorded` rows; `2025-12-09` gap remains unpopulated.
4. **Academic use only:** Outputs are experimental baselines, not financial or trading advice.
