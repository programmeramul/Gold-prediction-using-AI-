# Academic Project Report — Indian Gold Price Prediction Using AI

**Course / Type:** Engineering Mini-Project  
**Stack:** Python 3.15 · pandas · NumPy · scikit-learn · Plotly · SQLite (`sqlite3`) · Streamlit 1.69.0

---

## 1. Problem Statement

Gold is a major investment and cultural asset in India, where prices are commonly quoted in **INR per 10 grams** across **24K, 22K, and 18K** purities. Many student demos claim high "95%+ accuracy" by shuffling time-series data, leaking future prices into training, or misinterpreting high price-level `R²`. This project builds an **honest, reproducible, leak-free end-to-end system** that collects, validates, analyzes, models, stores, and visualizes Indian gold benchmark prices — while transparently comparing machine learning models against a simple naive baseline.

## 2. Project Objectives

1. Audit and standardize real Indian gold-rate CSV/ZIP datasets into clean `24K`, `22K`, and `18K` INR/10g series without fabricating missing days.
2. Quantify trends, volatility, moving averages, outliers, and provenance (`backfilled` vs `recorded`) through reproducible EDA.
3. Evaluate four scikit-learn regressors against a naive last-price baseline using chronological splitting and `TimeSeriesSplit` cross-validation.
4. Implement a validated prediction engine supporting next-day (`1d`) and exploratory (`7d/30d/90d`) horizons with justified uncertainty approximations.
5. Persist datasets, model runs, and predictions cleanly in SQLite (`data/gold_ai.db`) with strict actual-vs-prediction separation.
6. Deliver an accessible, interactive **7-page Streamlit dashboard** ready for live academic demonstration.

## 3. Dataset Description & Limitations

| File | Role | Rows | Date Range | Unit / Currency | Nulls / Dupes |
| --- | --- | ---: | --- | --- | --- |
| `bhavflow-daily-rates.csv` | **Primary real dataset** | 423 | `2025-10-25` → `2026-12-22` | INR per 10 g | 0 / 0 |
| `archive.zip::bhavflow-daily-rates.csv` | Earlier snapshot (preserved) | 418 | `2025-10-25` → `2026-12-17` | INR per 10 g | 0 / 0 |
| `archive.zip::bhavflow-monthly-average-rates.csv` | Summary only (not for ML) | 15 | `2025-10` → `2026-12` | INR per 10 g | 0 / 0 |
| `data/sample_gold_prices.csv` | Synthetic demo (UI testing) | 2,079 | `2019-01-02` → `2026-12-21` | USD per troy oz | 0 / 0 |

**Key data quality findings:**
- **Provenance:** `bhavflow-daily-rates.csv` contains **`370` `backfilled` (87.5%)** reconstructed reference rows (`2025-10-25` → `2026-10-31`, excl. `2026-10-25`) and **`53` `recorded` (12.5%)** live-captured rows (`2026-10-25`, `2026-11-01` → `2026-12-22`). It must **not** be described as 423 independently recorded daily market observations.
- **Missing calendar date (`2025-12-09`, Tuesday):** Absent upstream in both root CSV and `archive.zip` (confirmed by monthly `days_counted = 30` for `2025-12`). Left absent — **zero fabrication or forward-fill**.
- **Archive vs. root difference:** Root CSV adds 5 newer recorded days (`2026-12-18..22`) and revises `2026-12-17` (`₹127,331` vs `₹126,314`, +₹1,017). The ZIP's 17-day mean (`₹128,534.12`) matches its bundled monthly CSV (`₹128,534`), confirming it is an older frozen snapshot.
- **Purity scaling:** `22K/24K` = `0.916660–0.916673` (`22/24`) and `18K/24K` = `0.749994–0.750006` (`18/24`) — max `₹1` difference from exact integer rounding. **24K is the primary modeling dataset**; 22K and 18K are scaled views (no city, GST, or making charges included).

## 4. Data Preprocessing & Exploratory Data Analysis

### Preprocessing (`utils/data.py`)
- Flexible schema/currency detection, strict numeric & positive-price checks, deduplication, SHA-256 checksum manifest (`data/processed/dataset_manifest.json`), and separation into `data/processed/gold_{24k,22k,18k}_inr_per_10g.csv` while keeping originals untouched.

### EDA Highlights (`utils/eda.py`, `docs/eda_findings.md`)
- **24K price statistics:** Mean **`₹145,859`**, median **`₹148,211`**, min **`₹119,875`** (`2025-10-29`), max **`₹174,899`** (`2026-01-28`), max drawdown **`-30.40%`**, annualized volatility (`√365`, 7-day calendar data) **`28.76%`**.
- **Moving average coverage:** `7d` (`417` rows), `20d` (`404`), `50d` (`374`), `200d` (`224` — ~half the ~14-month series).
- **Outliers (retained, not deleted):** `39` return-IQR outliers; **5 extreme** (`|z| >= 3.0`: `2026-01-28` `+6.43%`, `2026-01-29` `-6.61%`, `2026-01-30` `-5.76%`, `2026-03-24` `+5.53%`, `2026-05-13` `+8.25%`); `0` immediately after `2025-12-09`.
- **Partial coverage caveat:** `2025` covers only **18.4%** (`67` days); `2026` covers **97.5%** (`356` days). Partial months: `2025-10` (7/31), `2025-12` (30/31), `2026-12` (22/31).
- **`backfilled` vs `recorded`:** Backfilled avg `₹147,949` (ann. vol `28.46%`) vs recorded avg `₹131,269` (ann. vol `30.85%`) — descriptive only, **no statistical significance claim** due to different date windows and small `recorded` sample (`n = 53`).

## 5. Machine Learning Methodology (`utils/ml.py`)

- **Target:** Next-day log return `log(close_{t+1} / close_t)`, reconstructed to INR/10g price via `base_close × exp(predicted_return)`. This lets tree ensembles generalize at price highs.
- **Lean stationary feature set (11 features):** `daily_pct_change`, `lag_1_ret`, `lag_2_ret`, `lag_3_ret`, `ma_ratio_7`, `ma_ratio_14`, `ma_ratio_20`, `rolling_vol_14d`, `rolling_vol_20d`, `dow_sin`, `dow_cos`.
- **Gap exclusion & chronological split:** Excluded the single 2-day jump row across missing `2025-12-09` (`2025-12-08 → 2025-12-10`), leaving **`401` strictly 1-calendar-day supervised rows**:
  - **Train (`320` rows, 80%):** feature `2025-11-14 → 2026-10-01` (target end `2026-10-02`) — **100% `backfilled`**.
  - **Hold-out test (`81` rows, 20%):** target `2026-10-03 → 2026-12-22` — **`28 backfilled` + `53 recorded`**.
- **Leakage prevention:** Zero shuffling; `StandardScaler()` sits inside `sklearn.pipeline.Pipeline` and is fitted strictly inside each training fold of **5-fold expanding-window `TimeSeriesSplit` CV** and on `x_train` only. Confirmed by automated future-price shock test.

## 6. Ridge Regression vs. Naive Baseline & Model Comparison (24K)

| Model | 5-Fold CV RMSE | Train RMSE | Test MAE | Test RMSE | Test MAPE | Price R² | Dir. Acc. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Naive baseline (last price)** | **₹2,488** | — | **₹1,312** | **₹1,900** | **0.98%** | **0.9581** | 50.0% |
| **Ridge regression** *(saved ML candidate)* | ₹2,553 ± ₹563 | ₹2,331 | ₹1,440 | ₹2,020 | 1.08% | 0.9527 | 42.0% |
| Extra trees | ₹2,575 | ₹2,222 | ₹1,347 | ₹1,943 | 1.01% | 0.9562 | 49.4% |
| Gradient boosting | ₹2,600 | ₹2,161 | ₹1,371 | ₹1,962 | 1.03% | 0.9554 | 49.4% |
| Random forest | ₹2,615 | ₹2,123 | ₹1,377 | ₹1,941 | 1.03% | 0.9563 | 48.1% |

- **Honest result:** **No ML model beat the naive last-price baseline** on either CV RMSE (`₹2,488`) or hold-out test RMSE (`₹1,900`). Ridge (`alpha = 50`) won only 1 of 5 CV folds (Fold 1) and is saved explicitly with `selection_scope = "best_ml_candidate_below_naive_baseline"`.
- **Why `R² ≈ 0.95+` is misleading:** Reconstructing price from today's close produces high price-level `R²` even when predicting **zero** change (`naive R² = 0.9581`). It reflects strong price autocorrelation, not forecasting skill.
- **Test-slice consistency:** Ridge loses to naive by nearly the same margin on both `Test[backfilled]` (`n = 28`, `+₹115.8`) and `Test[recorded]` (`n = 53`, `+₹122.3`).
- **Saved artifact:** `models/gold_24k_best_model.joblib` + `models/gold_24k_best_model_metadata.json` (`residual_log_std = 0.014895`).

## 7. Forecasting Methodology (`utils/predictor.py`)

- **Next-day (`1d`):** Directly runs the saved 24K Ridge pipeline on the latest 20+ historical observations (`2026-12-22 → 2026-12-23`: ML **`₹124,181.92`** [`+0.28%`] vs naive **`₹123,832.00`**). `22K` (`₹113,833.43`) and `18K` (`₹93,136.44`) are derived via exact purity scaling (`22/24`, `18/24`).
- **Multi-day (`7d / 30d / 90d`):** Explicitly tagged `methodology = "experimental_recursive_one_step"` and `reliability_tier = "exploratory_only_compounds_error"`. Predicted values feed back recursively, compounding error at every step — **not reliable forecasts**.
- **Date steps:** Bhavflow data includes weekends (~28%), so steps advance by **consecutive calendar days (`freq = "D"`)**. **Indian market holidays (MCX/IBJA closures) are NOT modeled.**
- **Gaussian-approximated residual bands:** Scale `residual_log_std = 0.014895` (`±1.2816σ·√h` ≈ 80%, `±1.96σ·√h` ≈ 95%). Because gold returns are heavy-tailed, bands underestimate tail risk and are **not guaranteed confidence intervals**.

## 8. SQLite Integration (`utils/schema.sql`, `utils/db.py`)

Uses Python's built-in `sqlite3` (`data/gold_ai.db`, gitignored via `.gitignore`):
- `datasets` (`1` row) — source provenance, SHA-256, `backfilled`/`recorded` counts, missing dates.
- `historical_gold_prices` (`1,269` rows = `423 × 3`) — `UNIQUE (dataset_id, price_date, purity)`, `is_scaled_view = 0` for `24K` and `1` for `22K`/`18K`.
- `model_runs` (`1` row) — `UNIQUE (dataset_id, model_version)`, stores metrics, baseline RMSEs, and `selection_scope`.
- `predictions` (`3` seeded next-day rows) — **`CHECK (is_actual = 0)`** enforced by SQLite itself; `UNIQUE (model_run_id, as_of_date, forecast_date, horizon_days, purity)`.
- All queries use `?` parameterized placeholders, `PRAGMA foreign_keys = ON`, and atomic commit/rollback transactions. Idempotency verified across repeated `seed_database_from_project()` runs (`1 / 1,269 / 1 / 3` unchanged).

## 9. Verification & Limitations Summary

- **QA & tests:** All **41/41 unit & integration tests** pass; all **7 Streamlit pages** verified `status=ready` with `0` exceptions and `0` server warnings.
- **Limitations:** Small `~14`-month dataset (`87.5% backfilled`), missing `2025-12-09`, no exogenous macro features (USD/INR, COMEX, interest rates, tariffs), weak next-day ML signal vs naive baseline, compounding error on recursive horizons, heavy-tailed residual risk, no Indian holiday calendar, and no GST/making-charge retail modeling.

## 10. Future Scope

1. Collect **3–5+ years of live recorded** Indian benchmark + city-level retail gold prices (IBJA/MCX, GST-adjusted).
2. Add **exogenous macroeconomic features**: USD/INR exchange rate, COMEX/LBMA spot USD, US 10Y yields, RBI repo rate, crude oil, and CPI.
3. Evaluate probabilistic / direct multi-horizon models (`QuantileRegressor`, SARIMAX, LightGBM) with rolling walk-forward retraining.
4. Integrate an **Indian market holiday calendar** for trading-day forecast schedules.
5. Add automated live-data ingestion and periodic forecast-vs-actual accuracy tracking inside SQLite.
