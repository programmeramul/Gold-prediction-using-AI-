# Project Plan — Indian Gold Price Prediction Using AI

**Project location:** `C:\Users\hooli\OneDrive\Documents\Gold Prrediction using AI`  
**Academic context:** Engineering mini-project (SQLite + scikit-learn + Streamlit 1.69.0)  
**Current status:** **All 8 phases complete** — ready for college demonstration.

---

## 1. Project Audit

### 1.1 Existing Structure & Files

```text
.streamlit/config.toml         # Dark slate theme with gold accents (#B45309 primary, #FBBF24 highlights)
app_pages/
  overview.py                  # Market overview page (ECharts, KPIs, indicators, CSV export)
  models.py                    # Model comparison page (Ridge, RF, GB, Extra Trees vs naive baseline)
  forecast.py                  # Recursive multi-day forecast page (fan chart, what-if drift, export)
data/
  sample_gold_prices.csv       # Synthetic USD/oz demo dataset (2,079 rows, 2019–2026)
tests/
  test_ml_and_data.py          # 7 unittest cases for data loading, indicators, ML, forecasting
utils/
  __init__.py
  data.py                      # Local dataset discovery, CSV/ZIP loader, purity detection, indicators
  ml.py                        # Leak-free features, chronological split, 4 regressors, recursive forecast
  state.py                     # Cached loaders, formatting helpers, shared session state
archive.zip                    # Original downloaded ZIP (7,410 bytes) — PRESERVE
bhavflow-daily-rates.csv       # Original downloaded CSV (21,051 bytes) — PRESERVE
streamlit_app.py               # Entrypoint (st.navigation top bar + sidebar source controls)
requirements.txt               # Core dependencies list
README.md                      # Initial project README
LICENSE                        # MIT License (Copyright 2026 Amul M) — DO NOT MODIFY
.gitignore
.venv/                         # Python 3.15 venv — DO NOT MODIFY
.git/                          # Git repo — DO NOT MODIFY
```

### 1.2 Environment & Dependencies (`.venv`)

- **Python:** 3.15 (inside `.venv`)
- **Installed key libraries:** `streamlit 1.69.0`, `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.10.0`, `scipy 1.18.1`, `plotly 7.2.0`, `altair 6.4.0`, `pyarrow 26.0.1`, `joblib 1.6.0`, `requests 2.34.2`
- **SQLite:** Built into Python's standard library (`sqlite3`) — no extra packages needed.
- **Extra packages required:** None planned. Do not add Docker, PostgreSQL, or MongoDB.

### 1.3 Git Repository Status

- **Branch:** `main` tracking `origin/main`
- **Remote:** `https://github.com/programmeramul/Gold-prediction-using-AI-.git`
- **Latest commit:** `c13e856 Initial commit` (`LICENSE` only)
- **Working tree:** All newly created app files and downloaded datasets (`bhavflow-daily-rates.csv`, `archive.zip`) are untracked. Nothing has been pushed.

### 1.4 Dataset Inspection Summary

> **Note:** Your downloaded files (`bhavflow-daily-rates.csv` and `archive.zip`) are currently at the **project root**, not inside `data/`. Only `sample_gold_prices.csv` is inside `data/`. Original files were preserved in place.

| Dataset | Location | Rows | Date Coverage | Currency / Unit | Purity Columns | Nulls / Dupes | Missing Days | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`bhavflow-daily-rates.csv`** | Project root | 423 | `2025-10-25` → `2026-12-22` | INR per 10 g | 24K, 22K, 18K (+ Silver 999 INR/kg) | 0 / 0 | 1 calendar day (`2025-12-09`) | **Best dataset for training.** 370 `backfilled`, 53 `recorded`. |
| **`archive.zip::bhavflow-daily-rates.csv`** | Inside `archive.zip` | 418 | `2025-10-25` → `2026-12-17` | INR per 10 g | 24K, 22K, 18K (+ Silver 999 INR/kg) | 0 / 0 | 1 calendar day (`2025-12-09`) | Older snapshot: lacks `2026-12-18`–`2026-12-22`; differs on `2026-12-17` (`126,314` vs `127,331` in root CSV). |
| **`archive.zip::bhavflow-monthly-average-rates.csv`** | Inside `archive.zip` | 15 | `2025-10` → `2026-12` | INR per 10 g | 24K, 22K, 18K (+ Silver 999 INR/kg) | 0 / 0 | Partial boundary months (`7` and `17` days) | Summary only — too small for ML training. |
| **`data/sample_gold_prices.csv`** | `data/` | 2,079 | `2019-01-02` → `2026-12-21` | USD per troy oz | Unspecified | 0 / 0 | 0 business days | **Synthetic demo data** — UI testing only. |

**Key Data Verification Findings:**
1. **Purity scaling check:** In `bhavflow-daily-rates.csv`, `22K / 24K` is always `0.916660–0.916673` (`22/24 = 0.916667`), and `18K / 24K` is always `0.749994–0.750006` (`18/24 = 0.750000`). Thus 22K and 18K are exact integer-rounded purity multiples of 24K, **not** independent retail jeweler quotes.
2. **Retail vs. benchmark caveat:** There is no city, jeweler, GST (3%), or making-charge breakdown. Per Bhavflow's public platform documentation, `recorded` = captured live by automated jobs, while `backfilled` = reconstructed from historical daily reference data. Do not present these as city-level retail jewellery prices.
3. **Training suitability:** Root `bhavflow-daily-rates.csv` is the primary real dataset (~14 months, 423 daily rows). Train primarily on **24K** (relative returns, R², and MAPE for 22K/18K are mathematically identical to 24K up to rounding), while still offering **24K, 22K, and 18K** separately for display/export.
4. **Licensing / attribution:** No LICENSE/metadata file was included inside `archive.zip`; document Bhavflow as the downloaded open-data source in Phase 1 and verify attribution terms before publishing publicly.

### 1.5 Current Implementation Audit

- **Already implemented & working (verified earlier):**
  - Core project layout, dark slate + gold `.streamlit/config.toml` theme.
  - Synthetic demo generator, leak-free lag/MA/volatility/RSI feature engineering, chronological train/test split, 4 scikit-learn models + naive last-price baseline, recursive multi-day forecasting with empirical 80%/95% intervals.
  - 7 passing unit tests (`tests/test_ml_and_data.py`, zero warnings after pandas 3.x fixes).
  - Live Streamlit Agent API verification passed for `overview`, `models`, and `forecast` (prior to the partial `utils/` update noted below).
- **Partially updated / currently out of sync (must fix in Phase 1 / Phase 6):**
  - Just before the planning brief arrived, `utils/data.py`, `utils/ml.py`, and `utils/state.py` were updated for multi-purity/INR discovery (`get_active_dataset()` now returns a 4-tuple with `DatasetMetadata`, and `get_cached_sample_data()` returns a 2-tuple).
  - `streamlit_app.py` and `app_pages/*.py` still expect the previous 3-tuple / DataFrame-only signatures and `$`/USD formatting. **No further code edits will be made until Phase 1 is approved.**
- **Incomplete / not yet built:**
  - Formal Phase 1 dataset report & cleaned exported CSVs (`data/processed/`).
  - Dedicated EDA module (`utils/eda.py`) & Exploratory Data Analysis page (monthly/yearly comparisons, distributions, outliers).
  - Saved model persistence (`joblib` under `models/`).
  - Explicit 1-day / 7-day / 30-day / 90-day forecast presets + dedicated validation tests.
  - SQLite persistence (`utils/db.py` + schema + tests).
  - Full 7-page dashboard (`Market Overview`, `Historical Gold Prices`, `Exploratory Data Analysis`, `AI Model Comparison`, `Gold Price Prediction`, `Prediction History`, `About the Project`).
  - Academic documentation package (architecture diagram, viva Q&A, presentation outline).
- **Do not modify:** `.git/`, `.venv/`, `LICENSE`, `archive.zip`, root `bhavflow-daily-rates.csv`, and original `data/sample_gold_prices.csv`.

---

## 2. Phased Development Roadmap

### Dependency Map

```mermaid
flowchart LR
    P1["Phase 1: Data Engineering"] --> P2["Phase 2: EDA"]
    P1 --> P3["Phase 3: ML Development"]
    P3 --> P4["Phase 4: Prediction Engine"]
    P1 --> P5["Phase 5: SQLite Database"]
    P3 --> P5
    P4 --> P5
    P2 --> P6["Phase 6: 7-Page Dashboard"]
    P4 --> P6
    P5 --> P6
    P6 --> P7["Phase 7: Integration & QA"]
    P7 --> P8["Phase 8: Docs & Viva Prep"]
```

### Phase Summary Table

| Phase | Name | Dependencies | Complexity | Status |
| --- | --- | --- | --- | --- |
| 1 | Dataset Research & Data Engineering | None | Medium | **Complete** |
| 2 | Exploratory Data Analysis (EDA) | Phase 1 | Low–Medium | **Complete** |
| 3 | Machine Learning Development | Phase 1 | Medium | **Complete** |
| 4 | Prediction Engine | Phase 3 | Medium | **Complete** |
| 5 | SQLite Database Integration | Phases 1, 3, 4 | Medium | **Complete** |
| 6 | Streamlit 7-Page Dashboard | Phases 2, 4, 5 | High | **Complete** |
| 7 | Integration & Quality Assurance | Phase 6 | Medium | **Complete** |
| 8 | Documentation & Academic Presentation | Phase 7 | Low–Medium | **Complete** |

---

### Phase 1: Dataset Research and Data Engineering — **COMPLETE**
- **Objective:** Finalize verified Indian gold-price preprocessing, keep originals untouched, and resolve the `utils/` ↔ entrypoint signature sync.
- **Completed Deliverables:**
  - `docs/dataset_report.md` — Full forensic dataset report (coverage, `backfilled` vs `recorded` breakdown by month, `2025-12-09` gap investigation, `archive.zip` vs root CSV `2026-12-17` diff & monthly mean cross-check, purity scaling proof, limitations).
  - `data/processed/gold_24k_inr_per_10g.csv` (423 rows, `INR per 10g`).
  - `data/processed/gold_22k_inr_per_10g.csv` (423 rows, `INR per 10g`).
  - `data/processed/gold_18k_inr_per_10g.csv` (423 rows, `INR per 10g`).
  - `data/processed/dataset_manifest.json` (SHA-256 checksums, gap list, `basis_counts`, purity ratios, `fabricated_rows: 0`, limitations).
  - `utils/data.py` — Fixed purity column regex (`gold24_inr_per_10g`), added `price_inr_per_10g` & metadata column support, added `export_processed_purity_datasets()` with SHA-256 tracking.
  - `streamlit_app.py`, `app_pages/overview.py`, `app_pages/models.py`, `app_pages/forecast.py` — Synced `DatasetMetadata` 4-tuple signatures, INR (`₹`) formatting, local dataset & `24K/22K/18K` selector, and `backfilled` vs `recorded` provenance display (without Phase 6 redesign).
  - `tests/test_ml_and_data.py` — Expanded to 11 unit tests covering discovery, metadata, purity ratios, `basis` counts, `2025-12-09` gap preservation, ZIP reading, and processed outputs.
- **Verification Results:**
  - Unit tests: **11/11 passed in 0.572s** (zero warnings).
  - Live Streamlit Agent API smoke check: `overview (24K)`, `overview (22K)`, `models (22K)`, and `forecast (22K)` all returned `status=ready` with **0 exceptions** (`₹123,832` 24K / `₹113,513` 22K latest close; identical `-0.17%` 30d change, `-19.98%` 1y change, and `24.3%` volatility). Fixed minor `selected_purity` default/session-state warning in `streamlit_app.py`.
- **Acceptance Criteria:**
  - [x] Primary candidate (`bhavflow-daily-rates.csv`) verified and documented.
  - [x] `370 backfilled` vs `53 recorded` records clearly distinguished and limitations documented.
  - [x] `2025-12-09` missing date investigated without fabricating a replacement.
  - [x] Root CSV vs `archive.zip` difference (`2026-12-17` + 5 extra days) investigated and cross-checked against monthly CSV.
  - [x] 24K, 22K, and 18K standardized in INR per 10 g under `data/processed/`.
  - [x] All original CSV/ZIP files preserved untouched (SHA-256 recorded in manifest).
  - [x] `DatasetMetadata` signature mismatch fixed; existing 3-page dashboard works.
  - [x] All relevant tests pass.
- **Dependencies:** None. **Complexity:** Medium.

### Phase 2: Exploratory Data Analysis — **COMPLETE**
- **Objective:** Quantify and summarize Indian gold-price behavior across time.
- **Completed Deliverables:**
  - `utils/eda.py` — Pure EDA module supporting separate `24K`, `22K`, and `18K` analysis: daily % returns, log returns, strict 7/20/50/200-day SMAs, rolling 14/30-day annualized volatility (`√365` for 7-day calendar series), non-destructive IQR/z-score outlier detection, partial-month/year flagging, `backfilled` vs `recorded` descriptive comparison, purity relationship matrix, and 5 dark-navy-and-gold interactive Plotly figure builders.
  - `docs/eda_findings.md` — Complete report of real computed statistics for `24K`/`22K`/`18K`, MA coverage, monthly/yearly trends with partial-period flags, 39 flagged return outliers (5 with `|z| >= 3.0`, 0 following `2025-12-09`), `backfilled` vs `recorded` comparison (no significance claims), and 423-row limitations.
  - `tests/test_eda.py` — 6 unit tests covering MA `min_periods`, multi-purity stats, partial flags, non-destructive outlier detection, basis/purity checks, and all 5 Plotly figures.
- **Verification Results:**
  - Full test suite (`tests/test_ml_and_data.py` + `tests/test_eda.py`): **17/17 passed in 1.284s** (zero warnings).
  - Existing Streamlit dashboard architecture preserved untouched (Plotly builders ready for Phase 6 EDA page integration).
- **Acceptance Criteria:**
  - [x] `24K`, `22K`, and `18K` analyzed separately from cleaned Phase 1 CSVs.
  - [x] Daily % returns, 7/20/50/200-day SMAs, and rolling volatility computed.
  - [x] Outliers flagged without deleting genuine price movements.
  - [x] Partial months (`2025-10`, `2025-12`, `2026-12`) and partial years (`2025`: 18.4%, `2026`: 97.5%) flagged explicitly.
  - [x] `backfilled` vs `recorded` distinguished with no unfounded significance claims.
  - [x] Interactive Plotly visualizations created and verified.
  - [x] All tests pass with zero fabricated observations.
- **Dependencies:** Phase 1. **Complexity:** Low–Medium.

### Phase 3: Machine Learning Development — **COMPLETE**
- **Objective:** Train, compare, and persist leak-free scikit-learn models on verified 24K (plus separate 22K/18K runs) INR/10g data.
- **Completed Deliverables:**
  - `utils/ml.py` — Lean 11-feature stationary set (`daily_pct_change`, `lag_1..3_ret`, `ma_ratio_7/14/20`, `rolling_vol_14d/20d`, cyclical `dow_sin/cos`). Excludes calendar-gap crossings (`2025-12-08 → 2025-12-10`, `excluded_gap_rows = 1`) consistently across train/CV/test → **`401` strictly 1-calendar-day supervised rows** (`320` train / `81` test). Added 5-fold expanding-window `TimeSeriesSplit` CV, train/test overfitting diagnostics, `save_trained_model()` / `load_saved_model()` (`joblib`) with `selection_scope` and `train_target_end`, and 4 diagnostic Plotly builders.
  - `models/gold_24k_best_model.joblib` (`Pipeline(StandardScaler, Ridge(alpha=50))`) + `models/gold_24k_best_model_metadata.json` (`selection_scope: "best_ml_candidate_below_naive_baseline"`).
  - `docs/model_evaluation.md` & `docs/phase3_review.md` — Honest evaluation & independent audit identifying **24K as primary model dataset** and **22K/18K as scaled purity views** (`22/24`, `18/24`).
  - `tests/test_phase3_ml.py` — 8 unit tests including gap-row exclusion (`(next_date - date) == 1 day`), strict no-future-leakage shock test, metadata `selection_scope` / `train_target_end`, and `joblib` round-trip.
- **Key Honest Results (24K, 401 rows: 320 train / 81 hold-out test):**
  - **Naive baseline (last price):** CV RMSE **`₹2,488`** | Test MAE **`₹1,312`** | Test RMSE **`₹1,900`** | MAPE **`0.98%`** | Price R² **`0.9581`**
  - **Ridge regression** *(best ML candidate; below baseline)*: CV RMSE `₹2,553 ± ₹563` | Test MAE `₹1,440` | Test RMSE `₹2,020` | MAPE `1.08%` | Price R² `0.9527` | Dir. acc. `42.0%`
  - **Extra trees / Gradient boosting / Random forest:** CV RMSE `₹2,575` / `₹2,600` / `₹2,615` — **none beat the naive baseline.**
- **Verification Results:**
  - Full test suite (`test_ml_and_data` + `test_eda` + `test_phase3_ml`): **25/25 passed in 2.736s** (zero warnings).
  - Unrelated dashboard pages left untouched.
- **Acceptance Criteria:**
  - [x] `24K` primary model dataset; `22K` and `18K` documented as purity-scaled views.
  - [x] Strict chronological split, zero shuffling, calendar-gap row excluded (`2025-12-08 → 2025-12-10`), leakage prevented and tested.
  - [x] Lean 11-feature engineering justified for ~423-row sample.
  - [x] All 4 regressors + naive baseline compared on identical 81 test rows with `TimeSeriesSplit` CV.
  - [x] Honest performance reporting (`selection_scope: "best_ml_candidate_below_naive_baseline"`; high price `R²` explained).
  - [x] Best CV-validated ML model saved and reload-verified with `joblib` + metadata JSON (`train_target_end: "2026-10-02"`).
  - [x] All 25 tests pass.
- **Dependencies:** Phase 1. **Complexity:** Medium.

### Phase 4: Prediction Engine — **COMPLETE**
- **Objective:** Produce reproducible experimental forecasts with honest uncertainty estimates from the saved 24K Ridge model and naive baseline.
- **Completed Deliverables:**
  - `utils/predictor.py` — Validates saved `.joblib` model + metadata schema/feature ordering, validates input dates/prices/gaps without fabricating data, implements direct next-day prediction (`predict_next_day`), exploratory configurable horizons (`1, 7, 30, 90` days via `generate_experimental_forecast`, explicitly tagged `experimental_recursive_one_step` / `exploratory_only_compounds_error` for `h > 1`), exact `22K`/`18K` purity scaling from `24K`, naive baseline pairing on every output, **Gaussian-approximated residual bands** (`residual_log_std = 0.014895`, approximate — not guaranteed confidence intervals), explicit calendar-day (`freq="D"`) vs weekday (`freq="B"`) metadata (`indian_holidays_considered=False`), and CSV export helper.
  - `docs/prediction_methodology.md` — Documents validation pipeline, calendar-day date-generation audit (`2026-12-23` → `2026-12-29` includes Sat/Sun/Dec 25; no Indian holiday calendar), direct vs recursive horizon caveats, purity scaling, Gaussian-approximated residual band limitations (heavy tails), and honest baseline verdict.
  - `tests/test_phase4_predictor.py` — 6 unit tests covering artifact loading & bad metadata, exact formula match vs saved estimator, purity scaling & invalid purity, all 4 horizons + invalid horizons + CSV export, invalid input edge cases (empty, missing cols, `<21` rows, duplicates, NaN, negative, unparseable date), and unsorted-input invariance.
- **Example Output (`24K`, as of `2026-12-22`, INR/10g):**
  - **Next-day (`2026-12-23`):** ML `₹124,181.92` (`+0.28%`, `+₹349.92` vs naive) | Naive baseline `₹123,832.00` | Approx. 80% band `₹121,833.84 – ₹126,575.26` | Approx. 95% band `₹120,608.94 – ₹127,860.75` (`is_actual=False`, `selection_scope="best_ml_candidate_below_naive_baseline"`).
- **Verification Results:**
  - Complete test suite (`test_ml_and_data` + `test_eda` + `test_phase3_ml` + `test_phase4_predictor`): **31/31 passed in 3.720s** (zero warnings).
- **Acceptance Criteria:**
  - [x] Uses persisted 24K Ridge model + metadata JSON.
  - [x] Next-day prediction uses exact Phase 3 feature pipeline.
  - [x] Multi-day horizons (`1/7/30/90`) explicitly labelled as exploratory recursive iterations (not reliable).
  - [x] Naive last-price baseline returned alongside every prediction in INR per 10 g.
  - [x] Predictions clearly flagged `is_actual=False` with Gaussian-approximated residual bands & heavy-tail caveats.
  - [x] Forecast date-step behavior documented (calendar days `freq="D"` incl. weekends for Bhavflow; no Indian holiday calendar).
  - [x] Complete input/model validation + automated tests pass.
- **Dependencies:** Phase 3. **Complexity:** Medium.

### Phase 5: SQLite Database Integration — **COMPLETE**
- **Objective:** Persist dataset metadata, historical market observations, model runs, and prediction history locally using Python's built-in `sqlite3`.
- **Completed Deliverables:**
  - `utils/schema.sql` — Normalized 4-table schema (`datasets`, `historical_gold_prices`, `model_runs`, `predictions`) with `PRAGMA foreign_keys = ON`, `UNIQUE` duplicate-prevention constraints, `CHECK (is_actual = 0)` guardrail on `predictions`, and `snake_case` naming with `id` primary keys (passed `database-schema-validator` policy checks).
  - `utils/db.py` — Reusable stdlib `sqlite3` module with parameterized queries, atomic commit/rollback transactions, `DatabaseError` handling, full CRUD helpers, `seed_database_from_project()`, and strict separation of historical observations vs. predictions.
  - `data/gold_ai.db` — Seeded local SQLite database (`1` dataset, `1,269` historical rows = `423 × 3` purities with `24K` `is_scaled_view=0` and `22K`/`18K` `is_scaled_view=1`, `1` model run `phase3-ridge-v1`, `3` next-day predictions for `2026-12-23` with `is_actual=0`).
  - `docs/database_schema.md` — ER diagram, constraints, security/transaction notes, and schema architecture.
  - `tests/test_db.py` — 5 unit tests covering schema creation, CRUD & duplicate prevention, actual-vs-prediction separation (`CHECK (is_actual = 0)`), missing/invalid DB error handling, and idempotent seeding (caught and fixed `ambiguous column name: purity` SQL alias bug in `query_predictions()`).
- **Verification Results:**
  - Complete test suite (`test_ml_and_data` + `test_eda` + `test_phase3_ml` + `test_phase4_predictor` + `test_db`): **36/36 passed** (zero warnings).
- **Acceptance Criteria:**
  - [x] Built-in `sqlite3` only (no PostgreSQL, MongoDB, Docker, or extra packages).
  - [x] Actual market prices strictly separated from predictions (`CHECK (is_actual = 0)`).
  - [x] `24K` primary vs `22K`/`18K` scaled views (`is_scaled_view`, `purity_method`).
  - [x] Duplicate historical & prediction rows prevented via `UNIQUE` constraints.
  - [x] Parameterized SQL queries & safe transaction rollback implemented.
  - [x] All 36 tests pass.
- **Dependencies:** Phases 1, 3, 4. **Complexity:** Medium.

### Phase 6: Streamlit Dashboard Development — **COMPLETE**
- **Objective:** Deliver the complete 7-page dark navy & gold Streamlit 1.69.0 dashboard with sidebar navigation, reusing all Phase 1–5 modules without retraining the saved model.
- **Completed Deliverables:**
  - `utils/state.py` — Added cached resource/data helpers (`get_cached_predictor`, `get_cached_processed_purities`, `get_cached_manifest`, zero-retraining `get_cached_saved_ridge_diagnostics`, read-only DB counters) and `data_is_uploaded` isolation tracking.
  - `streamlit_app.py` — 7-page grouped sidebar `st.navigation`, shared local/upload data controls (uploads strictly isolated in memory from originals and SQLite), purity switcher, provenance & SQLite status footer.
  - `app_pages/overview.py` — KPIs with sparklines, Plotly price + SMA chart, 24K/22K/18K snapshot table, saved next-day ML vs naive preview (`is_actual=0`).
  - `app_pages/historical.py` — 24K/22K/18K overlay chart, date + `basis` filters, `view_type` scaling labels, `2025-12-09` missing-date callout, CSV export.
  - `app_pages/eda.py` — All 5 Phase 2 Plotly builders, purity switcher, partial-year coverage & `backfilled` vs `recorded` descriptive tables, non-destructive outlier expander.
  - `app_pages/models.py` — Zero-retraining saved 24K Ridge evaluation vs naive baseline (`selection_scope`, `R²` caveat, 3 Plotly diagnostics), plus optional read-only in-memory 4-model comparison button.
  - `app_pages/forecast.py` — Working next-day & exploratory `1/7/30/90`-day forecast demo with Plotly fan chart, Gaussian-approximated residual bands, calendar-day/holiday caveat, CSV export, and explicit idempotent SQLite save button (disabled for uploaded CSVs & non-INR demo data).
  - `app_pages/history.py` — Read-only SQLite explorer (`predictions`, `model_runs`, `datasets`) with purity/horizon/as-of filters and CSV export.
  - `app_pages/about.py` — Architecture Mermaid flowchart, dataset provenance, honest ML summary, limitations, and academic disclaimer.
- **Verification Results:**
  - `py_compile` passed for all 9 dashboard files.
  - Live headless Streamlit Agent API check: **all 7 pages `status=ready`, 0 exceptions, 0 server warnings** (tested `historical basis=recorded`, `eda purity=22K`, `forecast 22K 1d/30d/90d`, and optional 4-model comparison button; fixed `default=90` → `default=120` in `app_pages/forecast.py`).
  - Full unit test suite: **36/36 passed in 4.473s**.
  - `data/gold_ai.db` SHA-256 unchanged (`9C66A2FC46815AA89DB3642603FCE9AB0708BAEDDB9D26BF92C83BADB53837E1`).
- **Acceptance Criteria:**
  - [x] All 7 pages implemented with sidebar navigation & dark navy/gold theme.
  - [x] Reuses Phase 1–5 modules and saved `24K` Ridge model (zero retraining on load).
  - [x] Historical actual/reference data clearly separated from predictions (`is_actual=0`).
  - [x] Uploaded CSVs kept isolated from originals and SQLite.
  - [x] Prediction saving requires explicit button click and is idempotent.
  - [x] Forecast uncertainty & limitations displayed honestly.
  - [x] All 7 pages and all 36 tests pass.
- **Dependencies:** Phases 2, 4, 5. **Complexity:** High.

### Phase 7: Integration and Quality Assurance — **COMPLETE**
- **Objective:** Verify the complete 7-page application end to end before academic presentation.
- **Completed Deliverables:**
  - `tests/test_phase7_integration.py` — 5 end-to-end integration tests covering full seed→predict→save→re-save idempotency across `1/7/30/90`d horizons, CSV upload error handling & DB isolation, purity scaling & EDA alignment, real SQLite/model integrity, and temp-copy reseed safety.
  - `docs/phase7_qa_report.md` — Full 10-point QA matrix, honest findings (including `₹0.36` reverse-scaling rounding bug caught & fixed in `app_pages/forecast.py` and SQLite header-counter note), checksum table, and 5-minute student demonstration checklist.
- **Bug Fixed During QA:**
  - `app_pages/forecast.py` now reads primary `24K` directly from `get_cached_processed_purities()["24K"]` for `bhavflow-daily-rates.csv` instead of reverse-multiplying integer-rounded `22K`/`18K` values (verified exact `₹123,832.00` / `₹124,181.92`).
- **Verification Results:**
  - Full automated suite (`test_db`, `test_eda`, `test_ml_and_data`, `test_phase3_ml`, `test_phase4_predictor`, `test_phase7_integration`): **41/41 passed in 11.750s**.
  - Live headless Streamlit Agent API audit across all 7 pages, purities (`24K/22K/18K`), `basis` filters (`All/backfilled/recorded`), forecast horizons (`1/7/30/90`), `Upload CSV` switch, and Mermaid diagram: **all `status=ready`, 0 exceptions, 0 server warnings**.
  - Models, original CSV/ZIP datasets bit-for-bit unchanged; SQLite DB rows (`1 / 1,269 / 1 / 3`) and prediction values completely unchanged.
- **Acceptance Criteria:**
  - [x] All 7 pages and controls verified live.
  - [x] All 41 tests pass.
  - [x] QA report and student demo checklist delivered.
  - [x] Known limitations documented honestly (incl. browser visual check note).
- **Dependencies:** Phase 6. **Complexity:** Medium.

### Phase 8: Documentation and Academic Presentation — **COMPLETE**
- **Objective:** Deliver clear, viva-ready, honest documentation and presentation materials for tomorrow's college evaluation.
- **Completed Deliverables:**
  - `README.md` — Project overview, objectives, tech stack, Mermaid architecture diagram, folder structure, exact Windows PowerShell install/run/stop/restart commands, and troubleshooting.
  - `docs/academic_project_report.md` — Full academic report (problem statement, objectives, dataset & limitations, preprocessing & EDA, ML methodology, honest Ridge vs naive comparison, forecasting methodology, SQLite schema/safety, results, limitations, future scope).
  - `docs/teacher_demo_guide.md` — 5-minute demonstration script, plain-English ML/forecast explanations, 7-page walkthrough, 12 viva Q&As, and Windows commands.
  - `docs/presentation_slides.md` — Concise 10-slide academic presentation deck with Mermaid architecture, actual verified tables, honest baseline verdict, and optional screenshot placeholders.
- **Verification Results:**
  - Existing **41-test suite** passed cleanly (zero code/model/DB modifications; zero commits or pushes).
- **Acceptance Criteria:**
  - [x] All documentation grounded in verified actual results (zero exaggerated accuracy).
  - [x] Exact Windows PowerShell commands, stop/restart, and troubleshooting included.
  - [x] Saved model, forecasting methodology, datasets, and SQLite records untouched.
  - [x] Ready for live academic demonstration.
- **Dependencies:** Phase 7. **Complexity:** Low–Medium.

---

## 3. Working Rules & Outstanding Issues

- **Rules:** One phase at a time; wait for approval/gate check before moving forward; preserve `.git`, `.venv`, `LICENSE`, and original datasets; no fabrication; no Docker/Postgres/Mongo; never push to GitHub without explicit permission; concise phase reports covering *what, why, files changed, how to test, presentation takeaways, acceptance status*.
- **Open issues / caveats carried forward:**
  1. Confirm attribution/license wording for Bhavflow data in academic documentation before publishing publicly (no license file was bundled inside `archive.zip`).
  2. `bhavflow-daily-rates.csv` contains **423 rows** (~14 months), of which **370 (87.5%) are `backfilled`** reconstructed reference prices and only **53 (12.5%) are live `recorded`**. Highlight this transparently during EDA, ML evaluation, and 90-day forecasting.
  3. Calendar date **`2025-12-09`** remains absent upstream — never forward-fill or fabricate it silently in downstream phases.
  4. Note for Phase 3: because `22K` and `18K` are exact linear multiples of `24K`, model comparisons should emphasize `24K` (or show clearly why relative metrics match across purities).
  5. Note for Phase 1 follow-up cleanup: original `bhavflow-daily-rates.csv` and `archive.zip` remain preserved at project root as downloaded.
  6. Note for Phase 7: re-verify `selected_purity` widget warning is gone in the full QA run.
