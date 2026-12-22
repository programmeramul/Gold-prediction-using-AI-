# Presentation Deck — Indian Gold Price Prediction Using AI

*(10 concise academic slides — ready for PowerPoint/Google Slides transfer. Optional browser screenshots can be placed on Slides 7–8 during rehearsal.)*

---

## Slide 1 — Title
- **Title:** Indian Gold Price Prediction Using AI
- **Subtitle:** Leak-Free Time-Series Analysis, ML Benchmarking, SQLite Persistence & Interactive Dashboard
- **Presenter:** Amul M | Engineering Mini-Project
- **Speaker note:** Frame this as a rigorous, honest engineering pipeline — not a "get-rich-quick" market predictor.

---

## Slide 2 — Problem Statement & Objectives
- **Problem:** Student price-prediction demos often suffer from data leakage (random shuffling), misleading `R²`, fabricated missing dates, and mixing forecasts with actuals.
- **Objectives:**
  1. Validate & standardize real Indian gold rates (`INR per 10 g`).
  2. Perform honest EDA across `24K`, `22K`, and `18K` purities.
  3. Compare 4 ML regressors vs. a naive last-price baseline chronologically.
  4. Persist historical data, runs, and predictions safely in SQLite.
  5. Deliver a 7-page interactive Streamlit dashboard.

---

## Slide 3 — System Architecture
```mermaid
flowchart LR
    A["Raw CSV/ZIP\n(Preserved)"] --> B["Validation & Purity\nSeparation"]
    B --> C["EDA + Plotly\n(5 Charts)"]
    B --> D["Leak-Free ML\nTimeSeriesSplit CV"]
    D --> E["Saved 24K Ridge\n(joblib)"]
    E --> F["Prediction Engine\n(1/7/30/90d)"]
    B --> G["SQLite DB\n(CHECK is_actual=0)"]
    F --> G
    C --> H["7-Page Streamlit\nDashboard"]
    F --> H
    G --> H
```
- **Stack:** Python 3.15 · pandas · scikit-learn · Plotly · SQLite (`sqlite3`) · Streamlit 1.69.0

---

## Slide 4 — Dataset & Data Quality Audit
- **Primary source:** `bhavflow-daily-rates.csv` (`423` daily rows, `2025-10-25` → `2026-12-22`, INR per 10 g)
- **Provenance:**
  - **`370` `backfilled` (87.5%)** — reconstructed reference prices
  - **`53` `recorded` (12.5%)** — live-captured records
- **Missing day:** `2025-12-09` (Tuesday) — kept absent, **zero fabrication**
- **Archive diff:** Root CSV adds 5 newer days (`2026-12-18..22`) vs `archive.zip` (`418` rows)
- **Purity check:** `22K` (`22/24`) & `18K` (`18/24`) are exact rounded multiples of `24K` (max `₹1` diff)

---

## Slide 5 — Exploratory Data Analysis Highlights
- **24K price range:** Min **`₹119,875`** (`2025-10-29`) → Peak **`₹174,899`** (`2026-01-28`) → Latest **`₹123,832`** (`2026-12-22`)
- **Risk metrics:** Annualized volatility **`28.76%`** (`√365`), max drawdown **`-30.40%`**
- **Outliers retained:** `39` IQR-flagged; `5` extreme (`|z| >= 3.0`, incl. `2026-01-28..30` cluster and `2026-05-13` `+8.25%`)
- **Coverage caveat:** `2025` covers only **18.4%** (`67` days); `2026` covers **97.5%** (`356` days)

---

## Slide 6 — Machine Learning Methodology
- **Target:** Next-day **log return** (reconstructed via `base_close × exp(r)` so tree models don't cap at highs)
- **11 lean stationary features:** `daily_pct_change`, `lag_1..3_ret`, `ma_ratio_7/14/20`, `rolling_vol_14d/20d`, `dow_sin`, `dow_cos`
- **Gap policy:** Excluded single 2-day jump row (`2025-12-08 → 2025-12-10`) → **`401` clean rows**
- **Chronological split (zero shuffling):**
  - **Train (`320`):** `2025-11-15 → 2026-10-02` (100% `backfilled`)
  - **Test (`81`):** `2026-10-03 → 2026-12-22` (`28 backfilled + 53 recorded`)
- **Validation:** 5-fold expanding-window `TimeSeriesSplit` CV; `StandardScaler` inside `Pipeline`

---

## Slide 7 — Actual Results: ML vs. Naive Baseline (24K)

| Model | CV RMSE | Test MAE | Test RMSE | MAPE | Price R² | Dir. Acc. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Naive baseline (last price)** | **₹2,488** | **₹1,312** | **₹1,900** | **0.98%** | **0.9581** | 50.0% |
| **Ridge regression** *(saved ML)* | ₹2,553 | ₹1,440 | ₹2,020 | 1.08% | 0.9527 | 42.0% |
| Extra trees | ₹2,575 | ₹1,347 | ₹1,943 | 1.01% | 0.9562 | 49.4% |
| Gradient boosting | ₹2,600 | ₹1,371 | ₹1,962 | 1.03% | 0.9554 | 49.4% |
| Random forest | ₹2,615 | ₹1,377 | ₹1,941 | 1.03% | 0.9563 | 48.1% |

- **Key takeaway:** **No ML model beat the naive baseline.** High `R²` (`0.95+`) is caused by anchoring on today's price, not predictive skill.
- *(Optional screenshot slot: `Model comparison` page from browser)*

---

## Slide 8 — Prediction Engine & SQLite Safety
- **Next-day projection (`2026-12-23`, 24K):** ML **`₹124,181.92`** (`+0.28%`) vs Naive **`₹123,832.00`**
  - `22K` scaled: `₹113,833.43` | `18K` scaled: `₹93,136.44`
- **Multi-day (`7/30/90`d):** Exploratory recursive 1-step — **errors compound**
- **Uncertainty:** Gaussian-approximated residual bands (`σ = 0.014895`) — **not guaranteed CIs**
- **SQLite (`data/gold_ai.db`):** 4 normalized tables, `UNIQUE` idempotency, **`CHECK (is_actual = 0)`** on `predictions`
- *(Optional screenshot slot: `Price prediction` fan chart from browser)*

---

## Slide 9 — Quality Assurance & Engineering Rigor
- **7-page Streamlit dashboard:** Market overview, Historical prices, EDA, Model comparison, Price prediction, Prediction history, About project
- **QA verification:**
  - **41/41** automated unit & integration tests passing
  - All 7 pages verified `status=ready`, `0` exceptions, `0` server warnings
  - `data/gold_ai.db` properly untracked & gitignored (`data/*.db*`)
  - Uploaded CSVs isolated in memory (never touch originals or SQLite)

---

## Slide 10 — Limitations & Future Scope
- **Limitations:**
  - Only `423` rows (`87.5% backfilled`); no multi-year cycle coverage
  - Missing macro drivers (USD/INR, COMEX spot, RBI/Fed rates, GST/tariffs)
  - ML does not beat naive baseline; recursive horizons compound error
  - Calendar-day forecast steps (`freq="D"`) — no Indian market holiday calendar
- **Future scope:** 3–5+ years of live data, exogenous macro features, quantile/multi-horizon models, Indian holiday calendar, automated forecast-vs-actual tracking
- **Thank you — Questions?**
