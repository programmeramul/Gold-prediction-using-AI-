# GOLD AI — Gold Market Intelligence Terminal

A Bloomberg-inspired, multi-panel **financial analytics and experimental forecasting terminal** for Indian gold benchmark prices (INR per 10 grams), built with Python, Streamlit, scikit-learn, Plotly, and SQLite.

![Python](https://img.shields.io/badge/Python-3.15-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-7.2-3F4F75?logo=plotly&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-sqlite3-003B57?logo=sqlite&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-D4AF37)

> **Scientific Honesty Notice:** On the 423-row historical benchmark dataset (`370` backfilled, `53` recorded), **no machine learning model outperformed the naive last-price baseline** (`CV RMSE ₹2,488` naive vs. `₹2,553` Ridge; hold-out `test RMSE ₹1,900` naive vs. `₹2,020` Ridge). All forecasts are explicitly tagged `is_actual = 0` and presented as experimental academic outputs, **not** financial advice or live trading signals.

---

## Table of Contents

- [Project Introduction](#project-introduction)
- [Application Preview](#application-preview)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Machine Learning Methodology](#machine-learning-methodology)
- [Dataset and Limitations](#dataset-and-limitations)
- [Installation](#installation)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Documentation](#documentation)
- [Future Improvements](#future-improvements)
- [Disclaimer](#disclaimer)
- [License](#license)

---

## Project Introduction

**GOLD AI** is an academic engineering mini-project designed to demonstrate how a commodity price-analysis workflow can be built end to end with **data integrity, leak-free evaluation, honest reporting, and reproducible persistence**.

Tracking and modeling Indian gold prices presents practical challenges: publicly available historical series often mix reconstructed reference prices with live-captured observations, omit occasional calendar days, and scale multiple purities (`22K`, `18K`) from a single `24K` benchmark. Rather than hiding these caveats behind inflated accuracy scores, GOLD AI makes provenance, calendar gaps, baseline comparisons, and forecast uncertainty first-class parts of the interface.

The project pairs:
1. A modular Python backend covering validation, EDA, time-series ML evaluation, forecasting, and SQLite auditing.
2. A dense, seven-page dark commodity terminal inspired by institutional financial monitoring desks (without copying proprietary branding or claiming live exchange connectivity).

---

## Application Preview

*No application screenshots are currently committed in this repository.* When launched locally at `http://localhost:8501`, the default landing page renders a dense 1920×1080-first, responsive **six-panel workstation** styled with a near-black canvas (`#080B0F`), charcoal panels (`#111820`), amber-orange section headers (`#FF9F00`), yellow highlights (`#FFD43B`), green/red movement indicators (`#00C176` / `#FF4D5A`), and tabular monospace numerals:

```text
+---------------------------------------------------------------------------------------------------+
| GOLD AI | HISTORICAL DATASET | SRC bhavflow-daily-rates.csv | PUR 24K | DATA AS OF | FILE UPDATED |
| GOLD 24K/10G  1D / 30D | GOLD 22K/10G  1D / 30D | GOLD 18K/10G  1D / 30D | SILVER 999/KG 1D / 30D |
+------------------------+-----------------------------------------------+--------------------------+
| A. GOLD MARKET MONITOR | B. PRICE CHART & MOVING AVERAGES              | C. AI FORECAST MONITOR   |
| - 24K / 22K / 18K / AG | - Inline 24K / 22K / 18K selector             | - Horizon: 1D 7D 30D 90D |
| - 1D%, 30D%, 12M HI/LO | - Timeframes: 3M / 6M / 1Y / All              | - Ridge vs Naive         |
| - SMA spreads & vol    | - 7/20/50/200d SMAs + recorded shading        | - 80% / 95% approx bands |
+------------------------+-----------------------------------------------+--------------------------+
| D. MARKET ANALYTICS    | E. MODEL INTELLIGENCE                         | F. DATA & PROVENANCE     |
| - 30D ann. volatility  | - 5-model table (CV RMSE, MAE, RMSE, MAPE,R²) | - 370 BF / 53 REC bar    |
| - Drawdown %           | - Mini CV RMSE vs Test RMSE Plotly bar chart  | - 2025-12-09 gap check   |
| - Last 90d returns     | - Honest baseline verdict                     | - Split hygiene summary  |
+------------------------+-----------------------------------------------+--------------------------+
```

### Seven Terminal Pages

| Page | Module | Purpose |
| --- | --- | --- |
| **Market Overview** | `app_pages/overview.py` | 6-panel workstation with top status strip, ticker tape, price chart, AI forecast monitor, analytics, model table, and provenance checks |
| **Historical Prices** | `app_pages/historical.py` | Multi-purity overlay (`24K`, `22K`, `18K`), date and basis (`backfilled` / `recorded`) filters, and CSV export |
| **Exploratory Analysis** | `app_pages/eda.py` | Interactive Plotly SMAs, monthly/yearly summaries, return distribution, rolling volatility, flagged outliers, and basis comparison |
| **Model Comparison** | `app_pages/models.py` | Zero-retraining diagnostics for the saved `24K` Ridge model plus an optional read-only 4-model + naive comparison |
| **Price Prediction** | `app_pages/forecast.py` | Next-day and exploratory `7/30/90`-day projections, fan chart with Gaussian-approximated bands, CSV export, and explicit SQLite save |
| **Prediction History** | `app_pages/history.py` | Read-only SQLite audit log of stored predictions (`is_actual = 0`), registered model runs, and dataset metadata |
| **About Project** | `app_pages/about.py` | Mermaid architecture diagram, provenance summary, ML honesty verdict, limitations, and academic disclaimer |

---

## Key Features

- **Gold purity monitoring:** Separate views for `24K` (primary series), `22K`, and `18K` (purity-scaled views in INR per 10 g).
- **Silver 999 ticker support:** Displays real `silver999_inr_per_kg` values with 1D/30D changes automatically when the active dataset includes a silver column (omitted when absent; never fabricated).
- **Historical & exploratory analysis:** 7-, 20-, 50-, and 200-day SMAs, monthly and partial-year summaries, daily return histograms, rolling 14d/30d annualized volatility, drawdown, outlier flagging (preserved without deletion), and `backfilled` vs. `recorded` comparisons.
- **Leak-free ML comparison:** Chronological split, calendar-gap exclusion, 5-fold expanding-window `TimeSeriesSplit` CV, and side-by-side evaluation of four scikit-learn regressors against a naive last-price baseline.
- **Experimental forecasting:** Directly validated 1-day projection plus exploratory recursive `7`, `30`, and `90`-day horizons with Gaussian-approximated `80%` and `95%` residual bands.
- **SQLite audit persistence:** Built-in `sqlite3` database enforcing `CHECK (is_actual = 0)` on predictions, foreign keys, `UNIQUE` constraints, and idempotent reseeding so predictions never mix with historical market prices.
- **CSV upload & export:** Download filtered tables, active datasets, forecast schedules, or SQLite history as CSV; upload custom CSVs strictly in memory without touching original datasets or SQLite.
- **Data provenance & quality monitoring:** Explicit tracking of `recorded` vs. `backfilled` rows, unpopulated calendar gaps (`2025-12-09`), SHA-256 checksums, and explicit `NOT CONNECTED` live-feed / `NONE (academic)` news indicators.
- **Terminal navigation & Quick Jump:** Compact sidebar grouping all seven pages alongside a plain-English **Quick Jump** input bar (e.g., typing `forecast`, `eda`, `models`, or `history` switches views immediately).

---

## Technology Stack

| Layer | Technology | Verified Version (`.venv`) | Role |
| --- | --- | --- | --- |
| Runtime | Python | `3.15.3` | Core application language |
| Web UI | Streamlit | `1.69.0` | Multi-page terminal UI (`st.navigation`, `st.card`, `st.segmented_control`) |
| Data Processing | Pandas / NumPy / SciPy | `3.1.2` / `2.5.5` / `1.18.1` | Parsing, validation, indicators, statistical calculations |
| Machine Learning | scikit-learn | `1.10.0` | `Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`, `ExtraTreesRegressor`, `TimeSeriesSplit`, `Pipeline`, `StandardScaler` |
| Visualization | Plotly | `7.2.0` | Interactive dark-theme financial charts and hover diagnostics |
| Model Persistence | Joblib | `1.6.0` | Saving and loading the `24K` Ridge pipeline artifact |
| Database | SQLite (`sqlite3`) | Python stdlib | Local relational storage (`data/gold_ai.db`) — no Docker or external DB server |
| Testing | `unittest` | Python stdlib | 41 automated unit and integration tests |

---

## System Architecture

```mermaid
flowchart LR
    A["Raw Datasets\nbhavflow-daily-rates.csv\narchive.zip (preserved)"] --> B["Data Processing\nutils/data.py\nValidation & Purity Split"]
    B --> C["Standardized CSVs\ndata/processed/\n24K, 22K, 18K + Manifest"]
    C --> D["EDA & Charts\nutils/eda.py\nSMAs, Volatility, Outliers"]
    C --> E["Feature Engineering\nutils/ml.py\n11 Stationary Features"]
    E --> F["Training & Evaluation\nChronological Split\n5-Fold TimeSeriesSplit CV"]
    F --> G["Saved Model Artifact\nmodels/gold_24k_best_model.joblib\n+ metadata JSON"]
    G --> H["Forecast Engine\nutils/predictor.py\n1 / 7 / 30 / 90d Projections"]
    C --> I["SQLite Persistence\nutils/db.py + schema.sql\ndata/gold_ai.db"]
    H -->|"Explicit save\n(is_actual = 0)"| I
    D --> J["Streamlit Terminal\nstreamlit_app.py\n7 Pages (app_pages/)"]
    H --> J
    I --> J
```

---

## Machine Learning Methodology

### Data Preparation & Leakage Prevention
- **Primary modeling target:** `24K` gold next-day log return `log(close_{t+1} / close_t)`, reconstructed back to INR per 10 g via `base_close × exp(predicted_return)`.
- **Calendar-gap handling:** `2025-12-09` is missing upstream, so the single 2-day jump row (`2025-12-08 → 2025-12-10`) is flagged and excluded from training, cross-validation, and testing without interpolating or fabricating a price.
- **Row accounting:** `423` raw rows − `21` warm-up/target-shift rows − `1` excluded gap row = **`401` strictly 1-calendar-day supervised rows**.
- **Chronological split (no shuffling):**
  - **Train (`80%`):** `320` rows — feature dates `2025-11-14 → 2026-10-01`, target dates `2025-11-15 → 2026-10-02` (`100% backfilled`).
  - **Hold-out Test (`20%`):** `81` rows — target dates `2026-10-03 → 2026-12-22` (`28 backfilled`, `53 recorded`).
- **Scaling inside pipeline:** `StandardScaler` is fitted strictly inside each training fold via scikit-learn `Pipeline`.

### Feature Engineering (11 Stationary Predictors)
Raw rupee price lags and raw SMAs are excluded from `FEATURE_COLUMNS` to avoid brittle tree splits on absolute price levels. The model uses only stationary, trailing features:
- **Returns:** `daily_pct_change`, `lag_1_ret`, `lag_2_ret`, `lag_3_ret`
- **Moving-average ratios:** `ma_ratio_7`, `ma_ratio_14`, `ma_ratio_20` (`close / SMA − 1`)
- **Volatility:** `rolling_vol_14d`, `rolling_vol_20d`
- **Cyclical calendar:** `dow_sin`, `dow_cos`

### Model Comparison — 24K Gold (INR per 10 g)

Verified metrics from [`docs/model_evaluation.md`](docs/model_evaluation.md) and [`models/gold_24k_best_model_metadata.json`](models/gold_24k_best_model_metadata.json), sorted by **5-fold `TimeSeriesSplit` CV RMSE** on the exact same 81 hold-out rows:

| Model | CV RMSE (₹) | Train RMSE (₹) | Test MAE (₹) | Test RMSE (₹) | Test MAPE | Price R²* | Dir. Acc. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Naive baseline (last price)** | **₹2,488** | — | **₹1,312** | **₹1,900** | **0.98%** | **0.9581** | 50.0% |
| **Ridge regression** *(saved ML candidate, `alpha=50`)* | ₹2,553 ± ₹563 | ₹2,331 | ₹1,440 | ₹2,020 | 1.08% | 0.9527 | 42.0% |
| Extra trees | ₹2,575 | ₹2,222 | ₹1,347 | ₹1,943 | 1.01% | 0.9562 | 49.4% |
| Gradient boosting | ₹2,600 | ₹2,161 | ₹1,371 | ₹1,962 | 1.03% | 0.9554 | 49.4% |
| Random forest | ₹2,615 | ₹2,123 | ₹1,377 | ₹1,941 | 1.03% | 0.9563 | 48.1% |

### Honest Evaluation Verdict
- **The naive last-price baseline outperformed all four ML models** on both `TimeSeriesSplit` CV RMSE (`₹2,488`) and hold-out test RMSE (`₹1,900`).
- **Why Ridge regression is saved:** Metadata records `selection_scope: "best_ml_candidate_below_naive_baseline"`. Ridge achieved the lowest CV RMSE among the four ML candidates (`₹2,553`), **not** the best overall performance.
- **Why price-level `R² ≈ 0.95+` is misleading (`*`):** Reconstructing price from today's close (`base_close × exp(predicted_return)`) yields high price-level `R²` even when predicting zero change (`naive baseline` gets `R² = 0.9581`).
- **Multi-day forecasting caveat:** Only 1-day predictions are directly evaluated. Horizons of `7`, `30`, and `90` days apply the 1-day model recursively (`methodology = "experimental_recursive_one_step"`), compounding errors at each step. Uncertainty intervals use Gaussian-approximated residual bands (`σ = 0.014895`) and **underestimate heavy-tailed gold moves** — they are not guaranteed confidence intervals.
- **Calendar-day steps:** Because Bhavflow records include weekends, forecast steps advance by consecutive calendar days (`freq = "D"`). **Indian market holidays are not modeled.**

See [`docs/model_evaluation.md`](docs/model_evaluation.md), [`docs/phase3_review.md`](docs/phase3_review.md), and [`docs/prediction_methodology.md`](docs/prediction_methodology.md) for full details.

---

## Dataset and Limitations

| Property | Value |
| --- | --- |
| Primary dataset | `bhavflow-daily-rates.csv` (preserved untouched at repo root) |
| Archived snapshot | `archive.zip` (`418` rows ending `2026-12-17`; earlier snapshot kept for reproducibility) |
| Synthetic demo | `data/sample_gold_prices.csv` (`2,079` rows, USD/troy oz; optional demo only) |
| Daily coverage | **`423` observations** (`2025-10-25` → `2026-12-22`, includes weekends) |
| Basis split | **`370` `backfilled` (87.5%)** reconstructed reference prices · **`53` `recorded` (12.5%)** live-captured (`2026-10-25` and `2026-11-01 → 2026-12-22`) |
| Missing calendar date | **`2025-12-09`** (absent upstream; preserved unpopulated with zero fabrication) |
| Nulls / duplicates | `0` / `0` |
| Price basis | **INR per 10 grams** (excludes city premiums, jeweler making charges, and GST) |
| Additional column | `silver999_inr_per_kg` (displayed in ticker/monitor only; not used as a gold model target) |

### Key Limitations
1. **Reconstructed historical values:** `87.5%` of the dataset is `backfilled` rather than independently captured daily live market quotes. Training occurs entirely on `backfilled` rows while `65.4%` of the hold-out test set is `recorded`.
2. **Derived `22K` and `18K` series:** Observed purity ratios sit within rounding (`±₹1`) of exact multiples (`22/24 = 0.916667`, `18/24 = 0.750000`). They are purity-scaled views of `24K`, not independent retail jeweler quotations.
3. **No live market feed or news wire:** GOLD AI runs strictly on local historical files and session uploads. It does not connect to brokers, exchanges, websockets, or news APIs.
4. **No exogenous drivers:** Univariate price history excludes USD/INR exchange rates, COMEX/LBMA spot, interest rates, import duties, and geopolitical events.
5. **Small sample size:** `423` daily rows (~14 months) are insufficient to learn multi-year macroeconomic cycles.
6. **Attribution note:** Neither `bhavflow-daily-rates.csv` nor `archive.zip` bundles a formal machine-readable license header. Confirm upstream attribution terms before redistributing raw datasets commercially.

See [`docs/dataset_report.md`](docs/dataset_report.md) and [`docs/eda_findings.md`](docs/eda_findings.md) for the complete audits.

---

### Installation

**Prerequisites:** Windows PowerShell and Python 3.11+ (verified on Python `3.15.3`).

#### 1. Clone the repository

```powershell
git clone https://github.com/programmeramul/Gold-prediction-using-AI-.git
cd Gold-prediction-using-AI-
```

#### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

#### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

*(Note: `plotly` is imported for interactive charts and is not currently pinned in `requirements.txt`. In a fresh environment, also run `pip install plotly`. `joblib` is installed transitively via `scikit-learn`.)*

#### 4. Launch GOLD AI

```powershell
streamlit run streamlit_app.py
```

Open the application in your browser:

http://localhost:8501

#### Stop the application

Press `Ctrl + C` in the terminal.

#### Troubleshooting (PowerShell execution policy)

If PowerShell blocks `Activate.ps1` with `running scripts is disabled on this system`, either run Streamlit directly without activating:

```powershell
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

or allow locally signed scripts for your user account:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

*(Optional: if port `8501` is busy, pass `--server.port 8502`. To initialize or re-seed the gitignored SQLite database `data/gold_ai.db` manually, run `.\.venv\Scripts\python.exe -c "from utils.db import seed_database_from_project; print(seed_database_from_project())"`.)*

---

## Testing

Run the full automated `unittest` suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Test coverage spans **41 automated tests** across 6 modules:
- `tests/test_ml_and_data.py` — Data ingestion, Phase 1 Bhavflow metadata/purity/gap checks, baseline & forecast helpers.
- `tests/test_eda.py` — Moving averages, partial-period flags, outlier preservation, basis/purity comparisons, Plotly builders.
- `tests/test_phase3_ml.py` — Feature generation, strict no-future leakage, gap-row exclusion, chronological split, save/load round trip.
- `tests/test_phase4_predictor.py` — Predictor artifact validation, next-day & multi-horizon forecasts, purity scaling, invalid input handling.
- `tests/test_db.py` — Schema creation, duplicate prevention, `CHECK (is_actual = 0)` enforcement, full double-seed idempotency.
- `tests/test_phase7_integration.py` — End-to-end integration, CSV upload isolation, and artifact integrity checks.

---

## Project Structure

```text
Gold-prediction-using-AI-/
├── .streamlit/
│   └── config.toml                       # Dark terminal theme configuration
├── app_pages/
│   ├── overview.py                       # Page 1: 6-panel Market Overview terminal
│   ├── historical.py                     # Page 2: Historical 24K/22K/18K & basis explorer
│   ├── eda.py                            # Page 3: Exploratory analysis (5 Plotly charts)
│   ├── models.py                         # Page 4: Saved Ridge evaluation & 4-model compare
│   ├── forecast.py                       # Page 5: 1/7/30/90d forecast & SQLite save
│   ├── history.py                        # Page 6: Read-only SQLite prediction history
│   └── about.py                          # Page 7: Architecture, provenance & disclaimer
├── data/
│   ├── processed/
│   │   ├── dataset_manifest.json         # Checksums, basis counts, gap list, limitations
│   │   ├── gold_18k_inr_per_10g.csv      # Derived 18K purity-scaled series (423 rows)
│   │   ├── gold_22k_inr_per_10g.csv      # Derived 22K purity-scaled series (423 rows)
│   │   └── gold_24k_inr_per_10g.csv      # Primary 24K benchmark series (423 rows)
│   └── sample_gold_prices.csv            # Optional synthetic USD/troy oz demo dataset
├── docs/                                 # Technical, audit, and academic documentation
│   ├── academic_project_report.md
│   ├── database_schema.md
│   ├── dataset_report.md
│   ├── eda_findings.md
│   ├── model_evaluation.md
│   ├── phase3_review.md
│   ├── phase5_review.md
│   ├── phase7_qa_report.md
│   ├── prediction_methodology.md
│   ├── presentation_slides.md
│   └── teacher_demo_guide.md
├── models/
│   ├── gold_24k_best_model.joblib        # Saved Pipeline(StandardScaler, Ridge(alpha=50))
│   └── gold_24k_best_model_metadata.json # Split dates, metrics, baseline & scope metadata
├── tests/                                # 41 automated unittest cases
│   ├── test_db.py
│   ├── test_eda.py
│   ├── test_ml_and_data.py
│   ├── test_phase3_ml.py
│   ├── test_phase4_predictor.py
│   └── test_phase7_integration.py
├── utils/
│   ├── __init__.py
│   ├── data.py                           # CSV/ZIP loader, validation, purity export
│   ├── db.py                             # Parameterized SQLite access & idempotent seeding
│   ├── eda.py                            # EDA statistics & Plotly chart builders
│   ├── ml.py                             # Features, TimeSeriesSplit CV, training & diagnostics
│   ├── predictor.py                      # Validated 1/7/30/90d forecast engine
│   ├── schema.sql                        # SQLite DDL with integrity constraints
│   ├── state.py                          # Cached Streamlit data/model/DB loaders
│   └── theme.py                          # Terminal CSS, top bar, ticker & panel helpers
├── archive.zip                           # Preserved earlier Bhavflow snapshot (418 rows)
├── bhavflow-daily-rates.csv              # Preserved primary downloaded CSV (423 rows)
├── LICENSE                               # MIT License
├── PROJECT_PLAN.md                       # 8-phase roadmap & completion record
├── requirements.txt                      # Core Python dependencies
└── streamlit_app.py                      # Main entrypoint & Quick Jump navigation
```

*(At runtime, `data/gold_ai.db` is stored locally and excluded from Git tracking via `.gitignore`.)*

---

## Documentation

- [Project Roadmap & Status](PROJECT_PLAN.md)
- [Dataset Inspection Report](docs/dataset_report.md)
- [EDA Findings](docs/eda_findings.md)
- [ML Model Evaluation](docs/model_evaluation.md) | [Phase 3 Review](docs/phase3_review.md)
- [Prediction Methodology & Date-Step Audit](docs/prediction_methodology.md)
- [SQLite Schema & Architecture](docs/database_schema.md) | [Phase 5 Review](docs/phase5_review.md)
- [QA Verification Report](docs/phase7_qa_report.md)
- [Academic Project Report](docs/academic_project_report.md)
- [Teacher Demo Guide & Viva Q&A](docs/teacher_demo_guide.md) | [Presentation Slides](docs/presentation_slides.md)

---

## Future Improvements

The following capabilities are **not yet implemented** and represent realistic next steps:

- **Higher-quality, longer market data:** Multi-year, exchange-verified daily observations (e.g., MCX or IBJA) without backfilled reconstruction gaps.
- **External macroeconomic indicators:** Incorporating USD/INR FX rates, COMEX/LBMA spot prices, real interest rates, and Indian import-duty/GST changes.
- **Robust time-series validation:** Rolling walk-forward evaluation across distinct volatility regimes and statistical error-comparison tests (e.g., Diebold–Mariano).
- **Stronger forecasting approaches:** Direct multi-horizon models, quantile/conformal prediction intervals (capturing fat tails), and calendar-aware Indian bullion holiday handling.
- **Dependency hygiene:** Pinning `plotly` (and `joblib` if desired) directly inside `requirements.txt` for single-command fresh installs.
- **Optional live feed integration:** Read-only scheduled market-data ingestion with strict provenance tagging and automated drift monitoring.

---

## Disclaimer

GOLD AI is an **academic and experimental software project** created for learning data engineering, machine learning evaluation, relational persistence, and interactive analytics. All outputs, forecasts, and uncertainty bands are strictly experimental — **they do not constitute financial, trading, or investment advice**, and no accuracy or future market performance is guaranteed.

---

## License

Released under the [MIT License](LICENSE) — Copyright (c) 2026 Amul M.
