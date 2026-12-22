# Indian Gold Price Prediction Using AI

An end-to-end academic mini-project combining **data engineering**, **exploratory data analysis (EDA)**, **leak-free machine learning**, **SQLite persistence**, and an interactive **7-page Streamlit dashboard** for analyzing and forecasting Indian gold benchmark prices (INR per 10 grams).

> **Honest academic note:** On the 423-row daily dataset (`370 backfilled`, `53 recorded`), **none** of the 4 scikit-learn ML models beat the naive last-price baseline on `TimeSeriesSplit` CV RMSE (`Naive ₹2,488` vs `Ridge ₹2,553`). All predictions are strictly labelled as **experimental (`is_actual = 0`)** — not financial or trading advice.

---

## Project Objectives

1. Ingest, audit, and standardize historical Indian gold-rate datasets (`24K` primary; `22K` and `18K` purity-scaled views) in **INR per 10 grams** without fabricating missing records.
2. Perform comprehensive EDA (trends, SMAs, volatility, outliers, partial-period coverage, `backfilled` vs `recorded` provenance).
3. Train and compare scikit-learn regressors against a naive last-price baseline using a strict chronological split and `TimeSeriesSplit` CV.
4. Provide a validated prediction engine supporting direct next-day (`1d`) and exploratory recursive (`7d/30d/90d`) forecasts with Gaussian-approximated residual bands.
5. Persist datasets, model runs, and predictions safely in local **SQLite (`sqlite3`)** with strict separation between historical prices and generated predictions.
6. Present the entire workflow through a clean **7-page dark navy & gold Streamlit dashboard**.

---

## Technologies & Libraries Used

- **Language & runtime:** Python `3.15` (existing project `.venv`)
- **Dashboard:** `streamlit 1.69.0` (`st.navigation`, `st.card`, `st.segmented_control`)
- **Data & math:** `pandas 3.1.2`, `numpy 2.5.5`, `scipy 1.18.1`, `pyarrow 26.0.1`
- **Machine learning:** `scikit-learn 1.10.0` (`Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`, `ExtraTreesRegressor`, `TimeSeriesSplit`, `Pipeline`, `StandardScaler`), `joblib 1.6.0`
- **Visualizations:** `plotly 7.2.0` (interactive dark navy & gold charts)
- **Database:** Python standard-library `sqlite3` (no PostgreSQL, MongoDB, or Docker)
- **Testing:** Python standard-library `unittest` (`41` automated tests)

---

## Project Architecture

```mermaid
flowchart LR
    A["Raw CSV / ZIP\nbhavflow-daily-rates.csv\narchive.zip (preserved)"] --> B["Phase 1: Validation\nutils/data.py"]
    B --> C["data/processed/\n24K, 22K, 18K CSVs\ndataset_manifest.json"]
    C --> D["Phase 2: EDA & Plotly\nutils/eda.py"]
    C --> E["Phase 3: ML Training\nutils/ml.py (401 gap-free rows)"]
    E --> F["Saved 24K Ridge Model\nmodels/gold_24k_best_model.joblib"]
    F --> G["Phase 4: Prediction Engine\nutils/predictor.py"]
    C --> H["Phase 5: SQLite DB\ndata/gold_ai.db (utils/db.py)"]
    G --> H
    D --> I["Phase 6: 7-Page Streamlit\nDashboard (streamlit_app.py)"]
    G --> I
    H --> I
```

### Folder Structure

```text
Gold Prrediction using AI/
├── .streamlit/config.toml            # Dark navy & gold financial theme
├── app_pages/
│   ├── overview.py                   # Page 1: Market overview & next-day preview
│   ├── historical.py                 # Page 2: Historical 24K/22K/18K & basis filters
│   ├── eda.py                        # Page 3: Exploratory analysis (5 Plotly charts)
│   ├── models.py                     # Page 4: Saved Ridge evaluation & 4-model compare
│   ├── forecast.py                   # Page 5: 1/7/30/90d forecast & SQLite save
│   ├── history.py                    # Page 6: SQLite prediction & model-run history
│   └── about.py                      # Page 7: Architecture, provenance & disclaimer
├── data/
│   ├── processed/                    # Clean standardized 24K/22K/18K CSVs + manifest
│   ├── gold_ai.db                    # Local SQLite database (gitignored)
│   └── sample_gold_prices.csv        # Synthetic USD/oz demo dataset
├── docs/
│   ├── dataset_report.md             # Phase 1 dataset audit
│   ├── eda_findings.md               # Phase 2 EDA report
│   ├── model_evaluation.md           # Phase 3 ML comparison
│   ├── phase3_review.md              # Phase 3 forensic review
│   ├── prediction_methodology.md     # Phase 4 methodology & date-step audit
│   ├── database_schema.md            # Phase 5 ER diagram & schema docs
│   ├── phase5_review.md              # Phase 5 DB audit & idempotency fixes
│   ├── phase7_qa_report.md           # Phase 7 QA matrix & demo checklist
│   ├── academic_project_report.md    # Full college project documentation
│   ├── teacher_demo_guide.md         # 5-minute demo script & viva Q&A
│   └── presentation_slides.md        # 10-slide academic presentation deck
├── models/
│   ├── gold_24k_best_model.joblib
│   └── gold_24k_best_model_metadata.json
├── tests/                            # 41 automated unittest cases
├── utils/
│   ├── data.py, eda.py, ml.py, predictor.py, db.py, schema.sql, state.py
├── bhavflow-daily-rates.csv          # Original downloaded CSV (preserved)
├── archive.zip                       # Original downloaded ZIP (preserved)
├── PROJECT_PLAN.md                   # Complete 8-phase roadmap & status
├── requirements.txt
└── streamlit_app.py                  # Main entrypoint (sidebar navigation)
```

---

## Installation & Windows PowerShell Commands

This repository already ships with a configured `.venv` on this machine.

### Run the application (fastest)
```powershell
Set-Location -LiteralPath 'C:\Users\hooli\OneDrive\Documents\Gold Prrediction using AI'
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

### Or activate `.venv` first
```powershell
Set-Location -LiteralPath 'C:\Users\hooli\OneDrive\Documents\Gold Prrediction using AI'
.\.venv\Scripts\Activate.ps1
streamlit run streamlit_app.py
```

Open **http://localhost:8501** in your browser.

### Fresh setup on another Windows machine
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Stop and restart Streamlit
- **Stop:** Click inside the PowerShell window running Streamlit and press **`Ctrl + C`**.
- **Restart:** Press `Up Arrow`, then `Enter` (or re-run `.\.venv\Scripts\streamlit.exe run streamlit_app.py`).
- **If port 8501 is already in use:**
  ```powershell
  .\.venv\Scripts\streamlit.exe run streamlit_app.py --server.port 8502
  ```

### Run the automated test suite
```powershell
Set-Location -LiteralPath 'C:\Users\hooli\OneDrive\Documents\Gold Prrediction using AI'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

*(Expected: `Ran 41 tests ... OK`.)*

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `.\.venv\Scripts\streamlit.exe run streamlit_app.py` directly without activating, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
| `Port 8501 is already in use` | Close the previous terminal (`Ctrl + C`) or pass `--server.port 8502`. |
| `ModuleNotFoundError: No module named 'streamlit'` | You are using system Python instead of `.venv`. Always invoke `.\.venv\Scripts\python.exe` or `.\.venv\Scripts\streamlit.exe`. |
| Uploaded CSV shows `Could not load CSV` | Ensure the CSV has at least `120` rows and recognizable `date` and `close`/`price` (or `gold24_inr_per_10g`) columns. Uploaded CSVs stay strictly in memory and never touch SQLite. |
| `data/gold_ai.db` missing | The app handles a missing DB gracefully on read pages; rebuild it safely anytime with `.\.venv\Scripts\python.exe -c "from utils.db import seed_database_from_project; seed_database_from_project()"`. |

---

## Key Documentation
- [Academic Project Report](docs/academic_project_report.md)
- [Teacher Demo Guide & Viva Q&A](docs/teacher_demo_guide.md)
- [10-Slide Presentation Deck](docs/presentation_slides.md)
- [Phase 7 QA Report](docs/phase7_qa_report.md)

## Disclaimer
Built solely for **academic demonstration and educational exploration**. Outputs do **not** constitute financial, trading, or investment advice.
