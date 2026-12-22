# Teacher Demonstration Guide & Viva Q&A

**Duration:** ~5 minutes  
**Core message:** An honest, leak-free, end-to-end Indian gold price analysis & forecasting pipeline that compares ML fairly against a naive baseline — without fabricating data or exaggerating accuracy.

---

## 1. Exact Windows PowerShell Commands

### Start the app
```powershell
Set-Location -LiteralPath 'C:\Users\hooli\OneDrive\Documents\Gold Prrediction using AI'
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```
Wait for `http://localhost:8501` to open in your browser.

### Stop and restart
- **Stop:** Press **`Ctrl + C`** in the PowerShell terminal running Streamlit.
- **Restart:** Press `Up Arrow`, then `Enter`.
- **If port 8501 is busy:** `.\.venv\Scripts\streamlit.exe run streamlit_app.py --server.port 8502`

### Run all 41 tests (optional proof during evaluation)
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 2. How to Explain the Core Logic Simply

- **How historical data becomes model input:**
  1. We take clean daily `24K` INR/10g prices (`423` rows from `bhavflow-daily-rates.csv`, keeping missing `2025-12-09` unpopulated).
  2. For each day `t`, `utils/ml.py` computes **11 stationary features using only past data**: today's return, 3 lagged returns (`t-1, t-2, t-3`), price vs 7/14/20-day moving averages, 14/20-day volatility, and day-of-week (`sin`/`cos`).
  3. The target is **next-day log return**, not raw rupee price — preventing tree models from getting stuck at training price highs.
  4. The single 2-day jump row across missing `2025-12-09` is excluded, leaving `401` clean rows (`320` train / `81` test, strictly chronological).
- **How the model generates forecasts:**
  - The saved `24K` Ridge pipeline scales the latest 11 features, predicts tomorrow's log return (`+0.28%`), and computes `today_close × exp(predicted_return)` = **`₹124,181.92`** (vs naive last price **`₹123,832.00`**).
  - `22K` and `18K` are calculated by multiplying by `22/24` and `18/24` (labeled `scaled_from_24k_model`).
  - For `7d/30d/90d`, predicted prices are fed back step by step (recursive 1-step) — we **clearly warn** that errors compound.

---

## 3. 5-Minute Walkthrough Across All 7 Pages

1. **`Market overview` (~45 s):** Point out `₹123,832` (24K/10g), toggle sidebar purity **`24K → 22K → 18K`**, show the shaded green live-recorded zone (`53` rows) vs `370` backfilled rows, and note the bottom-right next-day preview tagged `Experimental · is_actual=0`.
2. **`Historical prices` (~40 s):** Show the `24K / 22K / 18K` overlay, click `basis = recorded` (`53` rows), point out the missing `2025-12-09` callout (*"preserved, never fabricated"*), and mention `Export CSV`.
3. **`Exploratory analysis` (~45 s):** Scroll through the 5 interactive Plotly charts (SMAs, partial months marked `*`, return histogram with 5 extreme outliers retained, rolling volatility peak in `2026-01`, purity overlay). Mention partial years (`2025`: 18.4%, `2026`: 97.5%).
4. **`Model comparison` (~60 s):** Emphasize **`selection_scope: best_ml_candidate_below_naive_baseline`**. Read the table: **Naive baseline `CV RMSE ₹2,488` / `Test RMSE ₹1,900`** vs **Ridge `₹2,553` / `₹2,020`**. Explain *why `R² = 0.95+` is misleading*. Show Actual vs Predicted, Feature Importance, and Residuals (zero retraining!). Optionally click **Run read-only 4-model comparison**.
5. **`Price prediction` (~60 s):** Show `Next day (1d)` (`₹124,181.92` vs `₹123,832.00`), switch to `7d (exploratory)` to show the expanding **Gaussian-approximated residual bands** (80%/95%), explain calendar-day steps (no Indian holidays), show `Export CSV`, and point to the **explicit idempotent Save to SQLite button** (disabled for uploaded CSVs).
6. **`Prediction history` (~30 s):** Show SQLite table counts (`1` dataset, `1,269` historical rows, `1` model run, `3` predictions), filter by purity, highlight `is_actual = 0` enforced by `CHECK (is_actual = 0)`.
7. **`About project` (~20 s):** Finish on the Mermaid architecture diagram, limitations list, and academic disclaimer.

---

## 4. Likely Teacher Questions & Simple Answers

1. **Why didn't your ML model beat the naive baseline?**  
   Daily gold returns behave close to a random walk. Past prices alone cannot foresee USD/INR shifts, global spot moves, interest rates, or geopolitical news — reporting this honestly is scientifically stronger than overfitting.
2. **If R² is 0.95+, isn't your model 95% accurate?**  
   No! Because tomorrow's price is anchored to today's close (`base_close × exp(r)`), even predicting **zero change** gets `R² = 0.9581`. True skill is measured by beating the naive baseline in RMSE/MAE.
3. **Why did you save Ridge Regression instead of Random Forest or Gradient Boosting?**  
   We selected strictly by **5-fold `TimeSeriesSplit` CV RMSE** (not training score). Ridge had the lowest CV RMSE (`₹2,553`) and lowest overfitting gap among the ML candidates.
4. **How did you prevent data leakage?**  
   Strictly chronological splitting (no random shuffle), trailing-only features (`shift(1..3)`, trailing SMAs/volatility), `StandardScaler` fitted *inside* each CV fold via `Pipeline`, and an automated future-shock unit test.
5. **What is the difference between `backfilled` and `recorded`?**  
   `recorded` (`53` rows) were captured live by Bhavflow's automated job; `backfilled` (`370` rows) were reconstructed from historical reference data. We label both clearly everywhere.
6. **Why didn't you fill the missing date `2025-12-09`?**  
   Filling missing market data invents fake returns. Instead, we left it absent and excluded the single 2-day jump row (`2025-12-08 → 2025-12-10`) from 1-day ML training.
7. **Why did you train only on 24K and scale 22K / 18K?**  
   In this dataset, `22K` and `18K` are exact rounded multiples (`22/24`, `18/24`, max `₹1` diff). Relative returns, MAPE, and R² are identical — training separate models adds zero predictive signal.
8. **Are your 80% / 95% forecast bands guaranteed?**  
   No. They are **Gaussian-approximated residual bands** scaled from the measured test residual std dev (`0.014895`). Gold returns have heavy tails, so real swings can exceed them.
9. **Are weekends and Indian holidays skipped in forecasts?**  
   No. Bhavflow data includes weekends (~28%), so steps advance by consecutive calendar days (`freq = "D"`), and Indian market holidays (MCX/IBJA closures) are not modeled.
10. **Why SQLite instead of PostgreSQL/MongoDB?**  
    SQLite is built into Python (`sqlite3`), requires zero servers or Docker, supports foreign keys, `UNIQUE`, and `CHECK (is_actual = 0)` constraints, and fits a local academic dashboard cleanly.
11. **How do you ensure predictions never corrupt historical prices?**  
    Separate tables (`historical_gold_prices` vs `predictions`), `CHECK (is_actual = 0)` in SQLite, explicit button-only saving, `INSERT OR IGNORE` idempotency, and complete isolation for uploaded CSVs.
12. **How would you improve accuracy in the future?**  
    Add 3–5+ years of live recorded data plus exogenous macro drivers (USD/INR, COMEX spot, US yields, RBI rates, crude oil) and direct multi-horizon / quantile models.
