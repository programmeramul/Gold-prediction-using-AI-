# Phase 7 Integration & Quality Assurance Report

**Date:** `2026-12-22`  
**Environment:** Windows, Python 3.15 (`.venv`), Streamlit `1.69.0`, scikit-learn `1.10.0`, Plotly `7.2.0`, SQLite (`sqlite3`)  
**Automated test suite:** **41/41 passed in `11.750s`** (`36` existing + `5` new integration tests in `tests/test_phase7_integration.py`)

---

## 1. End-to-End QA Matrix

| # | Area Verified | Method | Actual Result | Status |
| --- | --- | --- | --- | :---: |
| 1 | **All 7 pages & sidebar navigation** | Live headless Streamlit Agent API (`127.0.0.1:8766`) | All 7 pages discovered (`''`, `historical`, `eda`, `models`, `forecast`, `history`, `about`); every page `status=ready`, `0` exceptions, `0` server warnings. | **PASS** |
| 2 | **24K, 22K & 18K purity switching** | Agent API on `overview` (sidebar), `eda`, `forecast` + unit test | `overview`: `24K=₹123,832`, `22K=₹113,513`, `18K=₹92,874`; `eda`: `plotly=5` for all 3 purities; scaling ratios exact (`22/24`, `18/24`). | **PASS** *(bug found & fixed — see §2)* |
| 3 | **Historical date & `basis` filters** | Agent API on `historical` | `All`: `423` rows; `backfilled`: `370` rows; `recorded`: `53` rows; missing date `2025-12-09` stays absent. | **PASS** |
| 4 | **Next-day & 7/30/90-day forecasts** | Agent API + `test_phase7_integration.py` | All 4 horizons (`1, 7, 30, 90`) render `status=ready`, exact row counts, `is_actual=0`, recursive compounding warnings, and Gaussian-approx. residual bands. | **PASS** |
| 5 | **CSV upload, invalid CSVs & isolation** | Agent API mode switch + `test_phase7_integration.py` | `"Upload CSV"` mode switches cleanly; empty / missing-column / too-short CSVs raise `ValueError`; valid CSV round-trips; save button disabled when uploaded CSV active; SQLite row counts untouched. | **PASS** |
| 6 | **Explicit SQLite save & idempotency** | `test_phase7_integration.py` (temp DB) + live button check | Repeated saves of `1d/7d/30d/90d` insert once and skip all duplicates (`skipped_duplicates == horizon`); existing predictions preserved; button present on `forecast`. | **PASS** |
| 7 | **Actual vs. prediction separation** | Read-only SQLite check + unit tests | `historical_gold_prices`: `1,269` rows (`423×3`), `0` future dates, `0` rows for `2025-12-09`. `predictions`: `3` rows, all `is_actual = 0`, `CHECK (is_actual = 0)` enforced. | **PASS** |
| 8 | **Charts, tables, exports & error handling** | Agent API element counts + CSV round-trip test | Charts render across `overview` (1), `historical` (1), `eda` (5), `models` (3), `forecast` (1), `about` (Mermaid=1); CSV download buttons active (`2` each on `historical`, `forecast`, `history`, incl. sidebar export). | **PASS** |
| 9 | **Automated test suite** | `unittest discover -s tests -v` | **41/41 tests passed** (`0` failures, `0` errors, `0` warnings). | **PASS** |
| 10 | **DB, model & original dataset integrity** | SHA-256 checksums + read-only SQLite check | Saved model, metadata, `bhavflow-daily-rates.csv`, and `archive.zip` bit-for-bit **unchanged**. `data/gold_ai.db` rows & values **100% unchanged** (`1 / 1269 / 1 / 3`) — header hash note in §2. | **PASS** |

---

## 2. Honest QA Findings

1. **Bug found & FIXED — `₹0.36` reverse-scaling rounding drift on `Price prediction`:**
   - **What happened:** When the user selected `22K` (`₹113,513`, integer-rounded) in the sidebar and switched `Output purity` on `Price prediction` to `24K`, reverse-multiplying `113,513 × 24/22` produced **`₹123,832.36`** (ML **`₹124,182.20`**) instead of the exact primary 24K **`₹123,832.00`** (ML **`₹124,181.92`**).
   - **Fix applied:** `app_pages/forecast.py` now reads the exact primary `24K` series directly from `get_cached_processed_purities()["24K"]` whenever `bhavflow-daily-rates.csv` is active (non-uploaded).
   - **Verified after fix:** `ROUNDING PROBE (sidebar=22K, forecast=24K)` returned **`Last actual=₹123,832.00`, `Next-day ML=₹124,181.92`** (exact match).

2. **Expected SQLite header-byte note (`data/gold_ai.db`):**
   - During the first QA pass, clicking `btn_save_forecast_db` twice invoked `init_db()` (`CREATE TABLE IF NOT EXISTS` inside `executescript()`), which bumped SQLite's internal file-header change counter even though `0` rows were inserted or altered.
   - Read-only verification confirmed exact identical file size (`221,184` bytes), row counts (`datasets=1, historical_gold_prices=1269, model_runs=1, predictions=3`), and prediction values (`₹124,181.92`, `₹113,833.43`, `₹93,136.44`, all `is_actual=0`).
   - Subsequent read-only re-verification left the SHA-256 unchanged (`325607995D5401439F3F4826D7423A4D8F24B1BD3A9808447CBDDB9575AC2E12`).

3. **Unchanged integrity checksums (bit-for-bit):**
   - `models/gold_24k_best_model.joblib`: `212ACF4C751C6E17379CCDC6BCD5F754791F9BEEC273BB81EB78215A7621BBBD`
   - `models/gold_24k_best_model_metadata.json`: `D1CF50B31943A00A2F8C402AB485603F9369DDC91E0A5BB57D80D10211056ACA`
   - `bhavflow-daily-rates.csv`: `58AFF491B7A787199B35B4053CD27ECC7D7D57F919786F813C8E7A220C145EB7`
   - `archive.zip`: `15C33BCD7109A7D31E7304B6D0A6B8A87482AB657D9C0A40D7E3B2BA6026EBD9`

4. **Known limitations (unchanged, honest):**
   - Saved `24K Ridge` model does **not** beat the naive last-price baseline (`CV RMSE ₹2,553` vs `₹2,488`; `test RMSE ₹2,020` vs `₹1,900`).
   - Multi-day recursive forecasts (`7/30/90` days) compound error and are exploratory only.
   - Bhavflow dataset has `370 backfilled` + `53 recorded` rows, missing day `2025-12-09`, and no Indian market holiday calendar.
   - Automated QA used the headless Streamlit Agent API (does not test visual pixel layout/browser rendering); perform one quick visual pass in a real browser before your college demo.

---

## 3. Concise Student Demonstration Checklist (5 Minutes)

1. **Launch:** `.\.venv\Scripts\streamlit.exe run streamlit_app.py` (confirm dark navy & gold theme loads cleanly).
2. **Market overview:** Point out `₹123,832` (24K/10g), toggle sidebar purity `24K → 22K → 18K`, highlight `370 backfilled / 53 recorded` provenance and the next-day preview tagged `Experimental · is_actual=0`.
3. **Historical prices:** Show `24K/22K/18K` overlay, filter `basis = recorded` (`53` rows), point out missing `2025-12-09` (not fabricated), click `Export CSV`.
4. **Exploratory analysis:** Walk through SMAs, partial months (`*`), volatility peak (`2026-01`), and the 5 extreme return outliers retained honestly.
5. **Model comparison:** Highlight `selection_scope: best_ml_candidate_below_naive_baseline`, explain **why `R² ≈ 0.95+` is misleading**, show feature importance & residuals, optionally click **Run read-only 4-model comparison**.
6. **Price prediction:** Show `Next day (1d)` vs naive baseline (`₹124,181.92` vs `₹123,832.00`), switch to `7d (exploratory)` to explain compounding errors + Gaussian-approximated residual bands + no Indian holiday calendar, show the explicit **Save to SQLite** button (and mention it stays disabled on uploaded CSVs).
7. **Prediction history & About project:** Filter SQLite `predictions` (`is_actual=0`), show `model_runs` unique version, end on `About project` Mermaid diagram & disclaimer.
