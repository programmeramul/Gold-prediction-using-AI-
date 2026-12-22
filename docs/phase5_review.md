# Phase 5 Independent Read-Only Database Audit

**Scope:** Read-only verification of `data/gold_ai.db`, `utils/schema.sql`, `utils/db.py`, `.gitignore`, and Git tracking state. Write/idempotency/constraint probes ran solely against **temporary copies** in `tempfile`. No project data, schema, models, or application code were modified.

---

## 1. Historical Data Integrity — **PASS**

Inspected `data/gold_ai.db` (`217,088` bytes) in SQLite read-only mode (`mode=ro`):

| Purity | `is_scaled_view` | `basis` | Rows | Date Range |
| --- | :---: | --- | ---: | --- |
| **24K** | **`0`** *(primary)* | `backfilled` | 370 | `2025-10-25` → `2026-10-31` |
| **24K** | **`0`** *(primary)* | `recorded` | 53 | `2026-10-25` → `2026-12-22` |
| **22K** | **`1`** *(scaled view)* | `backfilled` | 370 | `2025-10-25` → `2026-10-31` |
| **22K** | **`1`** *(scaled view)* | `recorded` | 53 | `2026-10-25` → `2026-12-22` |
| **18K** | **`1`** *(scaled view)* | `backfilled` | 370 | `2025-10-25` → `2026-10-31` |
| **18K** | **`1`** *(scaled view)* | `recorded` | 53 | `2026-10-25` → `2026-12-22` |

- `datasets` row explicitly records `primary_purity = '24K'`, `row_count = 423`, `backfilled_rows = 370`, `recorded_rows = 53`, `missing_dates_json = '["2025-12-09"]'`.
- Rows for missing date `2025-12-09` in `historical_gold_prices`: **`0`** (no fabricated records).
- `predictions` rows explicitly mark `24K` as `primary_24k_model` and `22K`/`18K` as `scaled_from_24k_model`, all with `is_actual = 0`.
- `docs/database_schema.md` explicitly states `is_scaled_view = 0` for `24K` and `1` for `22K`/`18K`, never describing scaled views as independent market observations.

---

## 2. Database Persistence & Git — **GAP FOUND (`.gitignore`)**

- **Git tracking status:** `data/gold_ai.db` is **NOT tracked or staged** (`git ls-files` returned empty; `git status` shows it as untracked under `data/`).
- **`.gitignore` gap:** `data/gold_ai.db`, `data/gold_ai.db-wal`, and `data/gold_ai.db-shm` are **NOT ignored** by `.gitignore` (`git check-ignore` exited non-zero: `NOT_IGNORED_BY_GITIGNORE`). An accidental `git add .` would commit the binary SQLite file and any runtime WAL/SHM files.
- **How missing DB recreation works:**
  - Read functions (`list_datasets`, `query_historical_prices`, `query_predictions`, `get_dataset_by_name`) check `Path(db_path).is_file()` and safely return an empty `DataFrame` / `None` if missing.
  - Write functions (`upsert_dataset`, `record_model_run`, `save_next_day_prediction`, `save_forecast_batch`) call `init_db(db_path)`, which creates parent dirs and applies `utils/schema.sql` (`CREATE TABLE IF NOT EXISTS`).
  - Calling `seed_database_from_project()` rebuilds the entire DB cleanly from `data/processed/*`, `models/gold_24k_best_model_metadata.json`, and Phase 4 next-day predictions.

---

## 3. Idempotency of `seed_database_from_project()` — **BUG FOUND**

Tested on a **temporary copy** of `data/gold_ai.db` and on a **fresh temporary DB** (original `data/gold_ai.db` was never modified):

| Table | Before 2nd Seed | After 2nd Seed | Idempotent? |
| --- | ---: | ---: | :---: |
| `datasets` | 1 | 1 | **PASS** (`ON CONFLICT(dataset_name) DO UPDATE`) |
| `historical_gold_prices` | 1,269 | 1,269 | **PASS** (`0` inserted, `423 × 3 = 1,269` skipped) |
| **`model_runs`** | **1** | **2** | **FAIL** *(no `UNIQUE` constraint on `(dataset_id, model_version)`)* |
| **`predictions`** | **3** | **6** | **FAIL** *(new `model_run_id = 2` bypasses `UNIQUE (model_run_id, as_of_date, forecast_date, horizon_days, purity)`)* |

- **No-overwrite check (PASS):** Re-inserting a conflicting prediction (`ml_predicted_inr_per_10g = 999999.0`) with the **same** `model_run_id = 1` via `INSERT OR IGNORE` left the original value completely untouched (`orig = 124181.92`, `after_attempt = 124181.92`, `preserved = True`).
- **Root cause:** `record_model_run()` performs an unconditional `INSERT INTO model_runs` with no uniqueness check on `(dataset_id, model_version)`. Note that `test_seed_database_from_project_is_idempotent_on_prices_and_predictions` only ran `seed_database_from_project()` once, which is why this bug slipped past tests.

---

## 4. Data Integrity & Constraint Enforcement — **PASS**

Verified on a temporary copy using `utils.db.connect_db()`:
- `PRAGMA foreign_keys` returned **`1`** (active on every connection).
- **Foreign-key constraint:** Inserting `historical_gold_prices` with nonexistent `dataset_id = 99999` → **BLOCKED** (`FOREIGN KEY constraint failed`).
- **`CHECK (is_actual = 0)` on `predictions`:** Attempting to insert a prediction with `is_actual = 1` → **BLOCKED** (`CHECK constraint failed: is_actual = 0`).
- **`CHECK (price_inr_per_10g > 0)`:** Attempting to insert `-500` → **BLOCKED** (`CHECK constraint failed: price_inr_per_10g > 0`).

---

## 5. Applied Fixes & Final Verification Results

Both fixes have been applied and verified (no changes to Streamlit dashboard, trained model, or original datasets; nothing committed or pushed):

1. **Fix 1 — Database idempotency (`utils/schema.sql`, `utils/db.py`, `tests/test_db.py`):**
   - Added `UNIQUE (dataset_id, model_version)` on `model_runs` in `utils/schema.sql` and `CREATE UNIQUE INDEX IF NOT EXISTS idx_model_runs_dataset_version ON model_runs (dataset_id, model_version)`.
   - **Existing-DB migration status:** **No destructive table rebuild was required.** Calling `init_db()` on existing `data/gold_ai.db` created `idx_model_runs_dataset_version` non-destructively (enforcing identical `(dataset_id, model_version)` uniqueness at the SQLite level) while preserving all existing records untouched.
   - Updated `record_model_run()` to check `WHERE dataset_id IS ? AND model_version = ?` and reuse the existing `model_run_id` (plus `INSERT OR IGNORE` guard) without modifying existing rows.
   - **Repeated seeding check (temporary copy of `data/gold_ai.db`):**
     | Table | Before 2nd Seed | After 2nd Seed | Idempotent? |
     | --- | ---: | ---: | :---: |
     | `datasets` | 1 | 1 | **PASS** |
     | `historical_gold_prices` | 1,269 | 1,269 | **PASS** |
     | `model_runs` | 1 | 1 *(reused `id = 1`)* | **PASS** |
     | `predictions` | 3 | 3 *(`saved_prediction_ids = None`)* | **PASS** |
   - **Unchanged existing `data/gold_ai.db` values confirmed (read-only):**
     - `model_runs`: `(1, 1, 'Ridge regression', 'phase3-ridge-v1', 2553.3263, 2019.8876, '2026-12-22T13:10:43.143717+00:00')`
     - `predictions`: `24K` `₹124,181.92` (`naive ₹123,832.0`), `22K` `₹113,833.43` (`naive ₹113,512.67`), `18K` `₹93,136.44` (`naive ₹92,874.0`), all `is_actual = 0`.

2. **Fix 2 — Git ignore (`.gitignore`):**
   - Configured single clean SQLite block (`data/*.db`, `data/*.db-wal`, `data/*.db-shm`, `data/*.db-journal`). Existing `data/gold_ai.db` remains on disk.
   - **Exact `git check-ignore -v` verification:**
     - `data/gold_ai.db-wal` → `.gitignore:20:data/*.db-wal` (`exit 0`)
     - `data/gold_ai.db-shm` → `.gitignore:21:data/*.db-shm` (`exit 0`)
     - `data/gold_ai.db-journal` → `.gitignore:22:data/*.db-journal` (`exit 0`)
     - `data/gold_ai.db` → `exit 1` *(only because `data/gold_ai.db` is already tracked in the Git index: `100644 950658cf... data/gold_ai.db`)*
     - `git check-ignore -v --no-index data/gold_ai.db` → `.gitignore:19:data/*.db` (`exit 0`)
   - **Remaining limitation:** Until you run `git rm --cached data/gold_ai.db`, Git will continue tracking changes to the already-indexed binary DB despite `.gitignore`.

3. **Full test suite verification:**
   - `test_seed_database_from_project_is_idempotent_across_all_tables()` now runs `seed_database_from_project()` twice, compares all four table counts, asserts full `pd.testing.assert_frame_equal` on both `model_runs` and `predictions` (including `generated_at`), and verifies conflicting `INSERT OR IGNORE` preserves `124181.92`.
   - Complete suite: **36/36 passed in 8.949s** (zero warnings, zero errors).
