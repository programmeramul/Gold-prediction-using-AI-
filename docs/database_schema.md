# Phase 5 SQLite Database Schema & Architecture

**Engine:** Python built-in `sqlite3` (no PostgreSQL, MongoDB, or Docker)  
**Default file:** `data/gold_ai.db`  
**Schema DDL:** `utils/schema.sql`  
**Access module:** `utils/db.py`

---

## 1. Entity-Relationship Overview

```mermaid
erDiagram
    datasets ||--o{ historical_gold_prices : "contains"
    datasets ||--o{ model_runs : "trains"
    model_runs ||--o{ predictions : "generates"

    datasets {
        INTEGER id PK
        TEXT dataset_name UK
        TEXT source_file
        TEXT sha256
        TEXT currency
        TEXT unit
        TEXT primary_purity
        INTEGER row_count
        INTEGER backfilled_rows
        INTEGER recorded_rows
    }

    historical_gold_prices {
        INTEGER id PK
        INTEGER dataset_id FK
        TEXT price_date
        TEXT purity
        REAL price_inr_per_10g
        TEXT basis
        INTEGER is_scaled_view
    }

    model_runs {
        INTEGER id PK
        INTEGER dataset_id FK
        TEXT model_name
        TEXT model_version
        TEXT purity
        TEXT selection_scope
        REAL cv_rmse
        REAL test_rmse
        REAL baseline_cv_rmse
        INTEGER beats_baseline_cv
    }

    predictions {
        INTEGER id PK
        INTEGER model_run_id FK
        TEXT as_of_date
        TEXT forecast_date
        INTEGER horizon_step
        INTEGER horizon_days
        TEXT purity
        TEXT purity_method
        REAL ml_predicted_inr_per_10g
        REAL naive_baseline_inr_per_10g
        INTEGER is_actual
    }
```

---

## 2. Key Integrity & Safety Guarantees

1. **Strict separation of actuals vs. predictions:**
   - Market observations live exclusively in `historical_gold_prices`.
   - Model outputs live exclusively in `predictions`, with `CHECK (is_actual = 0)` enforced by SQLite itself — it is impossible to record a prediction as an actual market price.
2. **Duplicate prevention:**
   - `datasets`: `UNIQUE (dataset_name)`
   - `historical_gold_prices`: `UNIQUE (dataset_id, price_date, purity)`
   - `predictions`: `UNIQUE (model_run_id, as_of_date, forecast_date, horizon_days, purity)`
3. **24K primary vs. 22K/18K scaled views:**
   - `historical_gold_prices.is_scaled_view = 0` for `24K` and `1` for `22K` / `18K`.
   - `predictions.purity_method` distinguishes `'primary_24k_model'` from `'scaled_from_24k_model'`.
4. **Provenance preservation:**
   - `historical_gold_prices.basis` preserves `'backfilled'` vs `'recorded'` (`370` vs `53` for `bhavflow-daily-rates`).
   - `model_runs` stores `model_version`, `selection_scope`, `train_start`/`train_end`/`train_target_end`, `test_start`/`test_end`, baseline RMSEs, and full `metadata_json`.
   - `predictions` stores `methodology`, `reliability_tier`, `uncertainty_basis` (`gaussian_approximated_residual_bands`), and `date_step_type`.
5. **Security & transaction safety:**
   - Every query uses `?` parameterized placeholders (zero string interpolation of values).
   - `connect_db()` enables `PRAGMA foreign_keys = ON`, commits atomically on exit, rolls back on error, and wraps failures in `DatabaseError`.
6. **Schema validation:**
   - Validated against `database-schema-validator` (no `DROP TABLE`, all `snake_case` tables, every table has `id` as `PRIMARY KEY`).
