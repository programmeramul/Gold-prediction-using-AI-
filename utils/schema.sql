-- SQLite schema for Indian Gold Price Prediction Using AI
-- Strictly separates historical market observations from generated predictions.

CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL UNIQUE,
    source_file TEXT NOT NULL,
    sha256 TEXT,
    currency TEXT NOT NULL DEFAULT 'INR',
    unit TEXT NOT NULL DEFAULT 'per 10g',
    primary_purity TEXT NOT NULL DEFAULT '24K' CHECK (primary_purity IN ('24K', '22K', '18K')),
    row_count INTEGER NOT NULL CHECK (row_count >= 0),
    date_start TEXT,
    date_end TEXT,
    backfilled_rows INTEGER NOT NULL DEFAULT 0 CHECK (backfilled_rows >= 0),
    recorded_rows INTEGER NOT NULL DEFAULT 0 CHECK (recorded_rows >= 0),
    missing_dates_json TEXT,
    notes TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS historical_gold_prices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL,
    price_date TEXT NOT NULL,
    purity TEXT NOT NULL CHECK (purity IN ('24K', '22K', '18K')),
    price_inr_per_10g REAL NOT NULL CHECK (price_inr_per_10g > 0),
    basis TEXT NOT NULL CHECK (basis IN ('backfilled', 'recorded', 'synthetic', 'unspecified')),
    is_scaled_view INTEGER NOT NULL DEFAULT 0 CHECK (is_scaled_view IN (0, 1)),
    created_at TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets (id) ON DELETE CASCADE,
    UNIQUE (dataset_id, price_date, purity)
);

CREATE TABLE IF NOT EXISTS model_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    purity TEXT NOT NULL DEFAULT '24K' CHECK (purity IN ('24K', '22K', '18K')),
    selection_scope TEXT NOT NULL,
    train_start TEXT NOT NULL,
    train_end TEXT NOT NULL,
    train_target_end TEXT NOT NULL,
    test_start TEXT NOT NULL,
    test_end TEXT NOT NULL,
    train_rows INTEGER NOT NULL CHECK (train_rows > 0),
    test_rows INTEGER NOT NULL CHECK (test_rows > 0),
    cv_rmse REAL,
    test_mae REAL,
    test_rmse REAL,
    test_mape REAL,
    test_r2 REAL,
    baseline_cv_rmse REAL,
    baseline_test_rmse REAL,
    beats_baseline_cv INTEGER NOT NULL DEFAULT 0 CHECK (beats_baseline_cv IN (0, 1)),
    beats_baseline_test INTEGER NOT NULL DEFAULT 0 CHECK (beats_baseline_test IN (0, 1)),
    residual_log_std REAL,
    metadata_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets (id) ON DELETE SET NULL,
    UNIQUE (dataset_id, model_version)
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_run_id INTEGER,
    generated_at TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    forecast_date TEXT NOT NULL,
    horizon_step INTEGER NOT NULL CHECK (horizon_step >= 1),
    horizon_days INTEGER NOT NULL CHECK (horizon_days >= 1),
    purity TEXT NOT NULL CHECK (purity IN ('24K', '22K', '18K')),
    purity_method TEXT NOT NULL CHECK (purity_method IN ('primary_24k_model', 'scaled_from_24k_model')),
    currency TEXT NOT NULL DEFAULT 'INR',
    unit TEXT NOT NULL DEFAULT 'per 10g',
    ml_predicted_inr_per_10g REAL NOT NULL CHECK (ml_predicted_inr_per_10g > 0),
    naive_baseline_inr_per_10g REAL NOT NULL CHECK (naive_baseline_inr_per_10g > 0),
    band_80_low REAL,
    band_80_high REAL,
    band_95_low REAL,
    band_95_high REAL,
    methodology TEXT NOT NULL,
    reliability_tier TEXT NOT NULL,
    uncertainty_basis TEXT NOT NULL,
    date_step_type TEXT NOT NULL DEFAULT 'calendar_days_includes_weekends_and_holidays',
    is_actual INTEGER NOT NULL DEFAULT 0 CHECK (is_actual = 0),
    FOREIGN KEY (model_run_id) REFERENCES model_runs (id) ON DELETE SET NULL,
    UNIQUE (model_run_id, as_of_date, forecast_date, horizon_days, purity)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_model_runs_dataset_version
    ON model_runs (dataset_id, model_version);

CREATE INDEX IF NOT EXISTS idx_hist_date_purity
    ON historical_gold_prices (price_date, purity);

CREATE INDEX IF NOT EXISTS idx_pred_forecast_purity
    ON predictions (forecast_date, purity);

CREATE INDEX IF NOT EXISTS idx_pred_as_of
    ON predictions (as_of_date, horizon_days);
