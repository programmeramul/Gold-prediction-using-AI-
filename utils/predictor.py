"""Phase 4 prediction engine using the persisted 24K Ridge model and naive baseline.

Predictions are strictly experimental academic outputs in INR per 10 grams and are
never presented as reliable future market forecasts. The naive last-price baseline
remains the stronger overall predictor on both CV and hold-out test RMSE.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.ml import FEATURE_COLUMNS, MODELS_DIR, build_feature_frame, load_saved_model

DEFAULT_MODEL_PATH = MODELS_DIR / "gold_24k_best_model.joblib"
DEFAULT_META_PATH = MODELS_DIR / "gold_24k_best_model_metadata.json"

SUPPORTED_HORIZONS: tuple[int, ...] = (1, 7, 30, 90)
PURITY_FACTORS: dict[str, float] = {
    "24K": 1.0,
    "22K": 22.0 / 24.0,
    "18K": 18.0 / 24.0,
}

# Minimum rows needed so ma_ratio_20 and rolling_vol_20d are defined (not NaN)
MIN_HISTORY_ROWS = 21

REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "model_name",
    "purity",
    "currency",
    "unit",
    "feature_columns",
    "metrics",
    "baseline",
)

UNCERTAINTY_BASIS = "gaussian_approximated_residual_bands"
UNCERTAINTY_CAVEAT = (
    "Gaussian-approximated residual bands scale the 24K measured out-of-sample 1-step residual "
    "log-return std dev (±1.2816σ ≈ 80%, ±1.96σ ≈ 95%). Gold returns are heavy-tailed, so these "
    "bands are approximate and NOT guaranteed confidence intervals."
)


@dataclass(frozen=True)
class LoadedPredictorArtifact:
    """Validated estimator and metadata loaded from disk."""

    estimator: Any
    metadata: dict[str, Any]
    model_path: Path
    meta_path: Path


@dataclass(frozen=True)
class NextDayPrediction:
    """Single-step experimental gold price projection paired with the naive baseline."""

    as_of_date: str
    target_date: str
    purity: str
    currency: str
    unit: str
    last_actual_inr_per_10g: float
    ml_predicted_inr_per_10g: float
    ml_predicted_log_return: float
    ml_predicted_pct_change: float
    naive_baseline_inr_per_10g: float
    ml_minus_naive_inr_per_10g: float
    band_80_low_inr_per_10g: float
    band_80_high_inr_per_10g: float
    band_95_low_inr_per_10g: float
    band_95_high_inr_per_10g: float
    residual_log_std: float
    model_name: str
    selection_scope: str
    beats_baseline_cv: bool
    beats_baseline_test: bool
    is_actual: bool
    prediction_type: str
    purity_method: str
    uncertainty_basis: str
    uncertainty_caveat: str
    warnings: tuple[str, ...]


def load_validated_predictor(
    model_path: Path = DEFAULT_MODEL_PATH,
    meta_path: Path = DEFAULT_META_PATH,
) -> LoadedPredictorArtifact:
    """Load and validate the persisted 24K Ridge estimator and metadata JSON."""
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Saved model file not found: {model_path}")
    if not Path(meta_path).is_file():
        raise FileNotFoundError(f"Saved model metadata file not found: {meta_path}")

    estimator, metadata = load_saved_model(Path(model_path), Path(meta_path))
    missing_keys = [key for key in REQUIRED_METADATA_KEYS if key not in metadata]
    if missing_keys:
        raise ValueError(f"Model metadata is missing required key(s): {missing_keys}")

    if metadata["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError(
            "Saved model feature_columns do not match utils.ml.FEATURE_COLUMNS. "
            f"Saved={metadata['feature_columns']}, Expected={FEATURE_COLUMNS}"
        )

    residual_std = float(metadata["metrics"].get("residual_log_std", 0.0))
    if not np.isfinite(residual_std) or residual_std <= 0:
        raise ValueError(
            f"Invalid residual_log_std in metadata: {metadata['metrics'].get('residual_log_std')}"
        )

    if not hasattr(estimator, "predict"):
        raise ValueError("Loaded artifact does not implement a .predict() method.")

    return LoadedPredictorArtifact(
        estimator=estimator,
        metadata=metadata,
        model_path=Path(model_path),
        meta_path=Path(meta_path),
    )


def validate_prediction_input(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize historical price input without fabricating observations."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input history DataFrame is empty.")

    for col in ("date", "close"):
        if col not in df.columns:
            raise ValueError(f"Input history is missing required column '{col}'.")

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    if work["date"].isna().any():
        bad = int(work["date"].isna().sum())
        raise ValueError(f"Input history contains {bad} invalid/unparseable date value(s).")

    if isinstance(work["date"].dtype, pd.DatetimeTZDtype):
        work["date"] = work["date"].dt.tz_localize(None)

    if work["date"].duplicated().any():
        dupes = int(work["date"].duplicated().sum())
        raise ValueError(
            f"Input history contains {dupes} duplicate date(s). Deduplicate before predicting."
        )

    work["close"] = pd.to_numeric(work["close"], errors="coerce")
    if work["close"].isna().any() or not np.isfinite(work["close"].to_numpy(dtype=float)).all():
        raise ValueError("Input history contains NaN or non-finite price values.")

    if (work["close"] <= 0).any():
        raise ValueError("Input history contains zero or negative price values.")

    work = work.sort_values("date").reset_index(drop=True)
    if len(work) < MIN_HISTORY_ROWS:
        raise ValueError(
            f"Need at least {MIN_HISTORY_ROWS} valid historical rows to compute rolling 20-day "
            f"features; received {len(work)}."
        )

    return work


def _detect_step_freq(dates: pd.Series) -> str:
    """Use daily calendar steps ('D') when >=15% of input rows fall on weekends, else 'B'.

    Neither mode accounts for Indian market holidays (MCX/IBJA/bullion closures).
    """
    weekend_share = float((dates.dt.day_of_week >= 5).mean())
    return "D" if weekend_share >= 0.15 else "B"


def _validate_purity(purity: str) -> str:
    norm = purity.strip().upper()
    if norm not in PURITY_FACTORS:
        raise ValueError(
            f"Unsupported purity '{purity}'. Choose from {tuple(PURITY_FACTORS.keys())}."
        )
    return norm


def _validate_features_finite(latest_x: pd.DataFrame) -> None:
    arr = latest_x.to_numpy(dtype=float)
    if np.isnan(arr).any() or not np.isfinite(arr).all():
        missing_cols = [
            col for col in latest_x.columns if not np.isfinite(float(latest_x[col].iloc[0]))
        ]
        raise ValueError(
            f"Latest feature vector has missing/non-finite values in: {missing_cols}"
        )


def predict_next_day(
    history_df: pd.DataFrame,
    artifact: LoadedPredictorArtifact | None = None,
    purity: str = "24K",
) -> NextDayPrediction:
    """Generate a single-step experimental next-day prediction + naive last-price baseline."""
    chosen_purity = _validate_purity(purity)
    loaded = artifact if artifact is not None else load_validated_predictor()
    clean = validate_prediction_input(history_df)

    feat = build_feature_frame(clean)
    latest_x = feat[FEATURE_COLUMNS].iloc[[-1]]
    _validate_features_finite(latest_x)

    pred_log_ret = float(loaded.estimator.predict(latest_x)[0])
    if not np.isfinite(pred_log_ret):
        raise ValueError("Model returned a non-finite log-return prediction.")
    pred_log_ret = float(np.clip(pred_log_ret, -0.10, 0.10))

    scale = PURITY_FACTORS[chosen_purity]
    last_close_24k = float(clean["close"].iloc[-1])
    last_close = last_close_24k * scale
    ml_close = last_close * float(np.exp(pred_log_ret))

    residual_std = float(loaded.metadata["metrics"]["residual_log_std"])
    log_mid = np.log(ml_close)
    b80_low = float(np.exp(log_mid - 1.2816 * residual_std))
    b80_high = float(np.exp(log_mid + 1.2816 * residual_std))
    b95_low = float(np.exp(log_mid - 1.96 * residual_std))
    b95_high = float(np.exp(log_mid + 1.96 * residual_std))

    as_of_dt = pd.Timestamp(clean["date"].iloc[-1])
    freq = _detect_step_freq(clean["date"])
    target_dt = pd.date_range(start=as_of_dt + pd.Timedelta(days=1), periods=1, freq=freq)[0]

    warnings_list = [
        "Experimental ML projection only — Ridge did NOT beat the naive last-price baseline on CV or test RMSE."
    ]
    if chosen_purity != "24K":
        warnings_list.append(
            f"{chosen_purity} values are scaled from the 24K model using exact factor {scale:.6f} "
            "(not an independent model)."
        )

    # Flag if recent history contains a calendar gap inside the trailing 20-row feature window
    recent_diffs = clean["date"].tail(MIN_HISTORY_ROWS).diff().dropna().dt.days
    max_gap = 1 if freq == "D" else 3
    if (recent_diffs > max_gap).any():
        warnings_list.append(
            "Trailing 20-day feature window contains a calendar gap; no missing prices were fabricated."
        )

    return NextDayPrediction(
        as_of_date=as_of_dt.strftime("%Y-%m-%d"),
        target_date=target_dt.strftime("%Y-%m-%d"),
        purity=chosen_purity,
        currency=str(loaded.metadata["currency"]),
        unit=str(loaded.metadata["unit"]),
        last_actual_inr_per_10g=round(last_close, 2),
        ml_predicted_inr_per_10g=round(ml_close, 2),
        ml_predicted_log_return=round(pred_log_ret, 6),
        ml_predicted_pct_change=round((np.exp(pred_log_ret) - 1.0) * 100.0, 4),
        naive_baseline_inr_per_10g=round(last_close, 2),
        ml_minus_naive_inr_per_10g=round(ml_close - last_close, 2),
        band_80_low_inr_per_10g=round(b80_low, 2),
        band_80_high_inr_per_10g=round(b80_high, 2),
        band_95_low_inr_per_10g=round(b95_low, 2),
        band_95_high_inr_per_10g=round(b95_high, 2),
        residual_log_std=residual_std,
        model_name=str(loaded.metadata["model_name"]),
        selection_scope=str(
            loaded.metadata.get("selection_scope", "best_ml_candidate_below_naive_baseline")
        ),
        beats_baseline_cv=bool(loaded.metadata.get("beats_baseline_cv", False)),
        beats_baseline_test=bool(loaded.metadata.get("beats_baseline_test", False)),
        is_actual=False,
        prediction_type="experimental_next_day_projection",
        purity_method="primary_24k_model" if chosen_purity == "24K" else "scaled_from_24k_model",
        uncertainty_basis=UNCERTAINTY_BASIS,
        uncertainty_caveat=UNCERTAINTY_CAVEAT,
        warnings=tuple(warnings_list),
    )


def generate_experimental_forecast(
    history_df: pd.DataFrame,
    horizon_days: int = 7,
    artifact: LoadedPredictorArtifact | None = None,
    purity: str = "24K",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate an exploratory forecast table for 1, 7, 30, or 90 steps alongside naive baseline.

    IMPORTANT: Multi-step horizons (7/30/90 days) recursively feed predicted values back into a
    1-day model. Errors compound rapidly and predictions are NOT reliable for medium/long horizons.
    """
    if horizon_days not in SUPPORTED_HORIZONS:
        raise ValueError(
            f"Unsupported horizon_days={horizon_days}. Choose one of {SUPPORTED_HORIZONS}."
        )

    chosen_purity = _validate_purity(purity)
    loaded = artifact if artifact is not None else load_validated_predictor()
    clean = validate_prediction_input(history_df)
    freq = _detect_step_freq(clean["date"])
    scale = PURITY_FACTORS[chosen_purity]

    residual_std = float(loaded.metadata["metrics"]["residual_log_std"])
    last_actual_24k = float(clean["close"].iloc[-1])
    naive_flat = round(last_actual_24k * scale, 2)

    working = clean[["date", "close"]].tail(120).copy().reset_index(drop=True)
    last_date = pd.Timestamp(working["date"].iloc[-1])
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days, freq=freq)

    rows: list[dict[str, Any]] = []
    for step, target_dt in enumerate(future_dates, start=1):
        feat = build_feature_frame(working)
        latest_x = feat[FEATURE_COLUMNS].iloc[[-1]]
        _validate_features_finite(latest_x)

        pred_log_ret = float(loaded.estimator.predict(latest_x)[0])
        if not np.isfinite(pred_log_ret):
            raise ValueError(f"Model returned non-finite prediction at step {step}.")
        pred_log_ret = float(np.clip(pred_log_ret, -0.08, 0.08))

        prev_24k = float(working["close"].iloc[-1])
        pred_24k = prev_24k * float(np.exp(pred_log_ret))
        pred_scaled = pred_24k * scale

        sigma_h = residual_std * np.sqrt(step)
        log_mid = np.log(pred_scaled)
        b80_low = float(np.exp(log_mid - 1.2816 * sigma_h))
        b80_high = float(np.exp(log_mid + 1.2816 * sigma_h))
        b95_low = float(np.exp(log_mid - 1.96 * sigma_h))
        b95_high = float(np.exp(log_mid + 1.96 * sigma_h))

        rows.append(
            {
                "date": target_dt.strftime("%Y-%m-%d"),
                "step": step,
                "purity": chosen_purity,
                "currency": str(loaded.metadata["currency"]),
                "unit": str(loaded.metadata["unit"]),
                "ml_predicted_inr_per_10g": round(pred_scaled, 2),
                "naive_baseline_inr_per_10g": naive_flat,
                "ml_minus_naive_inr_per_10g": round(pred_scaled - naive_flat, 2),
                "step_pct_change": round((np.exp(pred_log_ret) - 1.0) * 100.0, 4),
                "band_80_low": round(b80_low, 2),
                "band_80_high": round(b80_high, 2),
                "band_95_low": round(b95_low, 2),
                "band_95_high": round(b95_high, 2),
                "is_actual": False,
                "record_type": "experimental_prediction",
            }
        )

        working = pd.concat(
            [working, pd.DataFrame({"date": [target_dt], "close": [pred_24k]})],
            ignore_index=True,
        )

    is_multi_step = horizon_days > 1
    info = {
        "as_of_date": last_date.strftime("%Y-%m-%d"),
        "horizon_days": horizon_days,
        "frequency": freq,
        "date_step_type": (
            "calendar_days_includes_weekends_and_holidays"
            if freq == "D"
            else "weekday_business_days_no_indian_holidays"
        ),
        "indian_holidays_considered": False,
        "purity": chosen_purity,
        "purity_method": "primary_24k_model" if chosen_purity == "24K" else "scaled_from_24k_model",
        "model_name": str(loaded.metadata["model_name"]),
        "selection_scope": str(
            loaded.metadata.get("selection_scope", "best_ml_candidate_below_naive_baseline")
        ),
        "beats_baseline_cv": bool(loaded.metadata.get("beats_baseline_cv", False)),
        "methodology": (
            "direct_one_step_projection"
            if not is_multi_step
            else "experimental_recursive_one_step"
        ),
        "reliability_tier": (
            "experimental_single_step_only"
            if not is_multi_step
            else "exploratory_only_compounds_error"
        ),
        "uncertainty_basis": UNCERTAINTY_BASIS,
        "uncertainty_caveat": UNCERTAINTY_CAVEAT,
        "limitations": [
            "ML model (Ridge) did NOT beat the naive last-price baseline on TimeSeriesSplit CV or hold-out test RMSE.",
            *(
                [
                    f"Horizon={horizon_days} days uses recursive 1-step iteration; forecast errors compound at each step and predictions are NOT reliable."
                ]
                if is_multi_step
                else []
            ),
            "Gaussian-approximated residual bands assume independent normal errors and are NOT guaranteed confidence intervals.",
            "Indian market holidays (MCX/IBJA/bullion closures) are NOT modeled; steps are calendar days ('D') for 7-day data or weekdays ('B') otherwise.",
            "No exogenous macroeconomic predictors (USD/INR, COMEX spot, RBI/Fed rates, tariffs) are included.",
        ],
    }
    return pd.DataFrame(rows), info


def forecast_to_csv_bytes(forecast_df: pd.DataFrame) -> bytes:
    """Serialize a forecast DataFrame to UTF-8 CSV bytes for download."""
    return forecast_df.to_csv(index=False).encode("utf-8")
