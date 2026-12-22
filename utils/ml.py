"""Leak-free feature engineering, model training, evaluation, and forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_LABELS: dict[str, str] = {
    "ret_1d": "1-day return",
    "ret_2d": "2-day return",
    "ret_3d": "3-day return",
    "ret_5d": "5-day return",
    "ret_10d": "10-day return",
    "ret_21d": "21-day return",
    "ma_ratio_5": "Price vs. 5-day SMA",
    "ma_ratio_10": "Price vs. 10-day SMA",
    "ma_ratio_20": "Price vs. 20-day SMA",
    "ma_ratio_50": "Price vs. 50-day SMA",
    "vol_10d": "10-day volatility",
    "vol_20d": "20-day volatility",
    "rsi_14": "14-day RSI",
    "dow_sin": "Day of week (sin)",
    "dow_cos": "Day of week (cos)",
    "month_sin": "Month (sin)",
    "month_cos": "Month (cos)",
}

FEATURE_COLUMNS: list[str] = list(FEATURE_LABELS.keys())

MODEL_OPTIONS: list[str] = [
    "Ridge regression",
    "Random forest",
    "Gradient boosting",
    "Extra trees",
]


@dataclass
class TrainedModelResult:
    """Artifacts and evaluation metrics for a single trained model."""

    name: str
    estimator: Any
    mae: float
    rmse: float
    mape: float
    r2: float
    directional_accuracy: float
    residual_log_std: float
    predictions: pd.DataFrame
    feature_importance: pd.DataFrame


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(window, min_periods=window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window, min_periods=window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return (rsi.fillna(50.0) / 100.0).clip(0.0, 1.0)


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free features at time t using only data available at or before t."""
    work = df.sort_values("date").copy()
    close = work["close"].astype(float)
    log_close = np.log(close)
    log_ret = log_close.diff()

    feat = pd.DataFrame(index=work.index)
    feat["date"] = work["date"]
    feat["close"] = close

    for lag in (1, 2, 3, 5, 10, 21):
        feat[f"ret_{lag}d"] = log_close.diff(lag)

    for window in (5, 10, 20, 50):
        sma = close.rolling(window, min_periods=window).mean()
        feat[f"ma_ratio_{window}"] = close / sma - 1.0

    feat["vol_10d"] = log_ret.rolling(10, min_periods=10).std()
    feat["vol_20d"] = log_ret.rolling(20, min_periods=20).std()
    feat["rsi_14"] = _compute_rsi(close, window=14)

    dow = pd.to_datetime(work["date"]).dt.day_of_week.astype(float)
    month = pd.to_datetime(work["date"]).dt.month.astype(float)
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    feat["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    feat["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    return feat


def build_supervised_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Build supervised rows predicting next-day log return from day-t features."""
    feat = build_feature_frame(df)
    feat["next_date"] = feat["date"].shift(-1)
    feat["next_close"] = feat["close"].shift(-1)
    feat["target_log_ret"] = np.log(feat["next_close"] / feat["close"])
    return feat.dropna(subset=FEATURE_COLUMNS + ["target_log_ret", "next_date", "next_close"]).reset_index(
        drop=True
    )


def _make_estimator(name: str, params: dict[str, Any] | None = None) -> Any:
    cfg = params or {}
    if name == "Ridge regression":
        alpha = float(cfg.get("ridge_alpha", 10.0))
        return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=alpha))])
    if name == "Random forest":
        return RandomForestRegressor(
            n_estimators=int(cfg.get("n_estimators", 200)),
            max_depth=int(cfg.get("max_depth", 8)),
            min_samples_leaf=4,
            random_state=42,
            n_jobs=1,
        )
    if name == "Gradient boosting":
        return GradientBoostingRegressor(
            n_estimators=int(cfg.get("n_estimators", 150)),
            max_depth=int(cfg.get("gb_max_depth", 3)),
            learning_rate=float(cfg.get("learning_rate", 0.05)),
            subsample=0.85,
            random_state=42,
        )
    if name == "Extra trees":
        return ExtraTreesRegressor(
            n_estimators=int(cfg.get("n_estimators", 200)),
            max_depth=int(cfg.get("max_depth", 8)),
            min_samples_leaf=4,
            random_state=42,
            n_jobs=1,
        )
    raise ValueError(f"Unsupported model: {name}")


def _extract_feature_importance(estimator: Any) -> pd.DataFrame:
    if isinstance(estimator, Pipeline):
        model = estimator.named_steps["model"]
        raw = np.abs(np.asarray(model.coef_, dtype=float))
    else:
        raw = np.asarray(estimator.feature_importances_, dtype=float)

    total = float(raw.sum())
    normalized = raw / total if total > 0 else raw
    frame = pd.DataFrame(
        {
            "feature": [FEATURE_LABELS[col] for col in FEATURE_COLUMNS],
            "importance": normalized,
        }
    )
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)


def compute_naive_baseline(test_df: pd.DataFrame) -> dict[str, float]:
    """Evaluate a zero-return random-walk baseline (tomorrow == today)."""
    actual = test_df["next_close"].to_numpy(dtype=float)
    pred = test_df["close"].to_numpy(dtype=float)
    mae = float(mean_absolute_error(actual, pred))
    rmse = float(np.sqrt(mean_squared_error(actual, pred)))
    mape = float(np.mean(np.abs((actual - pred) / actual)))
    r2 = float(r2_score(actual, pred))
    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2, "directional_accuracy": 0.5}


def train_and_evaluate(
    df: pd.DataFrame,
    selected_models: list[str],
    test_size_pct: int = 20,
    model_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Chronologically split data, train selected models, and evaluate in price space."""
    if not selected_models:
        raise ValueError("Select at least one model to train.")

    supervised = build_supervised_dataset(df)
    if len(supervised) < 60:
        raise ValueError(
            "Not enough rows after feature engineering (need at least 60 supervised rows)."
        )

    split_idx = int(len(supervised) * (1.0 - test_size_pct / 100.0))
    split_idx = max(30, min(len(supervised) - 15, split_idx))

    train_df = supervised.iloc[:split_idx].copy()
    test_df = supervised.iloc[split_idx:].copy()

    x_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target_log_ret"].to_numpy(dtype=float)
    x_test = test_df[FEATURE_COLUMNS]
    y_test_ret = test_df["target_log_ret"].to_numpy(dtype=float)

    base_close = test_df["close"].to_numpy(dtype=float)
    actual_close = test_df["next_close"].to_numpy(dtype=float)

    results: dict[str, TrainedModelResult] = {}
    for model_name in selected_models:
        estimator = _make_estimator(model_name, model_params)
        estimator.fit(x_train, y_train)
        pred_ret = np.asarray(estimator.predict(x_test), dtype=float)
        # Keep daily return predictions bounded against wild outliers on small datasets
        pred_ret_clipped = np.clip(pred_ret, -0.10, 0.10)
        pred_close = base_close * np.exp(pred_ret_clipped)

        mae = float(mean_absolute_error(actual_close, pred_close))
        rmse = float(np.sqrt(mean_squared_error(actual_close, pred_close)))
        mape = float(np.mean(np.abs((actual_close - pred_close) / actual_close)))
        r2 = float(r2_score(actual_close, pred_close))
        dir_acc = float(np.mean(np.sign(pred_ret_clipped) == np.sign(y_test_ret)))
        residuals = y_test_ret - pred_ret_clipped
        residual_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.01

        pred_frame = pd.DataFrame(
            {
                "date": pd.to_datetime(test_df["next_date"]).values,
                "actual": np.round(actual_close, 2),
                "predicted": np.round(pred_close, 2),
                "error": np.round(actual_close - pred_close, 2),
                "abs_pct_error": np.abs((actual_close - pred_close) / actual_close),
            }
        )

        results[model_name] = TrainedModelResult(
            name=model_name,
            estimator=estimator,
            mae=mae,
            rmse=rmse,
            mape=mape,
            r2=r2,
            directional_accuracy=dir_acc,
            residual_log_std=max(residual_std, 1e-4),
            predictions=pred_frame,
            feature_importance=_extract_feature_importance(estimator),
        )

    summary_rows = []
    for res in results.values():
        summary_rows.append(
            {
                "Model": res.name,
                "MAE ($)": res.mae,
                "RMSE ($)": res.rmse,
                "MAPE": res.mape,
                "R²": res.r2,
                "Direction accuracy": res.directional_accuracy,
            }
        )
    baseline = compute_naive_baseline(test_df)
    summary_rows.append(
        {
            "Model": "Naive baseline (last price)",
            "MAE ($)": baseline["mae"],
            "RMSE ($)": baseline["rmse"],
            "MAPE": baseline["mape"],
            "R²": baseline["r2"],
            "Direction accuracy": baseline["directional_accuracy"],
        }
    )

    leaderboard = (
        pd.DataFrame(summary_rows).sort_values("RMSE ($)", ascending=True).reset_index(drop=True)
    )

    return {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_start": train_df["date"].iloc[0],
        "train_end": train_df["date"].iloc[-1],
        "test_start": test_df["next_date"].iloc[0],
        "test_end": test_df["next_date"].iloc[-1],
        "results": results,
        "baseline": baseline,
        "leaderboard": leaderboard,
    }


def generate_forecast(
    df: pd.DataFrame,
    estimator: Any,
    horizon_days: int,
    residual_log_std: float,
    monthly_scenario_pct: float = 0.0,
    freq: str = "B",
) -> pd.DataFrame:
    """Recursively forecast future gold prices with empirical uncertainty bands."""
    history = df.sort_values("date")[["date", "close"]].copy().tail(120).reset_index(drop=True)
    last_date = pd.to_datetime(history["date"].iloc[-1])
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days, freq=freq)

    steps_per_month = 30.0 if freq == "D" else 21.0
    # Convert optional monthly what-if shock into a per-step log drift
    daily_scenario_drift = np.log1p(monthly_scenario_pct / 100.0) / steps_per_month

    rows: list[dict[str, Any]] = []
    for step, next_dt in enumerate(future_dates, start=1):
        feat_frame = build_feature_frame(history)
        latest_x = feat_frame[FEATURE_COLUMNS].iloc[[-1]]
        pred_log_ret = float(estimator.predict(latest_x)[0]) + daily_scenario_drift
        pred_log_ret = float(np.clip(pred_log_ret, -0.08, 0.08))

        prev_close = float(history["close"].iloc[-1])
        pred_close = prev_close * float(np.exp(pred_log_ret))

        sigma_h = residual_log_std * np.sqrt(step)
        log_mid = np.log(pred_close)
        p10 = float(np.exp(log_mid - 1.2816 * sigma_h))
        p90 = float(np.exp(log_mid + 1.2816 * sigma_h))
        p025 = float(np.exp(log_mid - 1.96 * sigma_h))
        p975 = float(np.exp(log_mid + 1.96 * sigma_h))

        rows.append(
            {
                "date": next_dt,
                "step": step,
                "p50": round(pred_close, 2),
                "p10": round(p10, 2),
                "p90": round(p90, 2),
                "p025": round(p025, 2),
                "p975": round(p975, 2),
                "daily_return_pct": round((np.exp(pred_log_ret) - 1.0) * 100.0, 3),
                "band_80_width": round(p90 - p10, 2),
                "band_95_width": round(p975 - p025, 2),
            }
        )

        history = pd.concat(
            [history, pd.DataFrame({"date": [next_dt], "close": [pred_close]})],
            ignore_index=True,
        )

    return pd.DataFrame(rows)
