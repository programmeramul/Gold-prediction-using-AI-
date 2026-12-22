"""Leak-free feature engineering, time-series ML comparison, diagnostics, and persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

FEATURE_LABELS: dict[str, str] = {
    "daily_pct_change": "Daily % return (t)",
    "lag_1_ret": "Lag-1 return (t-1)",
    "lag_2_ret": "Lag-2 return (t-2)",
    "lag_3_ret": "Lag-3 return (t-3)",
    "ma_ratio_7": "Price vs. 7-day SMA",
    "ma_ratio_14": "Price vs. 14-day SMA",
    "ma_ratio_20": "Price vs. 20-day SMA",
    "rolling_vol_14d": "14-day return volatility",
    "rolling_vol_20d": "20-day return volatility",
    "dow_sin": "Day of week (sin)",
    "dow_cos": "Day of week (cos)",
}

FEATURE_COLUMNS: list[str] = list(FEATURE_LABELS.keys())

MODEL_OPTIONS: list[str] = [
    "Ridge regression",
    "Random forest",
    "Gradient boosting",
    "Extra trees",
]

PLOTLY_BG = "#0C1117"
PLOTLY_PANEL = "#080B0F"
PLOTLY_GRID = "#1A222D"
PLOTLY_TEXT = "#E2E8F0"
GOLD_ACCENT = "#FFD43B"
BLUE_ACCENT = "#4DA6FF"
GREEN_ACCENT = "#00C176"
RED_ACCENT = "#FF4D5A"


@dataclass
class TrainedModelResult:
    """Artifacts, CV/train/test metrics, and diagnostics for a single trained model."""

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
    train_mae: float = 0.0
    train_rmse: float = 0.0
    train_r2: float = 0.0
    cv_mae_mean: float = 0.0
    cv_rmse_mean: float = 0.0
    cv_rmse_std: float = 0.0
    overfit_ratio: float = 1.0


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build lean, leak-free features at day t using only data available at or before t.

    Tree models cannot extrapolate beyond training price peaks, so model features encode
    stationary returns, price-to-SMA ratios, rolling volatility, and cyclical weekday terms.
    Raw lag prices and SMAs are attached as reference columns outside FEATURE_COLUMNS.
    """
    work = df.sort_values("date").copy().reset_index(drop=True)
    dates = pd.to_datetime(work["date"])
    close = work["close"].astype(float)
    pct_ret = close.pct_change()
    log_ret = np.log(close / close.shift(1))

    feat = pd.DataFrame(index=work.index)
    feat["date"] = dates
    feat["close"] = close
    if "basis" in work.columns:
        feat["basis"] = work["basis"].astype(str)

    # Reference raw price lags & SMAs (kept outside FEATURE_COLUMNS for inspection)
    feat["lag_1_price"] = close.shift(1)
    feat["lag_2_price"] = close.shift(2)
    feat["lag_3_price"] = close.shift(3)
    for window in (7, 14, 20):
        sma = close.rolling(window, min_periods=window).mean()
        feat[f"ma_{window}"] = sma
        feat[f"ma_ratio_{window}"] = close / sma - 1.0

    # Stationary model features (11 total — lean for a ~423-row series)
    feat["daily_pct_change"] = pct_ret
    feat["lag_1_ret"] = log_ret.shift(1)
    feat["lag_2_ret"] = log_ret.shift(2)
    feat["lag_3_ret"] = log_ret.shift(3)
    feat["rolling_vol_14d"] = log_ret.rolling(14, min_periods=14).std()
    feat["rolling_vol_20d"] = log_ret.rolling(20, min_periods=20).std()

    dow = dates.dt.day_of_week.astype(float)
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    return feat


def build_supervised_dataset(df: pd.DataFrame, exclude_gap_transitions: bool = True) -> pd.DataFrame:
    """Create supervised rows predicting next-day log return from day-t features.

    When exclude_gap_transitions is True, rows whose feature-to-target step crosses a
    missing calendar day (step_days != 1 for 7-day series, or step_days > 3 for weekday
    series) are flagged and excluded rather than fabricated or treated as 1-day returns.
    """
    feat = build_feature_frame(df)
    feat["next_date"] = feat["date"].shift(-1)
    feat["next_close"] = feat["close"].shift(-1)
    if "basis" in feat.columns:
        feat["next_basis"] = feat["basis"].shift(-1)
    feat["target_log_ret"] = np.log(feat["next_close"] / feat["close"])
    feat["step_days"] = (feat["next_date"] - feat["date"]).dt.days

    weekend_share = float((feat["date"].dt.day_of_week >= 5).mean()) if len(feat) else 0.0
    max_valid_step = 1 if weekend_share >= 0.15 else 3
    feat["is_gap_transition"] = feat["step_days"] > max_valid_step

    supervised = feat.dropna(
        subset=FEATURE_COLUMNS + ["target_log_ret", "next_date", "next_close"]
    )
    if exclude_gap_transitions:
        supervised = supervised[~supervised["is_gap_transition"]]
    return supervised.reset_index(drop=True)


def _make_estimator(name: str, params: dict[str, Any] | None = None) -> Any:
    """Create conservatively regularized regressors suited to small daily series."""
    cfg = params or {}
    if name == "Ridge regression":
        alpha = float(cfg.get("ridge_alpha", 50.0))
        return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=alpha))])
    if name == "Random forest":
        return RandomForestRegressor(
            n_estimators=int(cfg.get("n_estimators", 150)),
            max_depth=int(cfg.get("max_depth", 4)),
            min_samples_leaf=int(cfg.get("min_samples_leaf", 8)),
            random_state=42,
            n_jobs=1,
        )
    if name == "Gradient boosting":
        return GradientBoostingRegressor(
            n_estimators=int(cfg.get("n_estimators", 80)),
            max_depth=int(cfg.get("gb_max_depth", 2)),
            learning_rate=float(cfg.get("learning_rate", 0.03)),
            min_samples_leaf=int(cfg.get("min_samples_leaf", 8)),
            subsample=0.85,
            random_state=42,
        )
    if name == "Extra trees":
        return ExtraTreesRegressor(
            n_estimators=int(cfg.get("n_estimators", 150)),
            max_depth=int(cfg.get("max_depth", 4)),
            min_samples_leaf=int(cfg.get("min_samples_leaf", 8)),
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
    return (
        pd.DataFrame(
            {
                "feature": [FEATURE_LABELS[col] for col in FEATURE_COLUMNS],
                "feature_key": FEATURE_COLUMNS,
                "importance": normalized,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _price_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    nonzero = actual != 0
    mape = float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])))
    r2 = float(r2_score(actual, predicted))
    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2}


def compute_naive_baseline(test_df: pd.DataFrame) -> dict[str, float]:
    """Evaluate a zero-return random-walk baseline (tomorrow == today)."""
    actual = test_df["next_close"].to_numpy(dtype=float)
    pred = test_df["close"].to_numpy(dtype=float)
    metrics = _price_metrics(actual, pred)
    metrics["directional_accuracy"] = 0.5
    return metrics


def _compute_timeseries_cv(
    model_name: str,
    train_df: pd.DataFrame,
    model_params: dict[str, Any] | None = None,
    n_splits: int = 5,
) -> dict[str, float]:
    """Run expanding-window TimeSeriesSplit CV inside the training window only."""
    effective_splits = min(n_splits, max(2, len(train_df) // 40))
    tscv = TimeSeriesSplit(n_splits=effective_splits)

    x_all = train_df[FEATURE_COLUMNS]
    y_all = train_df["target_log_ret"].to_numpy(dtype=float)
    base_all = train_df["close"].to_numpy(dtype=float)
    actual_all = train_df["next_close"].to_numpy(dtype=float)

    rmses: list[float] = []
    maes: list[float] = []
    for tr_idx, val_idx in tscv.split(x_all):
        est = _make_estimator(model_name, model_params)
        est.fit(x_all.iloc[tr_idx], y_all[tr_idx])
        pred_ret = np.clip(np.asarray(est.predict(x_all.iloc[val_idx]), dtype=float), -0.10, 0.10)
        pred_close = base_all[val_idx] * np.exp(pred_ret)
        m = _price_metrics(actual_all[val_idx], pred_close)
        rmses.append(m["rmse"])
        maes.append(m["mae"])

    return {
        "cv_mae_mean": float(np.mean(maes)),
        "cv_rmse_mean": float(np.mean(rmses)),
        "cv_rmse_std": float(np.std(rmses, ddof=1)) if len(rmses) > 1 else 0.0,
    }


def _compute_baseline_cv_rmse(train_df: pd.DataFrame, n_splits: int = 5) -> float:
    effective_splits = min(n_splits, max(2, len(train_df) // 40))
    tscv = TimeSeriesSplit(n_splits=effective_splits)
    base_all = train_df["close"].to_numpy(dtype=float)
    actual_all = train_df["next_close"].to_numpy(dtype=float)
    rmses = [
        float(np.sqrt(mean_squared_error(actual_all[val_idx], base_all[val_idx])))
        for _, val_idx in tscv.split(train_df)
    ]
    return float(np.mean(rmses))


def train_and_evaluate(
    df: pd.DataFrame,
    selected_models: list[str],
    test_size_pct: int = 20,
    model_params: dict[str, Any] | None = None,
    n_cv_splits: int = 5,
) -> dict[str, Any]:
    """Chronologically split data, run TimeSeriesSplit CV, and evaluate on identical test rows."""
    if not selected_models:
        raise ValueError("Select at least one model to train.")

    supervised_all = build_supervised_dataset(df, exclude_gap_transitions=False)
    supervised = supervised_all[~supervised_all["is_gap_transition"]].copy().reset_index(drop=True)
    excluded_gap_rows = int(len(supervised_all) - len(supervised))
    if len(supervised) < 60:
        raise ValueError(
            "Not enough rows after feature engineering (need at least 60 supervised rows)."
        )

    split_idx = int(len(supervised) * (1.0 - test_size_pct / 100.0))
    split_idx = max(30, min(len(supervised) - 15, split_idx))

    train_df = supervised.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = supervised.iloc[split_idx:].copy().reset_index(drop=True)

    x_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target_log_ret"].to_numpy(dtype=float)
    base_train = train_df["close"].to_numpy(dtype=float)
    actual_train = train_df["next_close"].to_numpy(dtype=float)

    x_test = test_df[FEATURE_COLUMNS]
    y_test_ret = test_df["target_log_ret"].to_numpy(dtype=float)
    base_test = test_df["close"].to_numpy(dtype=float)
    actual_test = test_df["next_close"].to_numpy(dtype=float)

    baseline = compute_naive_baseline(test_df)
    baseline_cv_rmse = _compute_baseline_cv_rmse(train_df, n_splits=n_cv_splits)

    results: dict[str, TrainedModelResult] = {}
    for model_name in selected_models:
        cv_stats = _compute_timeseries_cv(
            model_name, train_df, model_params=model_params, n_splits=n_cv_splits
        )
        estimator = _make_estimator(model_name, model_params)
        estimator.fit(x_train, y_train)

        train_pred_ret = np.clip(np.asarray(estimator.predict(x_train), dtype=float), -0.10, 0.10)
        train_pred_close = base_train * np.exp(train_pred_ret)
        tr_metrics = _price_metrics(actual_train, train_pred_close)

        pred_ret = np.clip(np.asarray(estimator.predict(x_test), dtype=float), -0.10, 0.10)
        pred_close = base_test * np.exp(pred_ret)
        te_metrics = _price_metrics(actual_test, pred_close)

        dir_acc = float(np.mean(np.sign(pred_ret) == np.sign(y_test_ret)))
        residuals = y_test_ret - pred_ret
        residual_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.01
        overfit_ratio = te_metrics["rmse"] / tr_metrics["rmse"] if tr_metrics["rmse"] > 0 else 1.0

        pred_data: dict[str, Any] = {
            "date": pd.to_datetime(test_df["next_date"]).values,
            "actual": np.round(actual_test, 2),
            "predicted": np.round(pred_close, 2),
            "error": np.round(actual_test - pred_close, 2),
            "abs_pct_error": np.abs((actual_test - pred_close) / actual_test),
        }
        if "next_basis" in test_df.columns:
            pred_data["basis"] = test_df["next_basis"].values

        results[model_name] = TrainedModelResult(
            name=model_name,
            estimator=estimator,
            mae=te_metrics["mae"],
            rmse=te_metrics["rmse"],
            mape=te_metrics["mape"],
            r2=te_metrics["r2"],
            directional_accuracy=dir_acc,
            residual_log_std=max(residual_std, 1e-4),
            predictions=pd.DataFrame(pred_data),
            feature_importance=_extract_feature_importance(estimator),
            train_mae=tr_metrics["mae"],
            train_rmse=tr_metrics["rmse"],
            train_r2=tr_metrics["r2"],
            cv_mae_mean=cv_stats["cv_mae_mean"],
            cv_rmse_mean=cv_stats["cv_rmse_mean"],
            cv_rmse_std=cv_stats["cv_rmse_std"],
            overfit_ratio=overfit_ratio,
        )

    summary_rows = []
    for res in results.values():
        summary_rows.append(
            {
                "Model": res.name,
                "CV RMSE": res.cv_rmse_mean,
                "Train RMSE": res.train_rmse,
                "MAE ($)": res.mae,
                "RMSE ($)": res.rmse,
                "MAPE": res.mape,
                "R²": res.r2,
                "Direction accuracy": res.directional_accuracy,
                "Overfit ratio": res.overfit_ratio,
            }
        )
    summary_rows.append(
        {
            "Model": "Naive baseline (last price)",
            "CV RMSE": baseline_cv_rmse,
            "Train RMSE": np.nan,
            "MAE ($)": baseline["mae"],
            "RMSE ($)": baseline["rmse"],
            "MAPE": baseline["mape"],
            "R²": baseline["r2"],
            "Direction accuracy": baseline["directional_accuracy"],
            "Overfit ratio": np.nan,
        }
    )

    leaderboard = (
        pd.DataFrame(summary_rows).sort_values("CV RMSE", ascending=True).reset_index(drop=True)
    )

    # Select best ML model by lowest TimeSeriesSplit CV RMSE (avoid chasing test noise / train R²)
    best_ml_name = min(results.values(), key=lambda r: r.cv_rmse_mean).name
    beats_baseline_cv = results[best_ml_name].cv_rmse_mean < baseline_cv_rmse
    beats_baseline_test = results[best_ml_name].rmse < baseline["rmse"]

    test_basis_counts: dict[str, int] = {}
    if "next_basis" in test_df.columns:
        test_basis_counts = {
            str(k): int(v) for k, v in test_df["next_basis"].value_counts().to_dict().items()
        }
    train_basis_counts: dict[str, int] = {}
    if "next_basis" in train_df.columns:
        train_basis_counts = {
            str(k): int(v) for k, v in train_df["next_basis"].value_counts().to_dict().items()
        }

    return {
        "supervised_rows": len(supervised),
        "excluded_gap_rows": excluded_gap_rows,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_start": train_df["date"].iloc[0],
        "train_end": train_df["date"].iloc[-1],
        "train_target_end": train_df["next_date"].iloc[-1],
        "test_start": test_df["next_date"].iloc[0],
        "test_end": test_df["next_date"].iloc[-1],
        "train_basis_counts": train_basis_counts,
        "test_basis_counts": test_basis_counts,
        "feature_columns": list(FEATURE_COLUMNS),
        "results": results,
        "baseline": baseline,
        "baseline_cv_rmse": baseline_cv_rmse,
        "best_ml_model": best_ml_name,
        "beats_baseline_cv": beats_baseline_cv,
        "beats_baseline_test": beats_baseline_test,
        "leaderboard": leaderboard,
    }


def save_trained_model(
    result: TrainedModelResult,
    eval_bundle: dict[str, Any],
    purity: str = "24K",
    currency: str = "INR",
    unit: str = "per 10g",
    dataset_name: str = "gold_24k_inr_per_10g.csv",
    output_dir: Path = MODELS_DIR,
) -> tuple[Path, Path]:
    """Persist a trained scikit-learn estimator and full metadata JSON with joblib."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"gold_{purity.lower()}_best_model"
    model_path = output_dir / f"{stem}.joblib"
    meta_path = output_dir / f"{stem}_metadata.json"

    joblib.dump(result.estimator, model_path)

    beats_cv = bool(eval_bundle["beats_baseline_cv"])
    selection_scope = (
        "best_ml_candidate_beats_naive_baseline"
        if beats_cv
        else "best_ml_candidate_below_naive_baseline"
    )
    selection_note = (
        f"{result.name} is the best ML candidate by TimeSeriesSplit CV RMSE "
        + (
            "and outperformed the naive last-price baseline."
            if beats_cv
            else "but does NOT beat the naive last-price baseline (naive baseline is the best overall predictor)."
        )
    )

    metadata = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": result.name,
        "selection_scope": selection_scope,
        "selection_note": selection_note,
        "target": "next-day log return (reconstructed to price via base_close * exp(pred_ret))",
        "purity": purity,
        "currency": currency,
        "unit": unit,
        "dataset_name": dataset_name,
        "feature_columns": list(FEATURE_COLUMNS),
        "supervised_rows": int(eval_bundle["supervised_rows"]),
        "excluded_gap_rows": int(eval_bundle.get("excluded_gap_rows", 0)),
        "train_rows": int(eval_bundle["train_rows"]),
        "test_rows": int(eval_bundle["test_rows"]),
        "train_start": pd.Timestamp(eval_bundle["train_start"]).strftime("%Y-%m-%d"),
        "train_end": pd.Timestamp(eval_bundle["train_end"]).strftime("%Y-%m-%d"),
        "train_target_end": pd.Timestamp(eval_bundle["train_target_end"]).strftime("%Y-%m-%d"),
        "test_start": pd.Timestamp(eval_bundle["test_start"]).strftime("%Y-%m-%d"),
        "test_end": pd.Timestamp(eval_bundle["test_end"]).strftime("%Y-%m-%d"),
        "train_basis_counts": eval_bundle.get("train_basis_counts", {}),
        "test_basis_counts": eval_bundle.get("test_basis_counts", {}),
        "metrics": {
            "cv_mae_mean": round(result.cv_mae_mean, 4),
            "cv_rmse_mean": round(result.cv_rmse_mean, 4),
            "cv_rmse_std": round(result.cv_rmse_std, 4),
            "train_mae": round(result.train_mae, 4),
            "train_rmse": round(result.train_rmse, 4),
            "train_r2": round(result.train_r2, 6),
            "test_mae": round(result.mae, 4),
            "test_rmse": round(result.rmse, 4),
            "test_mape": round(result.mape, 6),
            "test_r2": round(result.r2, 6),
            "directional_accuracy": round(result.directional_accuracy, 6),
            "residual_log_std": round(result.residual_log_std, 6),
            "overfit_ratio": round(result.overfit_ratio, 4),
        },
        "baseline": {
            "cv_rmse": round(float(eval_bundle["baseline_cv_rmse"]), 4),
            "test_mae": round(float(eval_bundle["baseline"]["mae"]), 4),
            "test_rmse": round(float(eval_bundle["baseline"]["rmse"]), 4),
            "test_mape": round(float(eval_bundle["baseline"]["mape"]), 6),
            "test_r2": round(float(eval_bundle["baseline"]["r2"]), 6),
        },
        "beats_baseline_cv": bool(eval_bundle["beats_baseline_cv"]),
        "beats_baseline_test": bool(eval_bundle["beats_baseline_test"]),
        "disclaimer": (
            "Experimental academic model trained on 423 daily benchmark rows (370 backfilled, 53 recorded). "
            "Does not reliably predict future market prices."
        ),
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_path, meta_path


def load_saved_model(
    model_path: Path = MODELS_DIR / "gold_24k_best_model.joblib",
    meta_path: Path = MODELS_DIR / "gold_24k_best_model_metadata.json",
) -> tuple[Any, dict[str, Any]]:
    """Load a persisted model artifact and its metadata JSON."""
    estimator = joblib.load(model_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return estimator, metadata


def _apply_ml_layout(fig: go.Figure, title: str, yaxis_title: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color="#FF9F00", size=12, family="JetBrains Mono, monospace"), x=0.0, xanchor="left", y=0.97),
        paper_bgcolor=PLOTLY_BG,
        plot_bgcolor=PLOTLY_PANEL,
        font=dict(color=PLOTLY_TEXT, size=11, family="JetBrains Mono, monospace"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
            font=dict(size=10.5, color="#CBD5E1"),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=64, r=18, t=58, b=38),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#111820", bordercolor="#FF9F00", font=dict(color="#F1F5F9", size=11.5, family="JetBrains Mono, monospace")),
        modebar=dict(bgcolor="rgba(8,11,15,0.82)", color="#8B98A5", activecolor="#FFD43B"),
        xaxis=dict(gridcolor=PLOTLY_GRID, linecolor="#2D3A48", zeroline=False, tickfont=dict(size=10.5), automargin=True),
        yaxis=dict(
            title=dict(text=yaxis_title, font=dict(size=10.5, color="#9AA6B2")),
            gridcolor=PLOTLY_GRID,
            linecolor="#2D3A48",
            zeroline=False,
            tickfont=dict(size=10.5),
            automargin=True,
        ),
    )
    return fig


def build_actual_vs_predicted_figure(
    result: TrainedModelResult,
    currency_symbol: str = "₹",
) -> go.Figure:
    """Plot actual vs predicted prices across the chronological test window."""
    preds = result.predictions
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=preds["date"],
            y=preds["actual"],
            name="Actual price",
            mode="lines",
            line=dict(color=GOLD_ACCENT, width=2.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=preds["date"],
            y=preds["predicted"],
            name=f"Predicted ({result.name})",
            mode="lines",
            line=dict(color=BLUE_ACCENT, width=1.8, dash="dash"),
        )
    )
    _apply_ml_layout(
        fig,
        f"Actual vs. predicted ({result.name})",
        f"Price ({currency_symbol}/10g)",
    )
    fig.update_yaxes(tickprefix=currency_symbol, tickformat=",.0f")
    return fig


def build_residual_figure(
    result: TrainedModelResult,
    currency_symbol: str = "₹",
) -> go.Figure:
    """Plot test-set prediction residuals (actual - predicted) over time."""
    preds = result.predictions
    colors = [GREEN_ACCENT if e >= 0 else RED_ACCENT for e in preds["error"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=preds["date"],
                y=preds["error"],
                marker_color=colors,
                name="Residual",
            )
        ]
    )
    fig.add_hline(y=0, line_dash="dash", line_color=PLOTLY_TEXT, line_width=1)
    _apply_ml_layout(
        fig,
        f"Prediction residuals ({result.name})",
        f"Error ({currency_symbol}/10g)",
    )
    fig.update_yaxes(tickprefix=currency_symbol, tickformat=",.0f")
    return fig


def build_feature_importance_figure(result: TrainedModelResult) -> go.Figure:
    """Plot normalized feature importance (absolute standardized coefficients for Ridge)."""
    imp = result.feature_importance.sort_values("importance", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=imp["importance"] * 100.0,
                y=imp["feature"],
                orientation="h",
                marker_color=GOLD_ACCENT,
                name="Importance (%)",
            )
        ]
    )
    _apply_ml_layout(fig, f"Feature importance ({result.name})", "")
    fig.update_xaxes(title="Normalized importance (%)", ticksuffix="%")
    fig.update_layout(margin=dict(l=170, r=24, t=58, b=48), hovermode="y unified")
    return fig


def build_model_comparison_figure(
    leaderboard: pd.DataFrame,
    currency_symbol: str = "₹",
) -> go.Figure:
    """Compare CV RMSE and hold-out test RMSE across all models and naive baseline."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=leaderboard["Model"],
            y=leaderboard["CV RMSE"],
            name="TimeSeriesSplit CV RMSE",
            marker_color=BLUE_ACCENT,
        )
    )
    fig.add_trace(
        go.Bar(
            x=leaderboard["Model"],
            y=leaderboard["RMSE ($)"],
            name="Hold-out test RMSE",
            marker_color=GOLD_ACCENT,
        )
    )
    _apply_ml_layout(
        fig,
        f"Model RMSE comparison ({currency_symbol}/10g, lower is better)",
        f"RMSE ({currency_symbol}/10g)",
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(tickprefix=currency_symbol, tickformat=",.0f")
    return fig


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
