"""Exploratory data analysis (EDA) utilities and interactive Plotly visualizations."""

from __future__ import annotations

import calendar
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from utils.data import DATA_DIR

PLOTLY_BG = "#0C1117"
PLOTLY_PANEL = "#080B0F"
PLOTLY_GRID = "#1A222D"
PLOTLY_TEXT = "#E2E8F0"
GOLD_24K = "#FFD43B"
GOLD_22K = "#FF9F00"
GOLD_18K = "#C97D00"
ACCENT_BLUE = "#4DA6FF"
ACCENT_GREEN = "#00C176"
ACCENT_RED = "#FF4D5A"
ACCENT_VIOLET = "#A78BFA"
MUTED_GRAY = "#8B98A5"

MA_WINDOWS: tuple[int, ...] = (7, 20, 50, 200)


def load_processed_purity_series(
    purity: str,
    processed_dir: Path = DATA_DIR / "processed",
) -> pd.DataFrame:
    """Load one standardized Phase 1 purity CSV with normalized 'close' column."""
    key = purity.strip().lower()
    if key not in ("24k", "22k", "18k"):
        raise ValueError(f"Unsupported purity '{purity}'. Choose from '24K', '22K', or '18K'.")
    csv_path = processed_dir / f"gold_{key}_inr_per_10g.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Processed dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["price_inr_per_10g"], errors="coerce")
    return df.sort_values("date").reset_index(drop=True)


def prepare_eda_frame(df: pd.DataFrame, annualization_days: int | None = None) -> pd.DataFrame:
    """Compute returns, 7/20/50/200-day SMAs, rolling volatility, drawdown, and gap flags."""
    out = df.sort_values("date").copy().reset_index(drop=True)
    out["date"] = pd.to_datetime(out["date"])
    out["close"] = pd.to_numeric(out["close"], errors="coerce")

    weekend_share = float((out["date"].dt.day_of_week >= 5).mean()) if len(out) else 0.0
    if annualization_days is None:
        annualization_days = 365 if weekend_share >= 0.15 else 252

    out["days_since_prev"] = out["date"].diff().dt.days
    out["follows_gap"] = (out["days_since_prev"] > 1) if annualization_days == 365 else (
        out["days_since_prev"] > 3
    )

    out["daily_pct_change"] = out["close"].pct_change()
    out["log_return"] = np.log(out["close"] / out["close"].shift(1))

    for window in MA_WINDOWS:
        out[f"ma_{window}"] = out["close"].rolling(window, min_periods=window).mean()

    out["rolling_vol_14d"] = (
        out["daily_pct_change"].rolling(14, min_periods=14).std() * np.sqrt(annualization_days)
    )
    out["rolling_vol_30d"] = (
        out["daily_pct_change"].rolling(30, min_periods=30).std() * np.sqrt(annualization_days)
    )
    out["drawdown"] = out["close"] / out["close"].cummax() - 1.0
    out["annualization_days"] = annualization_days
    return out


def compute_descriptive_stats(eda_df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive price, return, MA coverage, and drawdown statistics."""
    close = eda_df["close"].dropna()
    rets = eda_df["daily_pct_change"].dropna()
    min_idx = int(close.idxmin())
    max_idx = int(close.idxmax())
    q1, q3 = float(close.quantile(0.25)), float(close.quantile(0.75))

    ann_days = int(eda_df["annualization_days"].iloc[0]) if "annualization_days" in eda_df else 365
    start_close = float(close.iloc[0])
    end_close = float(close.iloc[-1])

    ma_coverage = {
        f"ma_{w}": int(eda_df[f"ma_{w}"].notna().sum()) for w in MA_WINDOWS if f"ma_{w}" in eda_df
    }

    return {
        "rows": int(len(eda_df)),
        "date_start": eda_df["date"].min().strftime("%Y-%m-%d"),
        "date_end": eda_df["date"].max().strftime("%Y-%m-%d"),
        "price_mean": float(close.mean()),
        "price_median": float(close.median()),
        "price_std": float(close.std(ddof=1)),
        "price_min": float(close.min()),
        "price_min_date": eda_df.loc[min_idx, "date"].strftime("%Y-%m-%d"),
        "price_max": float(close.max()),
        "price_max_date": eda_df.loc[max_idx, "date"].strftime("%Y-%m-%d"),
        "price_q1": q1,
        "price_q3": q3,
        "price_iqr": q3 - q1,
        "price_skew": float(close.skew()),
        "price_kurtosis": float(close.kurt()),
        "period_change_pct": (end_close / start_close - 1.0) * 100.0,
        "period_change_abs": end_close - start_close,
        "return_mean_pct": float(rets.mean() * 100.0),
        "return_std_pct": float(rets.std(ddof=1) * 100.0),
        "return_min_pct": float(rets.min() * 100.0),
        "return_max_pct": float(rets.max() * 100.0),
        "annualized_vol_pct": float(rets.std(ddof=1) * np.sqrt(ann_days) * 100.0),
        "positive_days": int((rets > 0).sum()),
        "negative_days": int((rets < 0).sum()),
        "flat_days": int((rets == 0).sum()),
        "max_drawdown_pct": float(eda_df["drawdown"].min() * 100.0),
        "gap_count": int(eda_df["follows_gap"].sum()),
        "ma_coverage": ma_coverage,
        "annualization_days": ann_days,
    }


def compute_monthly_summary(eda_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly statistics while flagging partial months and basis composition."""
    work = eda_df.copy()
    work["month"] = work["date"].dt.to_period("M").astype(str)
    has_basis = "basis" in work.columns

    rows: list[dict[str, Any]] = []
    prev_end_close: float | None = None
    for month_str, grp in work.groupby("month", sort=True):
        yr, mo = (int(part) for part in month_str.split("-"))
        calendar_days = calendar.monthrange(yr, mo)[1]
        count = int(len(grp))
        end_close = float(grp["close"].iloc[-1])
        mom_pct = ((end_close / prev_end_close - 1.0) * 100.0) if prev_end_close else np.nan
        prev_end_close = end_close

        vol = float(grp["daily_pct_change"].std(ddof=1) * 100.0) if grp["daily_pct_change"].notna().sum() >= 2 else np.nan
        bf = int((grp["basis"] == "backfilled").sum()) if has_basis else 0
        rec = int((grp["basis"] == "recorded").sum()) if has_basis else 0

        rows.append(
            {
                "month": month_str,
                "days_observed": count,
                "calendar_days": calendar_days,
                "is_partial": count < calendar_days,
                "avg_close": round(float(grp["close"].mean()), 2),
                "min_close": round(float(grp["close"].min()), 2),
                "max_close": round(float(grp["close"].max()), 2),
                "month_end_close": round(end_close, 2),
                "mom_change_pct": round(mom_pct, 2) if pd.notna(mom_pct) else np.nan,
                "daily_return_std_pct": round(vol, 3) if pd.notna(vol) else np.nan,
                "backfilled_rows": bf,
                "recorded_rows": rec,
            }
        )
    return pd.DataFrame(rows)


def compute_yearly_summary(eda_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate yearly statistics with explicit partial-year coverage percentage."""
    work = eda_df.copy()
    work["year"] = work["date"].dt.year
    has_basis = "basis" in work.columns

    rows: list[dict[str, Any]] = []
    for year, grp in work.groupby("year", sort=True):
        days_in_year = 366 if calendar.isleap(int(year)) else 365
        count = int(len(grp))
        first_close = float(grp["close"].iloc[0])
        last_close = float(grp["close"].iloc[-1])
        ann_days = int(grp["annualization_days"].iloc[0]) if "annualization_days" in grp else 365
        vol = (
            float(grp["daily_pct_change"].std(ddof=1) * np.sqrt(ann_days) * 100.0)
            if grp["daily_pct_change"].notna().sum() >= 2
            else np.nan
        )
        bf = int((grp["basis"] == "backfilled").sum()) if has_basis else 0
        rec = int((grp["basis"] == "recorded").sum()) if has_basis else 0

        rows.append(
            {
                "year": int(year),
                "start_date": grp["date"].min().strftime("%Y-%m-%d"),
                "end_date": grp["date"].max().strftime("%Y-%m-%d"),
                "days_observed": count,
                "coverage_pct": round(count / days_in_year * 100.0, 1),
                "is_partial_year": count < days_in_year,
                "avg_close": round(float(grp["close"].mean()), 2),
                "min_close": round(float(grp["close"].min()), 2),
                "max_close": round(float(grp["close"].max()), 2),
                "period_return_pct": round((last_close / first_close - 1.0) * 100.0, 2),
                "annualized_vol_pct": round(vol, 2) if pd.notna(vol) else np.nan,
                "backfilled_rows": bf,
                "recorded_rows": rec,
            }
        )
    return pd.DataFrame(rows)


def detect_outliers(
    eda_df: pd.DataFrame,
    z_threshold: float = 3.0,
    iqr_multiplier: float = 1.5,
) -> pd.DataFrame:
    """Flag price-level and daily-return outliers without deleting any observations."""
    work = eda_df.copy()
    p_q1, p_q3 = work["close"].quantile(0.25), work["close"].quantile(0.75)
    p_iqr = p_q3 - p_q1
    p_low, p_high = p_q1 - iqr_multiplier * p_iqr, p_q3 + iqr_multiplier * p_iqr

    rets = work["daily_pct_change"]
    r_valid = rets.dropna()
    r_q1, r_q3 = r_valid.quantile(0.25), r_valid.quantile(0.75)
    r_iqr = r_q3 - r_q1
    r_low, r_high = r_q1 - iqr_multiplier * r_iqr, r_q3 + iqr_multiplier * r_iqr
    r_mean, r_std = float(r_valid.mean()), float(r_valid.std(ddof=1))
    work["return_z_score"] = (rets - r_mean) / r_std if r_std > 0 else np.nan

    flagged: list[dict[str, Any]] = []
    for row in work.itertuples(index=False):
        reasons: list[str] = []
        if row.close < p_low or row.close > p_high:
            reasons.append("price IQR")
        if pd.notna(row.daily_pct_change) and (
            row.daily_pct_change < r_low or row.daily_pct_change > r_high
        ):
            reasons.append("return IQR")
        if pd.notna(row.return_z_score) and abs(row.return_z_score) >= z_threshold:
            reasons.append(f"return |z|>={z_threshold:.1f}")
        if reasons:
            flagged.append(
                {
                    "date": row.date.strftime("%Y-%m-%d"),
                    "close": float(row.close),
                    "daily_pct_change": (
                        round(float(row.daily_pct_change) * 100.0, 2)
                        if pd.notna(row.daily_pct_change)
                        else np.nan
                    ),
                    "return_z_score": (
                        round(float(row.return_z_score), 2)
                        if pd.notna(row.return_z_score)
                        else np.nan
                    ),
                    "basis": str(getattr(row, "basis", "unspecified")),
                    "follows_gap": bool(row.follows_gap),
                    "reason": ", ".join(reasons),
                }
            )

    cols = ["date", "close", "daily_pct_change", "return_z_score", "basis", "follows_gap", "reason"]
    return pd.DataFrame(flagged, columns=cols)


def compare_basis_regimes(eda_df: pd.DataFrame) -> pd.DataFrame:
    """Compare backfilled vs recorded periods descriptively (no significance claims)."""
    if "basis" not in eda_df.columns:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for basis_val, grp in eda_df.groupby("basis", sort=True):
        rets = grp["daily_pct_change"].dropna()
        ann_days = int(grp["annualization_days"].iloc[0]) if "annualization_days" in grp else 365
        rows.append(
            {
                "basis": str(basis_val),
                "rows": int(len(grp)),
                "share_pct": round(len(grp) / len(eda_df) * 100.0, 1),
                "date_start": grp["date"].min().strftime("%Y-%m-%d"),
                "date_end": grp["date"].max().strftime("%Y-%m-%d"),
                "avg_close": round(float(grp["close"].mean()), 2),
                "median_close": round(float(grp["close"].median()), 2),
                "min_close": round(float(grp["close"].min()), 2),
                "max_close": round(float(grp["close"].max()), 2),
                "return_mean_pct": round(float(rets.mean() * 100.0), 4) if len(rets) else np.nan,
                "return_std_pct": round(float(rets.std(ddof=1) * 100.0), 3) if len(rets) > 1 else np.nan,
                "annualized_vol_pct": (
                    round(float(rets.std(ddof=1) * np.sqrt(ann_days) * 100.0), 2)
                    if len(rets) > 1
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def analyze_purity_relationships(purity_dfs: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Quantify scaling ratios, return differences, and correlations across 24K/22K/18K."""
    if "24K" not in purity_dfs:
        raise ValueError("purity_dfs must include '24K' as the reference series.")

    merged = purity_dfs["24K"][["date", "close"]].rename(columns={"close": "24K"}).copy()
    for label, pdf in purity_dfs.items():
        if label == "24K":
            continue
        merged = merged.merge(
            pdf[["date", "close"]].rename(columns={"close": label}),
            on="date",
            how="inner",
        )
    merged = merged.sort_values("date").reset_index(drop=True)

    ratios: dict[str, dict[str, float]] = {}
    max_return_diff_pct: dict[str, float] = {}
    base_ret = merged["24K"].pct_change().dropna()
    for label in merged.columns:
        if label in ("date", "24K"):
            continue
        r = merged[label] / merged["24K"]
        ratios[f"{label}/24K"] = {
            "min": round(float(r.min()), 6),
            "median": round(float(r.median()), 6),
            "max": round(float(r.max()), 6),
        }
        other_ret = merged[label].pct_change().dropna()
        max_return_diff_pct[f"{label} vs 24K"] = round(
            float((other_ret - base_ret).abs().max() * 100.0), 4
        )

    price_cols = [c for c in merged.columns if c != "date"]
    corr = merged[price_cols].corr(method="pearson").round(6)
    return {
        "aligned_rows": int(len(merged)),
        "ratios": ratios,
        "max_daily_return_diff_pct": max_return_diff_pct,
        "price_correlation": corr.to_dict(),
    }


def _apply_dark_gold_layout(fig: go.Figure, title: str, yaxis_title: str) -> go.Figure:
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
        xaxis=dict(gridcolor=PLOTLY_GRID, linecolor="#2D3A48", zeroline=False, showgrid=True, tickfont=dict(size=10.5), automargin=True),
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


def build_price_ma_plotly_figure(
    eda_df: pd.DataFrame,
    purity_label: str = "24K",
    currency_symbol: str = "₹",
) -> go.Figure:
    """Create interactive Plotly price & 7/20/50/200-day SMA chart highlighting recorded dates."""
    fig = go.Figure()

    if "basis" in eda_df.columns and (eda_df["basis"] == "recorded").any():
        rec_start = eda_df.loc[eda_df["basis"] == "recorded", "date"].min()
        fig.add_vrect(
            x0=rec_start,
            x1=eda_df["date"].max(),
            fillcolor="rgba(0, 193, 118, 0.08)",
            layer="below",
            line=dict(color="rgba(0, 193, 118, 0.40)", width=1, dash="dot"),
            annotation_text="RECORDED",
            annotation_position="top left",
            annotation_font=dict(color="#00C176", size=9, family="JetBrains Mono, monospace"),
        )

    fig.add_trace(
        go.Scatter(
            x=eda_df["date"],
            y=eda_df["close"],
            name=f"{purity_label} close",
            mode="lines",
            line=dict(color=GOLD_24K, width=2.4),
            hovertemplate=f"%{{x|%Y-%m-%d}}<br>{purity_label} close: {currency_symbol}%{{y:,.0f}}<extra></extra>",
        )
    )
    ma_styles = [
        ("ma_7", "7d SMA", "#94A3B8", 1.2, "dot"),
        ("ma_20", "20d SMA", ACCENT_BLUE, 1.4, "dash"),
        ("ma_50", "50d SMA", ACCENT_VIOLET, 1.4, "dashdot"),
        ("ma_200", "200d SMA", ACCENT_RED, 1.6, "solid"),
    ]
    for col, label, color, width, dash in ma_styles:
        if col in eda_df.columns and eda_df[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=eda_df["date"],
                    y=eda_df[col],
                    name=label,
                    mode="lines",
                    line=dict(color=color, width=width, dash=dash),
                    hovertemplate=f"{label}: {currency_symbol}%{{y:,.0f}}<extra></extra>",
                )
            )

    _apply_dark_gold_layout(
        fig,
        f"Gold {purity_label} price & moving averages ({currency_symbol}/10g)",
        f"Price ({currency_symbol}/10g)",
    )
    fig.update_yaxes(tickprefix=currency_symbol, tickformat=",.0f")
    return fig


def build_monthly_comparison_plotly_figure(
    monthly_df: pd.DataFrame,
    purity_label: str = "24K",
    currency_symbol: str = "₹",
) -> go.Figure:
    """Create monthly average bar chart distinguishing partial months visually."""
    colors = [MUTED_GRAY if partial else GOLD_24K for partial in monthly_df["is_partial"]]
    labels = [
        f"{m}*" if partial else m
        for m, partial in zip(monthly_df["month"], monthly_df["is_partial"])
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=monthly_df["avg_close"],
                marker_color=colors,
                name="Monthly avg",
                customdata=monthly_df[["days_observed", "calendar_days", "backfilled_rows", "recorded_rows"]],
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    f"Avg close: {currency_symbol}%{{y:,.0f}}<br>"
                    "Days: %{customdata[0]}/%{customdata[1]}<br>"
                    "Backfilled: %{customdata[2]} · Recorded: %{customdata[3]}<extra></extra>"
                ),
            )
        ]
    )
    _apply_dark_gold_layout(
        fig,
        f"Monthly average gold {purity_label} (* = partial month)",
        f"Avg price ({currency_symbol}/10g)",
    )
    fig.update_yaxes(tickprefix=currency_symbol, tickformat=",.0f")
    return fig


def build_return_distribution_plotly_figure(
    eda_df: pd.DataFrame,
    outliers_df: pd.DataFrame | None = None,
    purity_label: str = "24K",
) -> go.Figure:
    """Create daily percentage change histogram with mean marker and outlier context."""
    rets_pct = eda_df["daily_pct_change"].dropna() * 100.0
    fig = go.Figure(
        data=[
            go.Histogram(
                x=rets_pct,
                nbinsx=40,
                marker_color=ACCENT_BLUE,
                opacity=0.82,
                name="Daily % change",
            )
        ]
    )
    fig.add_vline(
        x=float(rets_pct.mean()),
        line_dash="dash",
        line_color=GOLD_24K,
        annotation_text=f"Mean {rets_pct.mean():+.3f}%",
        annotation_font_color=GOLD_24K,
    )
    if outliers_df is not None and not outliers_df.empty:
        ret_outliers = outliers_df["daily_pct_change"].dropna()
        if not ret_outliers.empty:
            fig.add_trace(
                go.Scatter(
                    x=ret_outliers,
                    y=[1.0] * len(ret_outliers),
                    mode="markers",
                    marker=dict(color=ACCENT_RED, size=7, symbol="diamond"),
                    name="Flagged return outliers",
                )
            )
    _apply_dark_gold_layout(
        fig,
        f"Daily percentage return distribution ({purity_label})",
        "Day count",
    )
    fig.update_xaxes(title="Daily change (%)", ticksuffix="%")
    return fig


def build_volatility_plotly_figure(
    eda_df: pd.DataFrame,
    purity_label: str = "24K",
) -> go.Figure:
    """Create rolling 14-day and 30-day annualized volatility chart."""
    fig = go.Figure()
    if "rolling_vol_14d" in eda_df.columns:
        fig.add_trace(
            go.Scatter(
                x=eda_df["date"],
                y=eda_df["rolling_vol_14d"] * 100.0,
                name="14-day volatility",
                mode="lines",
                line=dict(color=ACCENT_BLUE, width=1.4),
            )
        )
    if "rolling_vol_30d" in eda_df.columns:
        fig.add_trace(
            go.Scatter(
                x=eda_df["date"],
                y=eda_df["rolling_vol_30d"] * 100.0,
                name="30-day volatility",
                mode="lines",
                line=dict(color=GOLD_24K, width=2.0),
                fill="tozeroy",
                fillcolor="rgba(255, 159, 0, 0.12)",
            )
        )
    _apply_dark_gold_layout(
        fig,
        f"Rolling annualized volatility ({purity_label})",
        "Annualized volatility (%)",
    )
    fig.update_yaxes(ticksuffix="%")
    return fig


def build_purity_comparison_plotly_figure(
    purity_dfs: dict[str, pd.DataFrame],
    currency_symbol: str = "₹",
) -> go.Figure:
    """Overlay 24K, 22K, and 18K gold prices interactively in INR per 10g."""
    color_map = {"24K": GOLD_24K, "22K": ACCENT_BLUE, "18K": ACCENT_GREEN}
    fig = go.Figure()
    for label in ("24K", "22K", "18K"):
        if label not in purity_dfs:
            continue
        pdf = purity_dfs[label]
        fig.add_trace(
            go.Scatter(
                x=pdf["date"],
                y=pdf["close"],
                name=f"{label} gold",
                mode="lines",
                line=dict(color=color_map[label], width=2.0),
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{label}: {currency_symbol}%{{y:,.0f}}<extra></extra>",
            )
        )
    _apply_dark_gold_layout(
        fig,
        f"Gold purity comparison: 24K vs 22K vs 18K ({currency_symbol}/10g)",
        f"Price ({currency_symbol}/10g)",
    )
    fig.update_yaxes(tickprefix=currency_symbol, tickformat=",.0f")
    return fig
