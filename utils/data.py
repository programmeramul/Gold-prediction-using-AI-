"""Data loading, local dataset discovery, synthetic sample generation, and validation."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MIN_REQUIRED_ROWS = 120

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_CSV_PATH = DATA_DIR / "sample_gold_prices.csv"

DATE_CANDIDATES = ("date", "timestamp", "time", "datetime", "day")
CLOSE_CANDIDATES = (
    "price_inr_per_10g",
    "close",
    "adj close",
    "adj_close",
    "price",
    "gold_price",
    "value",
    "last",
)
OPEN_CANDIDATES = ("open",)
HIGH_CANDIDATES = ("high",)
LOW_CANDIDATES = ("low",)
VOLUME_CANDIDATES = ("volume", "vol")


@dataclass(frozen=True)
class LocalDatasetEntry:
    """Descriptor for a discovered CSV dataset on disk or inside a ZIP archive."""

    dataset_id: str
    label: str
    path: Path
    zip_member: str | None = None
    is_synthetic: bool = False
    note: str = ""


@dataclass(frozen=True)
class DatasetMetadata:
    """Verified currency, unit, purity, and provenance details for the active series."""

    filename: str
    currency_code: str = "USD"
    currency_symbol: str = "$"
    unit_label: str = "per troy oz"
    purity_label: str = "Unspecified purity"
    available_purities: tuple[str, ...] = ()
    selected_column: str = "close"
    is_synthetic: bool = False
    is_seven_day: bool = False
    source_note: str = ""
    basis_counts: dict[str, int] = field(default_factory=dict)
    missing_dates: tuple[str, ...] = ()
    decimals: int = 2


def generate_sample_data(seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic synthetic daily gold price dataset (USD per troy oz)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start="2019-01-02", end="2026-12-21")
    n = len(dates)

    drift = np.zeros(n)
    vol = np.full(n, 0.13)
    for i, dt in enumerate(dates):
        year = dt.year
        if year == 2019:
            drift[i], vol[i] = 0.15, 0.11
        elif year == 2020:
            drift[i], vol[i] = 0.21, 0.20
        elif year == 2021:
            drift[i], vol[i] = -0.03, 0.14
        elif year == 2022:
            drift[i], vol[i] = 0.02, 0.16
        elif year == 2023:
            drift[i], vol[i] = 0.12, 0.13
        elif year == 2024:
            drift[i], vol[i] = 0.24, 0.15
        elif year == 2025:
            drift[i], vol[i] = 0.18, 0.17
        else:
            drift[i], vol[i] = 0.08, 0.15

    dt_step = 1.0 / 252.0
    shocks = rng.normal(size=n)
    log_returns = np.zeros(n)
    for i in range(1, n):
        momentum = 0.08 * log_returns[i - 1]
        log_returns[i] = (
            (drift[i] - 0.5 * vol[i] ** 2) * dt_step
            + vol[i] * np.sqrt(dt_step) * shocks[i]
            + momentum
        )

    close = 1285.0 * np.exp(np.cumsum(log_returns))
    close = np.round(close, 2)

    open_px = np.roll(close, 1) * np.exp(rng.normal(0.0, 0.0025, size=n))
    open_px[0] = 1282.50
    open_px = np.round(open_px, 2)

    intraday_spread = np.abs(rng.normal(0.006, 0.003, size=n))
    high = np.round(np.maximum(open_px, close) * (1.0 + intraday_spread), 2)
    low = np.round(np.minimum(open_px, close) * (1.0 - intraday_spread), 2)
    volume = rng.integers(85_000, 260_000, size=n)

    return pd.DataFrame(
        {
            "date": dates,
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def discover_local_datasets(project_root: Path = PROJECT_ROOT) -> list[LocalDatasetEntry]:
    """Discover compatible daily CSV datasets in project root and data/ (including inside ZIPs)."""
    entries: list[LocalDatasetEntry] = []
    seen_ids: set[str] = set()

    def _add(entry: LocalDatasetEntry) -> None:
        if entry.dataset_id not in seen_ids:
            seen_ids.add(entry.dataset_id)
            entries.append(entry)

    # Check both data/ and project root without moving or modifying any original files
    search_dirs = [project_root / "data", project_root]
    csv_files: list[Path] = []
    zip_files: list[Path] = []
    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for item in sorted(folder.iterdir()):
            if not item.is_file():
                continue
            if item.suffix.lower() == ".csv":
                csv_files.append(item)
            elif item.suffix.lower() == ".zip":
                zip_files.append(item)

    # Put real non-synthetic CSVs first, then ZIP daily CSVs, then synthetic sample
    synthetic_entries: list[LocalDatasetEntry] = []
    for path in csv_files:
        rel = path.relative_to(project_root).as_posix()
        is_sample = path.name == "sample_gold_prices.csv"
        if is_sample:
            synthetic_entries.append(
                LocalDatasetEntry(
                    dataset_id=rel,
                    label=f"{rel} (synthetic demo, USD/oz)",
                    path=path,
                    is_synthetic=True,
                    note="Synthetic demo dataset generated for UI testing.",
                )
            )
        else:
            _add(
                LocalDatasetEntry(
                    dataset_id=rel,
                    label=f"{rel} (recommended)" if "bhavflow-daily" in path.name.lower() else rel,
                    path=path,
                    is_synthetic=False,
                    note="Original local CSV preserved unmodified.",
                )
            )

    for zpath in zip_files:
        rel_zip = zpath.relative_to(project_root).as_posix()
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                for info in sorted(zf.infolist(), key=lambda i: i.filename):
                    if info.is_dir() or not info.filename.lower().endswith(".csv"):
                        continue
                    # Skip monthly summary files for daily lag-based ML training
                    if "monthly" in info.filename.lower():
                        continue
                    ds_id = f"{rel_zip}::{info.filename}"
                    _add(
                        LocalDatasetEntry(
                            dataset_id=ds_id,
                            label=f"{ds_id} (archive snapshot)",
                            path=zpath,
                            zip_member=info.filename,
                            is_synthetic=False,
                            note="Read directly from ZIP archive; original archive preserved unmodified.",
                        )
                    )
        except (zipfile.BadZipFile, OSError):
            continue

    for entry in synthetic_entries:
        _add(entry)

    return entries


def read_local_dataset_bytes(entry: LocalDatasetEntry) -> bytes:
    """Read raw bytes from a local CSV file or a CSV entry inside a ZIP archive."""
    if entry.zip_member is not None:
        with zipfile.ZipFile(entry.path, "r") as zf:
            return zf.read(entry.zip_member)
    return entry.path.read_bytes()


def _find_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    normalized = {col.strip().lower(): col for col in columns}
    for cand in candidates:
        if cand in normalized:
            return normalized[cand]
    for col_norm, original in normalized.items():
        if any(cand in col_norm for cand in candidates):
            return original
    return None


def detect_purity_columns(columns: list[str]) -> dict[str, str]:
    """Map standardized gold purity labels ('24K', '22K', '18K') to source column names."""
    mapping: dict[str, str] = {}
    for col in columns:
        low = col.strip().lower()
        if "silver" in low or "platinum" in low:
            continue
        match = re.search(r"gold[\s_-]*(24|22|18)k?(?:[\s_-]|$)", low) or re.search(
            r"(?:^|[\s_-])(24|22|18)k(?:[\s_-]|$)", low
        )
        if match:
            karat = match.group(1)
            mapping[f"{karat}K"] = col
    # Canonical display order: 24K -> 22K -> 18K
    ordered: dict[str, str] = {}
    for key in ("24K", "22K", "18K"):
        if key in mapping:
            ordered[key] = mapping[key]
    return ordered


def _infer_currency_and_unit(column_name: str, filename: str) -> tuple[str, str, str, int]:
    """Infer currency code, symbol, unit label, and decimal precision from schema cues."""
    low = f"{column_name} {filename}".lower()

    if "inr" in low or "rs" in low or "rupee" in low:
        code, symbol, decimals = "INR", "₹", 0
    else:
        code, symbol, decimals = "USD", "$", 2

    if "per_10g" in low or "10g" in low or "10_g" in low or "10 g" in low:
        unit = "per 10g"
    elif "per_kg" in low or "1kg" in low:
        unit = "per kg"
    elif "per_g" in low or "per_gram" in low or "/g" in low:
        unit = "per gram"
    elif code == "USD":
        unit = "per troy oz"
    else:
        unit = "per unit"

    return code, symbol, unit, decimals


def _coerce_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace("$", "", regex=False)
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def load_gold_dataset(
    file_bytes: bytes,
    filename: str = "uploaded.csv",
    purity: str | None = None,
    is_synthetic: bool = False,
) -> tuple[pd.DataFrame, DatasetMetadata, list[str]]:
    """Parse, validate, and attach metadata for a gold CSV dataset (including 22K/24K/18K)."""
    warnings: list[str] = []
    try:
        raw = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Could not read '{filename}' as a CSV file: {exc}") from exc

    if raw.empty:
        raise ValueError(f"'{filename}' contains no rows.")

    cols = list(raw.columns)
    date_col = _find_column(cols, DATE_CANDIDATES)
    if date_col is None:
        raise ValueError(
            "Missing a date column. Include a column named 'date', 'timestamp', or 'datetime'."
        )

    purity_map = detect_purity_columns(cols)
    available_purities = tuple(purity_map.keys())
    selected_purity_label = "Unspecified purity"

    if purity_map:
        chosen_key = purity if purity in purity_map else next(iter(purity_map.keys()))
        close_col = purity_map[chosen_key]
        selected_purity_label = chosen_key
    else:
        close_col = _find_column(cols, CLOSE_CANDIDATES)
        if close_col is None:
            raise ValueError(
                "Missing a price column. Include 'close', 'price', 'adj close', "
                "or purity columns such as 'gold24_inr_per_10g' / 'gold22_inr_per_10g'."
            )

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(raw[date_col], errors="coerce")
    out["close"] = _coerce_numeric(raw[close_col])

    # Preserve extra purity columns for reference/export without fabricating values
    for p_label, p_col in purity_map.items():
        if p_col != close_col:
            out[p_col] = _coerce_numeric(raw[p_col])

    # Preserve silver or OHLCV columns when available
    for std_name, candidates in (
        ("open", OPEN_CANDIDATES),
        ("high", HIGH_CANDIDATES),
        ("low", LOW_CANDIDATES),
        ("volume", VOLUME_CANDIDATES),
    ):
        found = _find_column(cols, candidates)
        if found is not None and found != close_col and found != date_col:
            out[std_name] = _coerce_numeric(raw[found])

    for extra_col in cols:
        low_col = extra_col.strip().lower()
        if low_col == "basis":
            out["basis"] = raw[extra_col].astype(str).str.strip()
        elif "silver" in low_col:
            out[extra_col] = _coerce_numeric(raw[extra_col])
        elif low_col in ("purity", "currency", "unit", "source_file"):
            out[low_col] = raw[extra_col].astype(str).str.strip()

    invalid_dates = int(out["date"].isna().sum())
    invalid_prices = int(out["close"].isna().sum())
    if invalid_dates or invalid_prices:
        warnings.append(
            f"Dropped rows with invalid values ({invalid_dates} bad dates, {invalid_prices} bad prices)."
        )
    out = out.dropna(subset=["date", "close"])

    non_positive = int((out["close"] <= 0).sum())
    if non_positive:
        warnings.append(f"Dropped {non_positive} rows with non-positive prices.")
        out = out[out["close"] > 0]

    if isinstance(out["date"].dtype, pd.DatetimeTZDtype):
        out["date"] = out["date"].dt.tz_localize(None)

    dupes = int(out["date"].duplicated().sum())
    if dupes:
        warnings.append(f"Deduplicated {dupes} repeated date rows (kept last entry).")

    out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    if len(out) < MIN_REQUIRED_ROWS:
        raise ValueError(
            f"Found only {len(out)} valid rows after cleaning. At least {MIN_REQUIRED_ROWS} "
            "rows are required to build lag features and evaluate forecasting models."
        )

    # Detect calendar vs weekday-only series and record exact missing calendar days without filling
    weekend_share = float((out["date"].dt.day_of_week >= 5).mean())
    is_seven_day = weekend_share >= 0.15
    missing_dates: tuple[str, ...] = ()
    if is_seven_day:
        full_range = pd.date_range(out["date"].min(), out["date"].max(), freq="D")
        missing = full_range.difference(pd.DatetimeIndex(out["date"].dt.normalize()))
        if len(missing) > 0:
            missing_dates = tuple(d.strftime("%Y-%m-%d") for d in missing[:10])
            gap_preview = ", ".join(missing_dates[:5])
            suffix = "..." if len(missing) > 5 else ""
            warnings.append(
                f"Detected {len(missing)} missing calendar day(s): {gap_preview}{suffix}. "
                "Records are NOT fabricated or forward-filled."
            )

    basis_counts: dict[str, int] = {}
    if "basis" in out.columns:
        basis_counts = {str(k): int(v) for k, v in out["basis"].value_counts().to_dict().items()}

    currency_code, currency_symbol, unit_label, decimals = _infer_currency_and_unit(
        close_col, filename
    )

    if "bhavflow" in filename.lower():
        source_note = (
            "Bhavflow daily benchmark rates (22K/18K are exact 22/24 and 18/24 multiples of 24K; "
            "not city-level retail quotes with GST or making charges)."
        )
    elif is_synthetic or "sample_gold_prices" in filename.lower():
        source_note = "Synthetic demo dataset (USD/oz) generated for testing and learning."
    else:
        source_note = "Uploaded CSV series (verify source and units before interpreting forecasts)."

    if not purity_map and "purity" in out.columns and out["purity"].nunique(dropna=True) == 1:
        selected_purity_label = str(out["purity"].dropna().iloc[0])

    meta = DatasetMetadata(
        filename=filename,
        currency_code=currency_code,
        currency_symbol=currency_symbol,
        unit_label=unit_label,
        purity_label=selected_purity_label,
        available_purities=available_purities,
        selected_column=close_col,
        is_synthetic=is_synthetic or "sample_gold_prices" in filename.lower(),
        is_seven_day=is_seven_day,
        source_note=source_note,
        basis_counts=basis_counts,
        missing_dates=missing_dates,
        decimals=decimals,
    )
    return out, meta, warnings


def load_csv_data(
    file_bytes: bytes,
    filename: str = "uploaded.csv",
    purity: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Backward-compatible wrapper returning (dataframe, warnings)."""
    df, _, warnings = load_gold_dataset(file_bytes, filename=filename, purity=purity)
    return df, warnings


def add_overview_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach moving averages, daily returns, volatility, and drawdown columns."""
    out = df.sort_values("date").copy()
    out["ma_20"] = out["close"].rolling(20, min_periods=20).mean()
    out["ma_50"] = out["close"].rolling(50, min_periods=50).mean()
    out["ma_200"] = out["close"].rolling(200, min_periods=200).mean()
    out["daily_return"] = out["close"].pct_change()
    out["volatility_30d"] = out["daily_return"].rolling(30, min_periods=20).std() * np.sqrt(252)
    running_max = out["close"].cummax()
    out["drawdown"] = (out["close"] / running_max) - 1.0
    return out


def get_data_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute headline KPI metrics for the active gold price dataset."""
    ind = add_overview_indicators(df)
    latest_close = float(ind["close"].iloc[-1])
    prev_close = float(ind["close"].iloc[-2]) if len(ind) > 1 else latest_close
    day_pct = (latest_close / prev_close - 1.0) if prev_close else 0.0

    idx_30d = max(0, len(ind) - 22)
    close_30d = float(ind["close"].iloc[idx_30d])
    pct_30d = (latest_close / close_30d - 1.0) if close_30d else 0.0

    idx_1y = max(0, len(ind) - 253)
    close_1y = float(ind["close"].iloc[idx_1y])
    pct_1y = (latest_close / close_1y - 1.0) if close_1y else 0.0

    trailing_1y = ind.tail(252)
    high_52w = float(trailing_1y["close"].max())
    low_52w = float(trailing_1y["close"].min())
    vol_30d = (
        float(ind["volatility_30d"].dropna().iloc[-1])
        if ind["volatility_30d"].notna().any()
        else 0.0
    )
    current_dd = float(ind["drawdown"].iloc[-1])

    return {
        "latest_date": ind["date"].iloc[-1],
        "start_date": ind["date"].iloc[0],
        "row_count": len(ind),
        "latest_close": latest_close,
        "day_pct": day_pct,
        "pct_30d": pct_30d,
        "pct_1y": pct_1y,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "vol_30d": vol_30d,
        "current_drawdown": current_dd,
        "sparkline_30d": ind["close"].tail(30).round(2).tolist(),
        "sparkline_90d": ind["close"].tail(90).round(2).tolist(),
        "sparkline_vol": (ind["volatility_30d"].dropna().tail(30) * 100.0).round(2).tolist(),
    }


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_processed_purity_datasets(
    source_csv: Path = PROJECT_ROOT / "bhavflow-daily-rates.csv",
    output_dir: Path = DATA_DIR / "processed",
) -> dict[str, Any]:
    """Validate and export separate clean 24K/22K/18K INR/10g CSVs without modifying originals."""
    if not source_csv.is_file():
        raise FileNotFoundError(f"Primary dataset not found: {source_csv}")

    raw_bytes = source_csv.read_bytes()
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_df, sample_meta, warnings = load_gold_dataset(
        raw_bytes,
        filename=source_csv.name,
        purity="24K",
        is_synthetic=False,
    )
    if not sample_meta.available_purities:
        raise ValueError(f"No gold purity columns (24K/22K/18K) detected in {source_csv.name}.")

    exported_files: dict[str, str] = {}
    purity_stats: dict[str, dict[str, Any]] = {}

    # Compute exact ratios relative to 24K for manifest transparency
    raw_df = pd.read_csv(io.BytesIO(raw_bytes))
    base_24k = raw_df["gold24_inr_per_10g"] if "gold24_inr_per_10g" in raw_df.columns else None

    for purity in sample_meta.available_purities:
        pdf, pmeta, _ = load_gold_dataset(
            raw_bytes,
            filename=source_csv.name,
            purity=purity,
            is_synthetic=False,
        )
        standardized = pd.DataFrame(
            {
                "date": pdf["date"].dt.strftime("%Y-%m-%d"),
                "price_inr_per_10g": pdf["close"].round(0).astype(int),
                "currency": pmeta.currency_code,
                "unit": pmeta.unit_label,
                "purity": purity,
                "basis": pdf["basis"] if "basis" in pdf.columns else "unspecified",
                "source_file": source_csv.name,
            }
        )
        out_name = f"gold_{purity.lower()}_inr_per_10g.csv"
        out_path = output_dir / out_name
        standardized.to_csv(out_path, index=False)
        exported_files[purity] = out_path.relative_to(PROJECT_ROOT).as_posix()

        stats: dict[str, Any] = {
            "rows": int(len(standardized)),
            "min_price": int(standardized["price_inr_per_10g"].min()),
            "median_price": float(standardized["price_inr_per_10g"].median()),
            "max_price": int(standardized["price_inr_per_10g"].max()),
        }
        if base_24k is not None and pmeta.selected_column in raw_df.columns:
            ratio = raw_df[pmeta.selected_column] / base_24k
            stats["ratio_to_24k_min"] = round(float(ratio.min()), 6)
            stats["ratio_to_24k_max"] = round(float(ratio.max()), 6)
        purity_stats[purity] = stats

    manifest = {
        "primary_source_file": source_csv.name,
        "primary_source_sha256": _sha256_file(source_csv),
        "archive_zip_sha256": (
            _sha256_file(PROJECT_ROOT / "archive.zip")
            if (PROJECT_ROOT / "archive.zip").is_file()
            else None
        ),
        "rows": int(len(sample_df)),
        "date_start": sample_df["date"].min().strftime("%Y-%m-%d"),
        "date_end": sample_df["date"].max().strftime("%Y-%m-%d"),
        "missing_calendar_dates": list(sample_meta.missing_dates),
        "fabricated_rows": 0,
        "currency": sample_meta.currency_code,
        "unit": sample_meta.unit_label,
        "basis_counts": sample_meta.basis_counts,
        "warnings": warnings,
        "exported_files": exported_files,
        "purity_stats": purity_stats,
        "limitations": [
            "370 of 423 rows (87.5%) are basis='backfilled' (reconstructed reference prices), not independently recorded daily market observations.",
            "Only 53 of 423 rows (12.5%) are basis='recorded' (live-captured).",
            "22K and 18K values are exact integer-rounded multiples of 24K (22/24 and 18/24), not independent retail jeweler quotes.",
            "No city, jeweler, GST (3%), or making charges are included.",
            "Calendar date 2025-12-09 is absent upstream and left unpopulated.",
        ],
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
