# Phase 1 Dataset Research & Inspection Report

**Project:** Indian Gold Price Prediction Using AI  
**Primary candidate dataset:** `bhavflow-daily-rates.csv` (project root, preserved untouched)

---

## 1. Inventory of All Project Datasets

| File | Location | Size | Rows | Date Coverage | Currency / Unit | Gold Purities | Nulls / Dupes | SHA-256 (first 16 hex) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bhavflow-daily-rates.csv` | Project root | 21,051 B | 423 | `2025-10-25` → `2026-12-22` | INR per 10 g | 24K, 22K, 18K (+ Silver 999 INR/kg) | 0 / 0 | `58aff491b7a78719` |
| `archive.zip::bhavflow-daily-rates.csv` | Inside `archive.zip` | 20,816 B | 418 | `2025-10-25` → `2026-12-17` | INR per 10 g | 24K, 22K, 18K (+ Silver 999 INR/kg) | 0 / 0 | ZIP: `15c33bcd7109a7d3` |
| `archive.zip::bhavflow-monthly-average-rates.csv` | Inside `archive.zip` | 678 B | 15 | `2025-10` → `2026-12` | INR per 10 g | 24K, 22K, 18K (+ Silver 999 INR/kg) | 0 / 0 | Inside ZIP |
| `data/sample_gold_prices.csv` | `data/` | 105,029 B | 2,079 | `2019-01-02` → `2026-12-21` | USD per troy oz | Unspecified | 0 / 0 | Synthetic demo |

---

## 2. Primary Candidate Schema & Purity Verification

Columns in `bhavflow-daily-rates.csv`:
- `date` — Daily calendar date (`YYYY-MM-DD`, includes weekends).
- `gold24_inr_per_10g` — 24K gold price in **INR per 10 grams** (range `₹119,875` – `₹174,899`, median `₹148,211`).
- `gold22_inr_per_10g` — 22K gold price in **INR per 10 grams** (range `₹109,885` – `₹160,325`, median `₹135,860`).
- `gold18_inr_per_10g` — 18K gold price in **INR per 10 grams** (range `₹89,906` – `₹131,175`, median `₹111,158`).
- `silver999_inr_per_kg` — Silver 999 price in **INR per kilogram** (not used as a gold target).
- `basis` — Provenance label (`backfilled` or `recorded`).

### Purity Ratio Analysis (Critical Academic Finding)
| Purity | Observed Ratio to 24K (`min` – `max`) | Theoretical Ratio | Interpretation |
| --- | --- | --- | --- |
| **24K** | `1.000000` – `1.000000` | `1.000000` | Reference base series |
| **22K** | `0.916660` – `0.916673` | `22 / 24 = 0.916667` | Exact integer-rounded multiple of 24K |
| **18K** | `0.749994` – `0.750006` | `18 / 24 = 0.750000` | Exact integer-rounded multiple of 24K |

**Implication:** 22K and 18K are mathematically derived from 24K rather than independent retail jeweler quotes. Consequently, training regression models on relative log returns produces identical percentage behavior across purities; we still export and support 24K, 22K, and 18K separately for transparent INR/10g analysis and presentation.

---

## 3. Provenance Breakdown: `backfilled` vs `recorded`

> **Important:** Do **not** describe `bhavflow-daily-rates.csv` as independently recorded daily market observations. **87.5%** of the series consists of reconstructed reference values.

| Month | `backfilled` | `recorded` | Notes |
| --- | ---: | ---: | --- |
| `2025-10` | 7 | 0 | Partial start month (`2025-10-25` → `2025-10-31`) |
| `2025-11` | 30 | 0 | Full calendar month |
| `2025-12` | 30 | 0 | Missing **`2025-12-09`** (Tuesday) |
| `2026-01` → `2026-09` | 273 | 0 | Full calendar months |
| `2026-10` | 30 | 1 | Transition anomaly: `2026-10-25` is `recorded`; `2026-10-26..31` are `backfilled` |
| `2026-11` | 0 | 30 | First full `recorded` month |
| `2026-12` | 0 | 22 | Through `2026-12-22` |
| **Total** | **370 (87.5%)** | **53 (12.5%)** | **423 daily rows** |

### Limitations of Reconstructed (`backfilled`) Reference Prices
1. Reconstructed from historical reference data rather than captured live on that day — intraday quote timestamps, bid/ask spreads, and market corrections are absent.
2. Live-recorded feeds and backfilled feeds can exhibit subtle regime differences in volatility or rounding at the transition (`2026-10-25` / `2026-11-01`).
3. No city, bullion dealer, making charges (typically 8–25% for jewelry), or GST (3%) are included.
4. Only **53 live `recorded` rows** exist — too small on their own to train/evaluate ML models cleanly without using the full 423-row series.

---

## 4. Investigation of Missing Date: `2025-12-09`

- **Calendar check:** `2025-12-09` (Tuesday) is the **single missing calendar day** across the entire 424-day span (`2025-10-25` → `2026-12-22`).
- **Presence across files:** Absent in **both** root `bhavflow-daily-rates.csv` and `archive.zip::bhavflow-daily-rates.csv`.
- **Cross-check with monthly CSV:** `bhavflow-monthly-average-rates.csv` reports `days_counted = 30` for `2025-12` (mean `₹134,143.37` rounds directly to the published `₹134,143`), confirming the day was omitted upstream before the monthly aggregate was computed.
- **Surrounding rows:**
  - `2025-12-08` (Mon): 24K `₹129,935`, Silver `₹187,148` (`backfilled`)
  - **`2025-12-09` (Tue): MISSING — NOT fabricated or forward-filled**
  - `2025-12-10` (Wed): 24K `₹130,246` (+₹311 over 2 days), Silver `₹199,360` (+₹12,212 over 2 days) (`backfilled`)

---

## 5. Investigation of Root CSV vs `archive.zip` Snapshot

| Comparison | `archive.zip::bhavflow-daily-rates.csv` | Root `bhavflow-daily-rates.csv` |
| --- | --- | --- |
| Row count | 418 | 423 (+5 newer days: `2026-12-18` → `2026-12-22`) |
| Latest date | `2026-12-17` | `2026-12-22` |
| `2026-12-17` 24K (`recorded`) | `₹126,314` | **`₹127,331`** (+₹1,017 / +0.81%) |
| `2026-12-17` 22K (`recorded`) | `₹115,788` | **`₹116,720`** (+₹932) |
| `2026-12-17` 18K (`recorded`) | `₹94,735` | **`₹95,499`** (+₹764) |
| `2026-12-17` Silver 999 | `₹153,021` | **`₹155,847`** (+₹2,826) |
| `2026-12` (17-day mean vs monthly CSV `₹128,534`) | `₹128,534.12` (matches ZIP monthly CSV exactly) | `₹128,593.94` (+₹59.82) |

**Conclusion:** `archive.zip` represents an earlier snapshot frozen on `2026-12-17` (matching its own bundled monthly average CSV exactly). The root CSV was downloaded later, adding 5 newer recorded days and a revised `2026-12-17` value.

---

## 6. Standardized Clean Outputs (`data/processed/`)

All original files remain untouched. Clean standardized CSVs generated by `utils.data.export_processed_purity_datasets()`:
- `data/processed/gold_24k_inr_per_10g.csv` (423 rows, `date,price_inr_per_10g,currency,unit,purity,basis,source_file`)
- `data/processed/gold_22k_inr_per_10g.csv` (423 rows)
- `data/processed/gold_18k_inr_per_10g.csv` (423 rows)
- `data/processed/dataset_manifest.json` (SHA-256 checksums, gap list, purity ratios, basis counts, limitations)

## 7. Training Suitability Verdict

- **Use `bhavflow-daily-rates.csv` (24K, INR/10g)** as the primary dataset for Phase 2–4.
- **Keep `archive.zip`** solely as an archived historical snapshot for reproducibility.
- **Do not train ML models on `bhavflow-monthly-average-rates.csv`** (only 15 rows with partial boundary months: 7 days in `2025-10`, 17 days in `2026-12`).
- **Keep `data/sample_gold_prices.csv`** only as an optional synthetic USD/oz demo dataset.

## 8. Attribution & Licensing Note

No `LICENSE` file or formal machine-readable attribution header was bundled inside `archive.zip` or `bhavflow-daily-rates.csv`. Public pages on `bhavflow.com` document `recorded` vs `backfilled` methodology; confirm exact reuse/citation wording before publishing the repository publicly.
