# Phase 2 Exploratory Data Analysis Findings

**Dataset analyzed:** Standardized Phase 1 outputs from `bhavflow-daily-rates.csv` (`data/processed/gold_{24k,22k,18k}_inr_per_10g.csv`)  
**Coverage:** `2025-10-25` → `2026-12-22` (`423` daily observations; `2025-12-09` absent and **not** fabricated)  
**Annualization basis:** `√365` (dataset includes weekends, 7 calendar days/week)

---

## 1. Separate Descriptive Statistics by Purity (INR per 10 g)

| Metric | 24K Gold | 22K Gold | 18K Gold |
| --- | ---: | ---: | ---: |
| Observations | 423 | 423 | 423 |
| Mean price | ₹145,859 | ₹133,704 | ₹109,395 |
| Median price | ₹148,211 | ₹135,860 | ₹111,158 |
| Std. deviation (price) | ₹12,307 | ₹11,281 | ₹9,230 |
| Minimum (date) | ₹119,875 (`2025-10-29`) | ₹109,885 (`2025-10-29`) | ₹89,906 (`2025-10-29`) |
| Maximum (date) | ₹174,899 (`2026-01-28`) | ₹160,325 (`2026-01-28`) | ₹131,175 (`2026-01-28`) |
| Q1 / Q3 / IQR | ₹137,592 / ₹154,850 / ₹17,259 | ₹126,126 / ₹141,946 / ₹15,821 | ₹103,194 / ₹116,138 / ₹12,944 |
| Price skewness / excess kurtosis | `-0.41` / `-0.77` | `-0.41` / `-0.77` | `-0.41` / `-0.77` |
| Overall period change | `-0.33%` (`-₹405`) | `-0.33%` (`-₹371`) | `-0.33%` (`-₹304`) |
| Mean daily % return | `+0.0105%` | `+0.0105%` | `+0.0105%` |
| Daily return std. dev. | `1.506%` | `1.506%` | `1.506%` |
| Annualized volatility (`√365`) | `28.76%` | `28.76%` | `28.76%` |
| Worst / best single day | `-6.61%` / `+8.25%` | `-6.61%` / `+8.25%` | `-6.61%` / `+8.25%` |
| Max drawdown from peak | `-30.40%` | `-30.40%` | `-30.40%` |
| Positive / negative / flat days | `208 / 204 / 10` | `208 / 201 / 13` | `207 / 202 / 13` |

*(Minor differences in flat-day counts arise purely from rounding 22K and 18K values to whole rupees.)*

---

## 2. Moving Average Coverage

With strict `min_periods = window` (no fabricated lead-in values):

| Moving Average | Valid Observations | Missing Warm-up Rows |
| --- | ---: | ---: |
| **7-day SMA** | 417 | 6 |
| **20-day SMA** | 404 | 19 |
| **50-day SMA** | 374 | 49 |
| **200-day SMA** | 224 | 199 |

Because the entire dataset spans ~14 months, the 200-day SMA covers only about half the sample (`224` rows, starting mid-May 2026).

---

## 3. Monthly Trends (24K INR/10g)

`*` denotes **partial months** (fewer observed rows than calendar days).

| Month | Days | Partial? | Avg Close | Min – Max | Month-End | MoM % | Return Std % | Backfilled | Recorded |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `2025-10`* | 7 / 31 | Yes | ₹121,990 | ₹119,875 – ₹124,237 | ₹122,124 | — | 1.19% | 7 | 0 |
| `2025-11` | 30 / 30 | No | ₹124,898 | ₹120,103 – ₹130,569 | ₹130,569 | +6.92% | 1.00% | 30 | 0 |
| `2025-12`* | 30 / 31 | Yes (`-Dec 9`) | ₹134,143 | ₹129,855 – ₹139,930 | ₹133,334 | +2.12% | 0.92% | 30 | 0 |
| `2026-01` | 31 / 31 | No | ₹147,224 | ₹134,048 – ₹174,899 | ₹153,970 | +15.48% | **2.32%** | 31 | 0 |
| `2026-02` | 28 / 28 | No | ₹157,320 | ₹150,225 – ₹165,209 | ₹165,209 | +7.30% | 1.51% | 28 | 0 |
| `2026-03` | 31 / 31 | No | ₹155,293 | ₹140,249 – ₹168,216 | ₹152,201 | -7.87% | 1.92% | 31 | 0 |
| `2026-04` | 30 / 30 | No | ₹151,772 | ₹148,289 – ₹154,939 | ₹150,923 | -0.84% | 1.07% | 30 | 0 |
| `2026-05` | 31 / 31 | No | ₹158,218 | ₹148,005 – ₹166,883 | ₹160,442 | +6.31% | 1.92% | 31 | 0 |
| `2026-06` | 30 / 30 | No | ₹149,256 | ₹139,973 – ₹160,013 | ₹140,383 | -12.50% | 1.63% | 30 | 0 |
| `2026-07` | 31 / 31 | No | ₹145,763 | ₹142,952 – ₹148,735 | ₹144,052 | +2.61% | 1.21% | 31 | 0 |
| `2026-08` | 31 / 31 | No | ₹156,755 | ₹144,007 – ₹166,844 | ₹157,617 | +9.42% | 1.42% | 31 | 0 |
| `2026-09` | 30 / 30 | No | ₹154,231 | ₹147,779 – ₹157,791 | ₹149,724 | -5.01% | 1.25% | 30 | 0 |
| `2026-10` | 31 / 31 | No | ₹146,259 | ₹137,641 – ₹151,563 | ₹137,641 | -8.07% | 0.93% | 30 | 1 |
| `2026-11` | 30 / 30 | No | ₹133,433 | ₹121,733 – ₹144,867 | ₹126,927 | -7.78% | 1.78% | 0 | 30 |
| `2026-12`* | 22 / 31 | Yes | ₹127,852 | ₹123,832 – ₹131,561 | ₹123,832 | -2.44% | 1.44% | 0 | 22 |

**Observations:**
- Gold rallied strongly from late 2025 through `2026-01`/`2026-05` (peaking at `₹174,899` on `2026-01-28`), then trended lower from September through December 2026.
- Peak monthly volatility occurred in **`2026-01` (daily std `2.32%`)**, followed by `2026-03` (`1.92%`) and `2026-05` (`1.92%`).

---

## 4. Yearly Summary (Partial-Year Coverage Caveat)

| Year | Range | Days | Coverage | Partial? | Avg Close | Min – Max | Period Return | Ann. Vol | Backfilled / Recorded |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: | ---: | --- |
| **2025** | `2025-10-25` → `2025-12-31` | 67 | **18.4%** | **Yes** | ₹128,734 | ₹119,875 – ₹139,930 | +7.32% | 18.62% | `67 / 0` |
| **2026** | `2026-01-01` → `2026-12-22` | 356 | **97.5%** | **Yes** | ₹149,082 | ₹121,733 – ₹174,899 | -7.85% | 30.28% | `303 / 53` |

> **Do not compare 2025 and 2026 as equal full-year cycles.** 2025 covers only the last ~2 months (`18.4%` of the year), so annual seasonality cannot be inferred from this dataset.

---

## 5. Outlier Identification (Flagged, NOT Deleted)

Using both IQR (`1.5 × IQR`) and return z-score (`|z| >= 3.0`), **39 observations** were flagged in `daily_pct_change` (0 price-level IQR outliers, **0 flagged observations immediately following the `2025-12-09` gap**). None were deleted because sharp swings represent genuine market movements worth preserving for honest risk analysis.

### Extreme Return Outliers (`|z| >= 3.0`, 24K)

| Date | Close (₹/10g) | Daily Return | Z-score | Basis | Follows Gap? |
| --- | ---: | ---: | ---: | --- | --- |
| `2026-01-28` | ₹174,899 | `+6.43%` | `+4.26` | `backfilled` | No |
| `2026-01-29` | ₹163,340 | `-6.61%` | `-4.40` | `backfilled` | No |
| `2026-01-30` | ₹153,937 | `-5.76%` | `-3.83` | `backfilled` | No |
| `2026-03-24` | ₹148,211 | `+5.53%` | `+3.66` | `backfilled` | No |
| `2026-05-13` | ₹166,883 | `+8.25%` | `+5.48` | `backfilled` | No |

Notice the volatility cluster around `2026-01-28`–`2026-01-30` (peak surge followed immediately by two sharp selloffs).

---

## 6. Purity-Price Relationships (`24K`, `22K`, `18K`)

- **Aligned observations:** `423`
- **Ratio ranges:**
  - `22K / 24K`: `0.916660` – `0.916673` (median `0.916667` = `22/24`)
  - `18K / 24K`: `0.749994` – `0.750006` (median `0.750000` = `18/24`)
- **Pearson price correlation:** `1.000000` across all pairs
- **Max absolute daily-return difference vs 24K:** `0.0011%` (22K), `0.0015%` (18K) — pure integer-rounding noise.

---

## 7. Descriptive Comparison: `backfilled` vs `recorded`

| Basis | Rows | Share | Date Range | Avg Close | Median Close | Min – Max | Mean Daily Ret | Daily Std | Ann. Vol |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `backfilled` | 370 | 87.5% | `2025-10-25` → `2026-10-31` | ₹147,949 | ₹150,077 | ₹119,875 – ₹174,899 | `+0.0385%` | `1.489%` | `28.46%` |
| `recorded` | 53 | 12.5% | `2026-10-25` → `2026-12-22` | ₹131,269 | ₹129,520 | ₹121,733 – ₹144,867 | `-0.1847%` | `1.615%` | `30.85%` |

> **No statistical significance claim is made.** The two subsets cover **different, nearly non-overlapping calendar windows** (a rising/high-level phase vs. a late-2026 decline), and `recorded` has only `53` rows. Observed differences are purely descriptive.

---

## 8. Interactive Plotly Visualizations (`utils/eda.py`)

Five reusable dark-navy-and-gold Plotly figure builders are implemented and ready to wire into the Phase 6 EDA dashboard page:
1. `build_price_ma_plotly_figure()` — close price with 7/20/50/200-day SMAs and shaded `recorded` period.
2. `build_monthly_comparison_plotly_figure()` — monthly average bars highlighting partial months (`*`).
3. `build_return_distribution_plotly_figure()` — daily % change histogram with mean line and diamond outlier markers.
4. `build_volatility_plotly_figure()` — rolling 14-day and 30-day annualized volatility.
5. `build_purity_comparison_plotly_figure()` — 24K vs 22K vs 18K overlay in INR/10g.

---

## 9. Limitations of the 423-Row Dataset

1. **Short horizon (~14 months):** Too short to detect multi-year macroeconomic cycles or true annual seasonality.
2. **Small `recorded` sample (53 rows):** Cannot train or test ML models on live-recorded data alone.
3. **Derived purity columns:** `22K` and `18K` are exact rounded multiples of `24K`, not independent retail jeweler prices.
4. **Upstream gap:** `2025-12-09` is missing and intentionally unpopulated.
5. **No exogenous predictors:** Does not include USD/INR exchange rate, COMEX/LBMA spot USD, RBI rates, or import-duty changes.
