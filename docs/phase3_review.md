# Phase 3 Independent Audit Review

**Scope:** Read-only evidence audit of Phase 3 (`utils/ml.py`, CV splits, baseline comparison, purity scaling, and `models/gold_24k_best_model_metadata.json`). No code, datasets, or saved model files were modified.

---

## 1. Backfilled vs. Recorded Data

### Exact Date Ranges & Row Counts (by target `next_date`)
- **Train (`n = 321`):** feature dates `2025-11-14` → `2026-10-01`, target dates `2025-11-15` → `2026-10-02` — **`321 backfilled` (100%), `0 recorded`**.
- **Test (`n = 81`):** feature dates `2026-10-02` → `2026-12-21`, target dates `2026-10-03` → `2026-12-22`:
  - `backfilled`: **`28` rows** (`2026-10-03` → `2026-10-31`, excluding `2026-10-25`).
  - `recorded`: **`53` rows** (`2026-10-25`, then `2026-11-01` → `2026-12-22`).

### Per-Fold `TimeSeriesSplit` CV Breakdown (`n_splits = 5`)

| Fold | Train Rows (target range) | Train Basis | Val Rows (target range) | Val Basis | Naive RMSE | Ridge RMSE | Ridge − Naive |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| 1 | 56 (`2025-11-15..2026-01-10`) | 56 `backfilled` | 53 (`2026-01-11..2026-03-04`) | 53 `backfilled` | ₹3,405.13 | **₹3,269.69** | **−₹135.44** |
| 2 | 109 (`2025-11-15..2026-03-04`) | 109 `backfilled` | 53 (`2026-03-05..2026-04-26`) | 53 `backfilled` | **₹2,331.39** | ₹2,472.07 | +₹140.68 |
| 3 | 162 (`2025-11-15..2026-04-26`) | 162 `backfilled` | 53 (`2026-04-27..2026-06-18`) | 53 `backfilled` | **₹2,880.65** | ₹2,955.49 | +₹74.84 |
| 4 | 215 (`2025-11-15..2026-06-18`) | 215 `backfilled` | 53 (`2026-06-19..2026-08-10`) | 53 `backfilled` | **₹1,846.86** | ₹1,880.45 | +₹33.59 |
| 5 | 268 (`2025-11-15..2026-08-10`) | 268 `backfilled` | 53 (`2026-08-11..2026-10-02`) | 53 `backfilled` | **₹1,975.88** | ₹2,184.10 | +₹208.23 |
| **Mean** | — | 100% `backfilled` | — | 100% `backfilled` | **₹2,487.98** | ₹2,552.36 | **+₹64.38** |

**All 5 CV folds contain 0 `recorded` observations.**

### Return & Price Distribution Comparison

| Segment | Rows | Price Min / Median / Max (₹/10g) | Mean Log Ret | Std Log Ret | Min / Max Log Ret | Ann. Vol (`√365`) | Skew |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: |
| Train (`backfilled`) | 321 | ₹122,738 / ₹151,349 / ₹174,899 | `+0.0550%` | `1.539%` | `-6.84%` / `+7.93%` | `29.41%` | `+0.25` |
| Test (`backfilled`) | 28 | ₹137,641 / ₹147,636 / ₹151,563 | `-0.2763%` | `0.973%` | `-3.30%` / `+1.91%` | `18.58%` | `-0.98` |
| Test (`recorded`) | 53 | ₹121,733 / ₹129,520 / ₹144,867 | `-0.1977%` | `1.621%` | `-4.53%` / `+3.14%` | `30.96%` | `-0.26` |

### Distribution Mismatch & Test-Slice Evaluation
- **Yes, there is a meaningful regime/level shift:** Training saw rising/elevated prices (`mean +0.0550%/day`, median `₹151,349`), whereas both test segments declined (`-0.2763%/day` and `-0.1977%/day`), and `Test[recorded]` traded at a lower level (median `₹129,520`) with higher volatility (`30.96%` vs `18.58%` in `Test[backfilled]`).
- **Slice of the existing 81-row test predictions (no retraining):**
  - `Test[backfilled]` (`n = 28`): Naive MAE `₹928.8` / RMSE **`₹1,432.1`** vs Ridge MAE `₹1,050.6` / RMSE `₹1,548.0` (**`+₹115.8`** worse)
  - `Test[recorded]` (`n = 53`): Naive MAE `₹1,514.0` / RMSE **`₹2,106.3`** vs Ridge MAE `₹1,645.3` / RMSE `₹2,228.6` (**`+₹122.3`** worse)
  - Ridge underperforms the naive baseline by nearly the **same rupee margin on both slices**.
- **Standalone `recorded`-only ML evaluation is NOT feasible:** Raw `recorded` has `53` rows (`52` contiguous from `2026-11-01` → `2026-12-22`). After `max_window = 20` + 1-step target shift, only **`32` supervised rows** remain (below the 60-row minimum for split/CV).

---

## 2. Baseline Comparison

- **Exact target-date alignment verified:** `np.array_equal(res.predictions["date"], test_df["next_date"])` returned **`True`** (`n = 81`) for **all 4 ML models** (`Ridge regression`, `Random forest`, `Gradient boosting`, `Extra trees`).
- **Exact CV RMSE comparison (same 5 expanding folds):**
  - Naive last-price baseline: **`₹2,487.9803`**
  - Ridge regression: **`₹2,552.3589`** (`+₹64.3785` worse; Ridge beats baseline in only **1 of 5 folds** — Fold 1).
- **Labeling check on saved Ridge artifact (`models/gold_24k_best_model_metadata.json`):**
  - Currently contains `"model_name": "Ridge regression"`, `"beats_baseline_cv": false`, `"beats_baseline_test": false`, and an honest disclaimer.
  - **Minor wording gap identified:** The filename `gold_24k_best_model.joblib` and lack of an explicit `"selection_scope"` field could mislead a casual reader into thinking Ridge is the best *overall* predictor rather than the **best ML candidate** (which still lost to the naive last-price baseline).

---

## 3. Purity Datasets (`24K`, `22K`, `18K`)

- **Exact rounding check across all 423 rows:**
  - `22K` vs `round(24K × 22/24)`: max difference = **`₹1`** (`88` rows off by `₹1` due to rounding convention / unrounded upstream float).
  - `18K` vs `round(24K × 18/24)`: max difference = **`₹1`** (`93` rows off by `₹1`).
- **Why MAPE and R² are identical:** Both `MAPE` and `R²` are **scale-invariant** (`1.0794%` Ridge / `0.9835%` naive, `R² = 0.9527` Ridge / `0.9581` naive). Multiplying a series by `22/24` or `18/24` scales MAE/RMSE identically while leaving relative errors unchanged.
- **Does training 3 separate models add predictive information?** **No.** They carry identical return signal. Keep `22K`/`18K` as display/conversion options for INR/10g presentation, while treating `24K` as the single modeling target.

---

## 4. Code & Reproducibility Audit

- **Leakage / preprocessing fit check (PASS):**
  - `build_feature_frame()` uses only `shift(1..3)`, trailing `rolling().mean()`, trailing `rolling().std()`, and `date` — zero lookahead.
  - `Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=alpha))])` is **freshly constructed inside `_compute_timeseries_cv()`** for each fold and fitted strictly on `x_train.iloc[tr_idx]`, never on validation or full data.
  - Hold-out final estimator is fitted strictly on `train_df` (`321` rows).
- **Two minor code/documentation details found (non-blocking, no silent changes made):**
  1. **Single 2-day jump row across missing date `2025-12-09`:** `shift(-1)` pairs feature date `2025-12-08` (₹129,935) with target date `2025-12-10` (₹130,246), a 2-calendar-day move (`+0.24%`) treated as 1 step. Minor impact (1 of 402 rows), but worth documenting or skipping `delta_days > 1` in a future refinement.
  2. **Boundary metadata label clarity:** In `dataset/model metadata`, `train_end` reports the last *feature* date (`2026-10-01`; its target is `2026-10-02`) while `test_start` reports the first *target* date (`2026-10-03`; its feature is `2026-10-02`). No target overlap or leakage exists, but labeling both `feature_date` and `target_date` explicitly prevents confusion.
- **Why the first Phase 3 training command exited with code 1:**
  - The initial inline PowerShell call `python -c "print(f'... {bundle[\"supervised_rows\"]}')"` threw `SyntaxError: unterminated string literal` because Windows PowerShell stripped the escaped double quotes before passing the string to Python.
  - It was **not** a bug in `utils/ml.py` or model training. Putting the exact same logic into `scratch/run_phase3.py` resolved it completely (exit code `0`, all artifacts saved and verified).

---

## 5. Recommended Corrections (Optional Before or During Phase 4)

1. Add an explicit `"selection_scope": "best_ml_candidate_below_naive_baseline"` field to `save_trained_model()` metadata (keeping the exact same trained model weights & metrics).
2. Add `"train_target_end"` alongside `"train_end"` in metadata for unambiguous boundary reporting.
3. Optionally exclude the single 2-day-gap row (`2025-12-08 → 2025-12-10`) or flag it in `build_supervised_dataset()`.
4. Keep `24K` as the single ML modeling target; compute `22K`/`18K` forecasts by applying exact purity scaling (`22/24`, `18/24`) or keep separate selection clearly annotated as derived from 24K.
