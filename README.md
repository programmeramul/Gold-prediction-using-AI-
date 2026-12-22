# Gold Price Prediction using AI

Interactive multi-page Streamlit dashboard for exploring historical gold prices, comparing scikit-learn forecasting models with leak-free chronological evaluation, and projecting multi-day price horizons with empirical uncertainty bands.

## Features

- **Market overview (`app_pages/overview.py`)**: KPI cards with sparklines, interactive Apache ECharts price history with 20/50/200-day SMAs and zoom slider, 30-day annualized volatility, drawdown from peak, and CSV export.
- **Model comparison (`app_pages/models.py`)**: Train and compare **Ridge regression**, **Random forest**, **Gradient boosting**, and **Extra trees** against a zero-return naive baseline using a strict chronological split. Predicts next-day log returns so tree ensembles generalize properly at new highs. Includes actual vs. predicted chart, feature importance, and residuals.
- **Price forecast (`app_pages/forecast.py`)**: Recursive multi-day business-day projections (5–90 trading days) with 80% and 95% expanding empirical uncertainty bands, optional monthly what-if drift stress test, and CSV export.
- **Flexible data input**: Ships with a deterministic synthetic demo dataset (2019–2026) and validates uploaded CSV files with `date` and `close`/`price` columns (optional OHLCV).

## Project structure

```text
streamlit_app.py          # App entrypoint, sidebar data controls, top navigation
app_pages/
  overview.py             # Market overview & indicators
  models.py               # Training, evaluation & diagnostics
  forecast.py             # Multi-day forecast & uncertainty bands
utils/
  data.py                 # Sample generation, CSV validation & indicators
  ml.py                   # Leak-free features, training & recursive forecasting
  state.py                # Shared Streamlit caching & session state helpers
.streamlit/config.toml    # Dark financial theme with gold accents
tests/test_ml_and_data.py # Automated unit tests
requirements.txt
```

## Quick start

Using the existing virtual environment in this folder:

```powershell
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

Or activate it first:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run streamlit_app.py
```

## Running tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Disclaimer

This application is for educational and analytical exploration only and does not constitute financial or investment advice.
