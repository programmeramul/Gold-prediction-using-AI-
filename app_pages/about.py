"""Page 7: About the project — architecture, provenance, limitations, and academic disclaimer."""

import streamlit as st

from utils.state import get_cached_manifest
from utils.theme import render_page_header

manifest = get_cached_manifest()

render_page_header(
    title="About Project",
    subtitle="System architecture, dataset provenance, honest ML evaluation summary, and key limitations for this academic engineering mini-project.",
    kicker="GOLD AI TERMINAL · SYSTEM REFERENCE",
    badges=[
        ("ACADEMIC MINI-PROJECT", "accent"),
        ("PYTHON · SCIKIT-LEARN · PLOTLY · SQLITE", "default"),
    ],
)

with st.card("System architecture", icon=":material/account_tree:"):
    st.mermaid_chart(
        """
        flowchart LR
            A["Raw CSV / ZIP\n(Preserved untouched)"] --> B["Phase 1: Data Validation\n& Purity Separation"]
            B --> C["data/processed/\n24K, 22K, 18K CSVs"]
            C --> D["Phase 2: EDA & Plotly\n(utils/eda.py)"]
            C --> E["Phase 3: ML Evaluation\nTimeSeriesSplit CV"]
            E --> F["Saved 24K Ridge Model\n(models/*.joblib)"]
            F --> G["Phase 4: Prediction Engine\n(utils/predictor.py)"]
            C --> H["Phase 5: SQLite DB\n(data/gold_ai.db)"]
            G --> H
            D --> I["Phase 6: 7-Page Streamlit\nDashboard"]
            G --> I
            H --> I
        """,
        alt="End-to-end architecture flowchart from raw CSV datasets through EDA, ML, prediction engine, SQLite, and Streamlit dashboard",
    )

col1, col2 = st.columns(2, gap="small")
with col1.card("Dataset provenance & quality", icon=":material/dataset:"):
    if manifest:
        st.markdown(
            f"- **Primary source:** `{manifest.get('primary_source_file', 'bhavflow-daily-rates.csv')}`\n"
            f"- **Rows:** `{manifest.get('rows', 423)}` daily observations "
            f"(`{manifest.get('date_start')}` → `{manifest.get('date_end')}`)\n"
            f"- **Currency / unit:** `{manifest.get('currency', 'INR')} {manifest.get('unit', 'per 10g')}`\n"
            f"- **Basis split:** `{manifest.get('basis_counts', {}).get('backfilled', 370)}` **backfilled** (reconstructed reference) · "
            f"`{manifest.get('basis_counts', {}).get('recorded', 53)}` **recorded** (live-captured)\n"
            f"- **Missing calendar day:** `{', '.join(manifest.get('missing_calendar_dates', ['2025-12-09']))}` (kept absent — zero fabrication)\n"
            "- **Purity scaling:** `22K` (`22/24`) and `18K` (`18/24`) are derived multiples of `24K` (max `₹1` rounding diff), not independent retail jeweler quotes."
        )

with col2.card("Machine learning honesty summary", icon=":material/psychology:"):
    st.markdown(
        "- **Primary target:** `24K` next-day log return reconstructed via `base_close × exp(pred_ret)`.\n"
        "- **Chronological split:** `320` train (`backfilled`) / `81` test (`28 backfilled + 53 recorded`); "
        "single gap row `2025-12-08 → 2025-12-10` excluded.\n"
        "- **Baseline result:** Naive last-price baseline (`CV RMSE ₹2,488`, `test RMSE ₹1,900`) "
        "**outperformed all 4 ML models** (`Ridge` best ML candidate: `CV RMSE ₹2,553`, `test RMSE ₹2,020`).\n"
        "- **Why `R² ≈ 0.95+` is deceptive:** Anchoring on today's close yields high price-level `R²` even for zero-return guesses.\n"
        "- **SQLite safety:** `predictions` table enforces `CHECK (is_actual = 0)` so forecasts never mix with actual prices."
    )

with st.card("Key project limitations", icon=":material/warning:"):
    st.markdown(
        "1. **Limited sample (`423` rows, ~14 months):** Too short to infer multi-year macroeconomic cycles or seasonality.\n"
        "2. **No exogenous drivers:** Univariate price history excludes USD/INR FX rates, COMEX spot, RBI/Fed rates, GST/tariffs, and news.\n"
        "3. **Recursive horizon drift:** Multi-day forecasts (`7/30/90` days) compound prediction errors and are strictly exploratory.\n"
        "4. **Gaussian-approximated residual bands:** Scale `residual_log_std = 0.014895` under a normal assumption; gold returns have heavy tails, so bands are approximate — **not** guaranteed confidence intervals.\n"
        "5. **No Indian market holiday calendar:** Bhavflow forecast steps advance by consecutive calendar days (`freq='D'`), including weekends and holidays."
    )

st.info(
    "This application is an **academic mini-project** for demonstrating end-to-end data engineering, "
    "leak-free ML evaluation, SQLite persistence, and interactive dashboarding. It does **not** provide "
    "financial, trading, or investment advice.",
    icon=":material/school:",
    title="Academic disclaimer",
)
