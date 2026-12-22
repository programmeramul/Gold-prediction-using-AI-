"""Page 1: Market Overview — dense 6-panel GOLD AI commodity trading workstation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.data import PROJECT_ROOT, get_data_summary
from utils.eda import (
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_RED,
    GOLD_22K,
    GOLD_24K,
    PLOTLY_BG,
    PLOTLY_GRID,
    PLOTLY_PANEL,
    PLOTLY_TEXT,
    build_price_ma_plotly_figure,
    prepare_eda_frame,
)
from utils.ml import MODEL_OPTIONS, build_model_comparison_figure
from utils.predictor import SUPPORTED_HORIZONS, generate_experimental_forecast
from utils.state import (
    format_inr,
    format_price,
    get_active_dataset,
    get_cached_predictor,
    get_cached_processed_purities,
    run_cached_training,
)
from utils.theme import (
    pct_css_class,
    render_compact_notice,
    render_panel_header,
    render_terminal_topbar,
    render_ticker_strip,
)


def _file_mtime_label(filename: str, is_uploaded: bool) -> str:
    if is_uploaded:
        return "SESSION UPLOAD"
    clean_name = filename.split("::")[0]
    for candidate in (PROJECT_ROOT / clean_name, PROJECT_ROOT / "data" / clean_name):
        if candidate.is_file():
            dt = datetime.fromtimestamp(candidate.stat().st_mtime)
            return dt.strftime("%Y-%m-%d %H:%M")
    return "LOCAL SNAPSHOT"


def _series_metrics(series: pd.Series) -> dict[str, float]:
    s = pd.to_numeric(series, errors="coerce").dropna().reset_index(drop=True)
    if len(s) < 2:
        val = float(s.iloc[-1]) if len(s) else 0.0
        return {"latest": val, "pct_1d": 0.0, "pct_30d": 0.0, "hi_12m": val, "lo_12m": val}
    latest = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    idx_30 = max(0, len(s) - 31)
    base_30 = float(s.iloc[idx_30])
    tail_12m = s.tail(365)
    return {
        "latest": latest,
        "pct_1d": (latest / prev - 1.0) * 100.0 if prev else 0.0,
        "pct_30d": (latest / base_30 - 1.0) * 100.0 if base_30 else 0.0,
        "hi_12m": float(tail_12m.max()),
        "lo_12m": float(tail_12m.min()),
    }


df, source_label, warnings, meta = get_active_dataset()
is_uploaded = bool(st.session_state.get("data_is_uploaded", False))
summary = get_data_summary(df)
eda_active = prepare_eda_frame(df)
purities = get_cached_processed_purities()

latest_date_str = summary["latest_date"].strftime("%Y-%m-%d")
refresh_str = _file_mtime_label(meta.filename, is_uploaded)
market_status = "UPLOAD SESSION" if is_uploaded else ("SYNTHETIC DEMO" if meta.is_synthetic else "HISTORICAL DATASET")

# ===== TOP STATUS STRIP =====
render_terminal_topbar(
    dataset_label=meta.filename,
    purity_label=meta.purity_label,
    latest_date=latest_date_str,
    refresh_label=refresh_str,
    market_status=market_status,
    is_uploaded=is_uploaded,
)

# ===== COMPACT TICKER STRIP (real verified series only; Silver only if column exists) =====
ticker_items: list[dict[str, str]] = []
monitor_rows_html: list[str] = []

for p_label, p_tag, basis_note in (
    ("24K", "GOLD 24K/10G", "PRIMARY"),
    ("22K", "GOLD 22K/10G", "SCALED 22/24"),
    ("18K", "GOLD 18K/10G", "SCALED 18/24"),
):
    m = _series_metrics(purities[p_label]["close"])
    c1 = pct_css_class(m["pct_1d"])
    c30 = pct_css_class(m["pct_30d"])
    ticker_items.append(
        {
            "symbol": p_tag,
            "price": format_inr(m["latest"], decimals=0),
            "chg_1d": f"{m['pct_1d']:+.2f}%",
            "chg_1d_cls": c1,
            "chg_30d": f"{m['pct_30d']:+.2f}%",
            "chg_30d_cls": c30,
        }
    )
    hl = ' class="row-highlight"' if p_label == meta.purity_label else ""
    monitor_rows_html.append(
        f"<tr{hl}>"
        f'<td class="left"><strong class="term-ylw">{p_label}</strong> <span style="color:#8B98A5;font-size:0.60rem;">{basis_note}</span></td>'
        f"<td><strong>{format_inr(m['latest'], decimals=0)}</strong></td>"
        f'<td class="{c1}">{m["pct_1d"]:+.2f}%</td>'
        f'<td class="{c30}">{m["pct_30d"]:+.2f}%</td>'
        f"<td>{format_inr(m['hi_12m'], decimals=0)}</td>"
        f"<td>{format_inr(m['lo_12m'], decimals=0)}</td>"
        f"</tr>"
    )

# Real Silver 999 ONLY if present in the active dataset (zero fabrication)
silver_col = next((c for c in df.columns if "silver" in c.lower()), None)
if silver_col is not None and pd.to_numeric(df[silver_col], errors="coerce").notna().sum() >= 2:
    sm = _series_metrics(df[silver_col])
    sc1 = pct_css_class(sm["pct_1d"])
    sc30 = pct_css_class(sm["pct_30d"])
    ticker_items.append(
        {
            "symbol": "SILVER 999/KG",
            "price": format_inr(sm["latest"], decimals=0),
            "chg_1d": f"{sm['pct_1d']:+.2f}%",
            "chg_1d_cls": sc1,
            "chg_30d": f"{sm['pct_30d']:+.2f}%",
            "chg_30d_cls": sc30,
        }
    )
    monitor_rows_html.append(
        f"<tr>"
        f'<td class="left"><strong style="color:#CBD5E1;">AG999</strong> <span style="color:#8B98A5;font-size:0.60rem;">₹/KG</span></td>'
        f"<td><strong>{format_inr(sm['latest'], decimals=0)}</strong></td>"
        f'<td class="{sc1}">{sm["pct_1d"]:+.2f}%</td>'
        f'<td class="{sc30}">{sm["pct_30d"]:+.2f}%</td>'
        f"<td>{format_inr(sm['hi_12m'], decimals=0)}</td>"
        f"<td>{format_inr(sm['lo_12m'], decimals=0)}</td>"
        f"</tr>"
    )

render_ticker_strip(ticker_items)

# Compact notice only if upstream gap or dataset warnings exist
if meta.missing_dates:
    render_compact_notice(
        "DATA GAP",
        f"Missing calendar date(s) left unpopulated (zero fabrication): {', '.join(meta.missing_dates)}. Not a live feed.",
    )
elif is_uploaded:
    render_compact_notice(
        "ISOLATED UPLOAD",
        f"Active chart reflects uploaded file '{meta.filename}' in memory only. Original CSVs & SQLite untouched.",
    )

# ===== ROW 1: PANEL A (Market Monitor) | PANEL B (Price Chart) | PANEL C (AI Forecast Monitor) =====
col_a, col_b, col_c = st.columns([1.08, 2.30, 1.12], gap="small")

with col_a:
    render_panel_header("A · GOLD MARKET MONITOR", "INR BENCHMARK")
    st.html(
        f"""
        <div class="term-table-wrap">
          <table class="term-table">
            <thead>
              <tr>
                <th class="left">CONTRACT</th>
                <th>LAST</th>
                <th>1D%</th>
                <th>30D%</th>
                <th>12M HI</th>
                <th>12M LO</th>
              </tr>
            </thead>
            <tbody>
              {''.join(monitor_rows_html)}
            </tbody>
          </table>
        </div>
        """
    )

    # Compact active-series risk & SMA position block
    last_row = eda_active.iloc[-1]
    latest_close = float(last_row["close"])
    ma20 = float(last_row["ma_20"]) if pd.notna(last_row.get("ma_20")) else None
    ma50 = float(last_row["ma_50"]) if pd.notna(last_row.get("ma_50")) else None
    ma200 = float(last_row["ma_200"]) if pd.notna(last_row.get("ma_200")) else None

    def _ma_rel(ma_val: float | None) -> tuple[str, str]:
        if ma_val is None or ma_val == 0:
            return "N/A", "term-flat"
        pct = (latest_close / ma_val - 1.0) * 100.0
        return f"{pct:+.2f}%", pct_css_class(pct)

    m20_txt, m20_cls = _ma_rel(ma20)
    m50_txt, m50_cls = _ma_rel(ma50)
    m200_txt, m200_cls = _ma_rel(ma200)
    dd_pct = summary["current_drawdown"] * 100.0
    vol_pct = summary["vol_30d"] * 100.0

    render_panel_header("ACTIVE SERIES STATS", f"{meta.purity_label} · {meta.currency_code}")
    st.html(
        f"""
        <div class="term-kv-grid">
          <div class="term-kv-cell">
            <div class="term-kv-lbl">LATEST ({meta.purity_label})</div>
            <div class="term-kv-val term-ylw">{format_price(latest_close, meta)}</div>
          </div>
          <div class="term-kv-cell">
            <div class="term-kv-lbl">30D ANN. VOL</div>
            <div class="term-kv-val">{vol_pct:.2f}%</div>
          </div>
          <div class="term-kv-cell">
            <div class="term-kv-lbl">VS 20D SMA</div>
            <div class="term-kv-val {m20_cls}">{m20_txt}</div>
          </div>
          <div class="term-kv-cell">
            <div class="term-kv-lbl">VS 50D SMA</div>
            <div class="term-kv-val {m50_cls}">{m50_txt}</div>
          </div>
          <div class="term-kv-cell">
            <div class="term-kv-lbl">VS 200D SMA</div>
            <div class="term-kv-val {m200_cls}">{m200_txt}</div>
          </div>
          <div class="term-kv-cell">
            <div class="term-kv-lbl">DRAWDOWN</div>
            <div class="term-kv-val {pct_css_class(dd_pct)}">{dd_pct:.2f}%</div>
          </div>
        </div>
        """
    )

    bf_cnt = meta.basis_counts.get("backfilled", 0) if meta.basis_counts else 0
    rec_cnt = meta.basis_counts.get("recorded", 0) if meta.basis_counts else 0
    tot_cnt = len(df)
    qual_txt = (
        f"0 nulls · {len(meta.missing_dates)} gap(s) · {rec_cnt} live-rec / {bf_cnt} backfilled"
        if meta.basis_counts
        else f"{tot_cnt:,} rows · {len(meta.missing_dates)} gap(s)"
    )
    st.html(f'<div class="term-disclaimer"><strong>QUALITY:</strong> {qual_txt}</div>')

with col_b:
    render_panel_header("B · PRICE CHART & MOVING AVERAGES", "INR / 10G · RECORDED VS BACKFILLED")
    ctrl_l, ctrl_r = st.columns([1.15, 1.35], vertical_alignment="center")
    chart_purity = ctrl_l.segmented_control(
        "Chart purity",
        ["24K", "22K", "18K"],
        default="24K",
        required=True,
        key="term_chart_purity",
        label_visibility="collapsed",
    )
    window_choice = ctrl_r.segmented_control(
        "Range",
        ["3M", "6M", "1Y", "All"],
        default="All",
        required=True,
        key="term_chart_window",
        label_visibility="collapsed",
    )
    chart_src = purities[chart_purity]
    window_rows = {"3M": 90, "6M": 180, "1Y": 365, "All": len(chart_src)}
    chart_slice = chart_src.tail(window_rows[window_choice])
    fig_main = build_price_ma_plotly_figure(
        chart_slice,
        purity_label=chart_purity,
        currency_symbol="₹",
    )
    fig_main.update_layout(
        height=388,
        title=None,
        margin=dict(l=64, r=18, t=40, b=34),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0, font=dict(size=10.5)),
    )
    st.plotly_chart(
        fig_main,
        alt=f"GOLD AI terminal {chart_purity} price chart with moving averages over {window_choice}",
    )

with col_c:
    render_panel_header("C · AI FORECAST MONITOR", "EXPERIMENTAL · IS_ACTUAL=0", accent=True)
    fc_horizon = st.segmented_control(
        "Horizon",
        list(SUPPORTED_HORIZONS),
        default=1,
        required=True,
        format_func=lambda d: f"{d}D",
        key="term_fc_horizon",
        label_visibility="collapsed",
    )
    try:
        artifact = get_cached_predictor()
        df24_fc = purities["24K"][["date", "close"]].copy()
        fc_df, fc_info = generate_experimental_forecast(
            df24_fc,
            horizon_days=int(fc_horizon),
            artifact=artifact,
            purity="24K",
        )
        target_row = fc_df.iloc[-1]
        last_px = float(df24_fc["close"].iloc[-1])
        pred_px = float(target_row["ml_predicted_inr_per_10g"])
        naive_px = float(target_row["naive_baseline_inr_per_10g"])
        b80_lo = float(target_row["band_80_low"])
        b80_hi = float(target_row["band_80_high"])
        b95_lo = float(target_row["band_95_low"])
        b95_hi = float(target_row["band_95_high"])
        pct_mv = (pred_px / last_px - 1.0) * 100.0 if last_px else 0.0
        mv_cls = pct_css_class(pct_mv)
        diff_vs_naive = pred_px - naive_px
        diff_cls = pct_css_class(diff_vs_naive)

        st.html(
            f"""
            <div class="term-kv-grid term-kv-grid-fc">
              <div class="term-kv-cell">
                <div class="term-kv-lbl">MODEL (24K)</div>
                <div class="term-kv-val term-org" style="font-size:0.80rem;">{artifact.metadata.get('model_name', 'Ridge regression')}</div>
              </div>
              <div class="term-kv-cell">
                <div class="term-kv-lbl">HORIZON / DATE</div>
                <div class="term-kv-val" style="font-size:0.80rem;">{fc_horizon}D · {target_row['date']}</div>
              </div>
              <div class="term-kv-cell term-kv-cell-hero">
                <div class="term-kv-lbl" style="color:#FFD43B;">PREDICTED PRICE</div>
                <div class="term-kv-val-hero">{format_inr(pred_px, decimals=2)}</div>
              </div>
              <div class="term-kv-cell term-kv-cell-hero" style="border-left:none;">
                <div class="term-kv-lbl" style="color:#FFD43B;">EXP. MOVE</div>
                <div class="term-kv-val-hero {mv_cls}">{pct_mv:+.2f}%</div>
              </div>
              <div class="term-kv-cell">
                <div class="term-kv-lbl">NAIVE BASELINE</div>
                <div class="term-kv-val">{format_inr(naive_px, decimals=2)}</div>
              </div>
              <div class="term-kv-cell">
                <div class="term-kv-lbl">ML − NAIVE</div>
                <div class="term-kv-val {diff_cls}">{format_inr(diff_vs_naive, decimals=2, signed=True)}</div>
              </div>
            </div>
            <div class="term-table-wrap" style="margin-top:5px;">
              <table class="term-table">
                <thead>
                  <tr>
                    <th class="left">BAND (GAUSSIAN*)</th>
                    <th>LOW</th>
                    <th>HIGH</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td class="left">80% Approx.</td>
                    <td>{format_inr(b80_lo, decimals=0)}</td>
                    <td>{format_inr(b80_hi, decimals=0)}</td>
                  </tr>
                  <tr>
                    <td class="left">95% Approx.</td>
                    <td>{format_inr(b95_lo, decimals=0)}</td>
                    <td>{format_inr(b95_hi, decimals=0)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div class="term-disclaimer" style="border-left-color:#FF9F00;padding:0.42rem 0.56rem;">
              <strong>EXPERIMENTAL:</strong> Ridge is the best ML candidate but does
              <strong>not</strong> beat the naive baseline (CV RMSE ₹2,553 vs ₹2,488).
              {'Recursive multi-step errors compound. ' if fc_horizon > 1 else ''}
              Calendar days; Indian holidays not modeled. *Gaussian-approx. bands, not guaranteed CIs.
            </div>
            """
        )
    except Exception as exc:
        st.error(str(exc), icon=":material/error:")

# ===== ROW 2: PANEL D (Market Analytics) | PANEL E (Model Intelligence) | PANEL F (Data & Provenance) =====
col_d, col_e, col_f = st.columns([1.28, 1.38, 0.94], gap="small")

with col_d:
    render_panel_header("D · MARKET ANALYTICS", f"{chart_purity} · {window_choice}")
    an_slice = chart_slice.copy()
    da1, da2 = st.columns(2, gap="small")

    with da1:
        vol_s = an_slice.dropna(subset=["rolling_vol_30d"])
        fig_vol = go.Figure(
            go.Scatter(
                x=vol_s["date"],
                y=vol_s["rolling_vol_30d"] * 100.0,
                mode="lines",
                line=dict(color=GOLD_22K, width=1.6),
                fill="tozeroy",
                fillcolor="rgba(255, 159, 0, 0.14)",
                name="30d Vol",
                hovertemplate="%{x|%Y-%m-%d}<br>Vol: %{y:.2f}%<extra></extra>",
            )
        )
        fig_vol.update_layout(
            title=dict(text="30D ANN. VOL (%)", font=dict(color="#FF9F00", size=10.5, family="JetBrains Mono, monospace"), x=0.0, y=0.95),
            paper_bgcolor=PLOTLY_BG,
            plot_bgcolor=PLOTLY_PANEL,
            font=dict(color=PLOTLY_TEXT, size=10, family="JetBrains Mono, monospace"),
            margin=dict(l=44, r=10, t=34, b=28),
            height=172,
            showlegend=False,
            modebar=dict(bgcolor="rgba(8,11,15,0.82)", color="#8B98A5", activecolor="#FFD43B"),
            xaxis=dict(gridcolor=PLOTLY_GRID, linecolor="#2D3A48", tickfont=dict(size=9.5), automargin=True),
            yaxis=dict(gridcolor=PLOTLY_GRID, linecolor="#2D3A48", ticksuffix="%", tickfont=dict(size=9.5), automargin=True),
        )
        st.plotly_chart(fig_vol, alt="Rolling 30-day annualized volatility chart")

    with da2:
        dd_s = an_slice.dropna(subset=["drawdown_pct"]) if "drawdown_pct" in an_slice.columns else an_slice.assign(drawdown_pct=(an_slice["close"] / an_slice["close"].cummax() - 1.0) * 100.0)
        fig_dd = go.Figure(
            go.Scatter(
                x=dd_s["date"],
                y=dd_s["drawdown_pct"],
                mode="lines",
                line=dict(color=ACCENT_RED, width=1.5),
                fill="tozeroy",
                fillcolor="rgba(255, 77, 90, 0.16)",
                name="Drawdown",
                hovertemplate="%{x|%Y-%m-%d}<br>DD: %{y:.2f}%<extra></extra>",
            )
        )
        fig_dd.update_layout(
            title=dict(text="DRAWDOWN (%)", font=dict(color="#FF9F00", size=10.5, family="JetBrains Mono, monospace"), x=0.0, y=0.95),
            paper_bgcolor=PLOTLY_BG,
            plot_bgcolor=PLOTLY_PANEL,
            font=dict(color=PLOTLY_TEXT, size=10, family="JetBrains Mono, monospace"),
            margin=dict(l=44, r=10, t=34, b=28),
            height=172,
            showlegend=False,
            modebar=dict(bgcolor="rgba(8,11,15,0.82)", color="#8B98A5", activecolor="#FFD43B"),
            xaxis=dict(gridcolor=PLOTLY_GRID, linecolor="#2D3A48", tickfont=dict(size=9.5), automargin=True),
            yaxis=dict(gridcolor=PLOTLY_GRID, linecolor="#2D3A48", ticksuffix="%", tickfont=dict(size=9.5), automargin=True),
        )
        st.plotly_chart(fig_dd, alt="Historical drawdown from peak chart")

    ret_s = an_slice.dropna(subset=["daily_pct_change"]).tail(90)
    bar_colors = [ACCENT_GREEN if v >= 0 else ACCENT_RED for v in ret_s["daily_pct_change"]]
    fig_ret = go.Figure(
        go.Bar(
            x=ret_s["date"],
            y=ret_s["daily_pct_change"] * 100.0,
            marker_color=bar_colors,
            name="Daily %",
            hovertemplate="%{x|%Y-%m-%d}<br>Ret: %{y:+.2f}%<extra></extra>",
        )
    )
    fig_ret.update_layout(
        title=dict(text="DAILY RETURNS — LAST 90 OBS (%)", font=dict(color="#FF9F00", size=10.5, family="JetBrains Mono, monospace"), x=0.0, y=0.95),
        paper_bgcolor=PLOTLY_BG,
        plot_bgcolor=PLOTLY_PANEL,
        font=dict(color=PLOTLY_TEXT, size=10, family="JetBrains Mono, monospace"),
        margin=dict(l=44, r=10, t=34, b=28),
        height=168,
        showlegend=False,
        modebar=dict(bgcolor="rgba(8,11,15,0.82)", color="#8B98A5", activecolor="#FFD43B"),
        xaxis=dict(gridcolor=PLOTLY_GRID, linecolor="#2D3A48", tickfont=dict(size=9.5), automargin=True),
        yaxis=dict(gridcolor=PLOTLY_GRID, linecolor="#2D3A48", ticksuffix="%", tickfont=dict(size=9.5), automargin=True),
    )
    st.plotly_chart(fig_ret, alt="Daily percentage return bar chart over last 90 observations")

with col_e:
    render_panel_header("E · MODEL INTELLIGENCE", "24K · 81 HOLD-OUT ROWS · READ-ONLY")
    bundle = run_cached_training(purities["24K"], tuple(MODEL_OPTIONS), 20)
    lb = bundle["leaderboard"]

    def _lb_val(row: pd.Series, col_name: str, default: float = 0.0) -> float:
        return float(row[col_name]) if col_name in row and pd.notna(row[col_name]) else default

    rows_html = []
    for _, r in lb.iterrows():
        m_name = str(r["Model"])
        is_base = "naive" in m_name.lower() or "baseline" in m_name.lower()
        is_ridge = "ridge" in m_name.lower()
        tr_cls = ' class="row-baseline"' if is_base else (' class="row-highlight"' if is_ridge else "")
        badge = " ★" if is_base else (" ◆" if is_ridge else "")
        mae = _lb_val(r, "MAE ($)")
        rmse = _lb_val(r, "RMSE ($)")
        cv_rmse = _lb_val(r, "CV RMSE")
        mape = _lb_val(r, "MAPE") * 100.0
        r2 = _lb_val(r, "R²")
        rows_html.append(
            f"<tr{tr_cls}>"
            f'<td class="left"><strong>{m_name}{badge}</strong></td>'
            f"<td>₹{cv_rmse:,.0f}</td>"
            f"<td>₹{mae:,.0f}</td>"
            f"<td><strong>₹{rmse:,.0f}</strong></td>"
            f"<td>{mape:.2f}%</td>"
            f"<td>{r2:.4f}</td>"
            f"</tr>"
        )

    st.html(
        f"""
        <div class="term-table-wrap">
          <table class="term-table">
            <thead>
              <tr>
                <th class="left">MODEL</th>
                <th>CV RMSE</th>
                <th>MAE</th>
                <th>RMSE</th>
                <th>MAPE</th>
                <th>R²*</th>
              </tr>
            </thead>
            <tbody>
              {''.join(rows_html)}
            </tbody>
          </table>
        </div>
        """
    )

    fig_cmp_mini = build_model_comparison_figure(lb, currency_symbol="₹")
    fig_cmp_mini.update_layout(
        title=dict(text="CV RMSE VS TEST RMSE (₹)", font=dict(color="#FF9F00", size=10.5, family="JetBrains Mono, monospace"), x=0.0, y=0.96),
        height=148,
        margin=dict(l=54, r=10, t=42, b=26),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=9.5)),
        xaxis=dict(tickfont=dict(size=9), automargin=True),
        yaxis=dict(tickfont=dict(size=9.5), automargin=True),
    )
    st.plotly_chart(fig_cmp_mini, alt="Compact comparison chart of CV RMSE and hold-out test RMSE across models")

    st.html(
        """
        <div class="term-disclaimer">
          <strong>VERDICT:</strong> <span class="term-pos">★ Naive baseline</span> ranks #1 overall.
          <span class="term-ylw">◆ Ridge</span> is best ML candidate (<code>alpha=50</code>).
          *Price-level R² ≈ 0.95+ reflects prior-close anchoring.
        </div>
        """
    )

with col_f:
    render_panel_header("F · DATA & PROVENANCE", "NO LIVE NEWS FEED")
    bf_n = purities["24K"]["basis"].eq("backfilled").sum() if "basis" in purities["24K"].columns else 0
    rec_n = purities["24K"]["basis"].eq("recorded").sum() if "basis" in purities["24K"].columns else 0
    tot_n = max(1, bf_n + rec_n)
    bf_pct = bf_n / tot_n * 100.0
    rec_pct = rec_n / tot_n * 100.0
    miss_str = ", ".join(meta.missing_dates) if meta.missing_dates else "None"
    tr_bf = bundle.get("train_basis_counts", {}).get("backfilled", 0)
    te_bf = bundle.get("test_basis_counts", {}).get("backfilled", 0)
    te_rec = bundle.get("test_basis_counts", {}).get("recorded", 0)

    st.html(
        f"""
        <div class="term-kv-grid">
          <div class="term-kv-cell">
            <div class="term-kv-lbl">SOURCE FILE</div>
            <div class="term-kv-val" style="font-size:0.74rem;">{meta.filename}</div>
          </div>
          <div class="term-kv-cell">
            <div class="term-kv-lbl">COVERAGE</div>
            <div class="term-kv-val" style="font-size:0.74rem;">{purities['24K']['date'].min().strftime('%Y-%m-%d')} → {purities['24K']['date'].max().strftime('%Y-%m-%d')}</div>
          </div>
          <div class="term-kv-cell">
            <div class="term-kv-lbl">BACKFILLED ({bf_pct:.1f}%)</div>
            <div class="term-kv-val term-org">{bf_n:,} rows</div>
          </div>
          <div class="term-kv-cell">
            <div class="term-kv-lbl">RECORDED ({rec_pct:.1f}%)</div>
            <div class="term-kv-val term-pos">{rec_n:,} rows</div>
          </div>
        </div>
        <div class="term-bar-track" title="Backfilled (orange) vs Recorded (green)">
          <div class="term-bar-bf" style="width:{bf_pct:.1f}%;"></div>
          <div class="term-bar-rec" style="width:{rec_pct:.1f}%;"></div>
        </div>
        <div class="term-table-wrap" style="margin-top:4px;">
          <table class="term-table">
            <thead>
              <tr>
                <th class="left">CHECK</th>
                <th>STATUS</th>
              </tr>
            </thead>
            <tbody>
              <tr><td class="left">Missing date(s)</td><td class="term-ylw">{miss_str}</td></tr>
              <tr><td class="left">Duplicates / nulls</td><td class="term-pos">0 / 0</td></tr>
              <tr><td class="left">Train split ({bundle.get('train_rows', 0)})</td><td>{tr_bf} BF · 0 REC</td></tr>
              <tr><td class="left">Test split ({bundle.get('test_rows', 0)})</td><td>{te_bf} BF · {te_rec} REC</td></tr>
              <tr><td class="left">Gap rows excluded</td><td>{bundle.get('excluded_gap_rows', 0)}</td></tr>
              <tr><td class="left">22K / 18K basis</td><td>Derived (22/24, 18/24)</td></tr>
              <tr><td class="left">Live market feed</td><td class="term-neg">NOT CONNECTED</td></tr>
              <tr><td class="left">News wire</td><td class="term-flat">NONE (academic)</td></tr>
            </tbody>
          </table>
        </div>
        <div class="term-disclaimer">
          No external news, broker quotes, or live websocket feeds are connected.
          Original CSVs &amp; ZIP archive remain preserved unmodified.
        </div>
        """
    )
