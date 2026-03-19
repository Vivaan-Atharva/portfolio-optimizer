"""
app/dashboard.py — PORTOPT Engine
Bloomberg Terminal × modern web aesthetic.
Dark, dense, monospaced, precise.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import TICKERS, BACKTEST, DATA_START, DATA_END
from data.fetcher import load_all
from data.processor import prepare_inputs, compute_log_returns
from data.regime_detector import detect_regimes
from backtesting.engine import BacktestEngine
from backtesting.benchmark import compute_all_benchmarks
from backtesting.metrics import performance_summary
from app.charts import (
    cumulative_return_chart, efficient_frontier_chart,
    drawdown_chart, weight_heatmap, regime_timeline, rolling_sharpe_chart,
)
from app.comparison import build_comparison_table, rank_strategies

# ---------------------------------------------------------------------------
# Page config — must be first Streamlit call
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="PORTOPT // CVXPY Engine",
    page_icon="▦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Mono', monospace !important; }

.stApp {
    background-color: #080C14;
    background-image:
        linear-gradient(rgba(0,212,170,0.015) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,212,170,0.015) 1px, transparent 1px);
    background-size: 40px 40px;
}

[data-testid="stSidebar"] {
    background-color: #060A10 !important;
    border-right: 1px solid rgba(0,212,170,0.15) !important;
}

[data-testid="stMetric"] {
    background: #0D1421;
    border: 1px solid rgba(0,212,170,0.12);
    border-left: 2px solid #00D4AA;
    padding: 12px 16px !important;
    border-radius: 2px !important;
}
[data-testid="stMetricLabel"] {
    font-size: 10px !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: #4A7A8A !important;
    font-family: 'IBM Plex Mono', monospace !important;
}
[data-testid="stMetricValue"] {
    font-size: 22px !important;
    font-weight: 600 !important;
    color: #00D4AA !important;
    font-family: 'IBM Plex Mono', monospace !important;
}

[data-testid="stTabs"] button {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: #4A7A8A !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #00D4AA !important;
    border-bottom: 2px solid #00D4AA !important;
    background: transparent !important;
}

.stButton > button {
    background: transparent !important;
    border: 1px solid #00D4AA !important;
    color: #00D4AA !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    border-radius: 2px !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover {
    background: rgba(0,212,170,0.08) !important;
    box-shadow: 0 0 16px rgba(0,212,170,0.25) !important;
}

hr { border-color: rgba(0,212,170,0.1) !important; }

h2, h3 {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    font-weight: 500 !important;
    letter-spacing: 0.2em !important;
    color: #4A7A8A !important;
    text-transform: uppercase !important;
    border-bottom: 1px solid rgba(0,212,170,0.08) !important;
    padding-bottom: 6px !important;
    margin-top: 20px !important;
}

[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
    background-color: rgba(0,212,170,0.08) !important;
    border: 1px solid rgba(0,212,170,0.25) !important;
    border-radius: 2px !important;
    color: #00D4AA !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 10px !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

c1, c2 = st.columns([3, 1])
with c1:
    st.markdown("""
    <div style="padding:8px 0 20px;">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:10px;
                    letter-spacing:0.3em;color:#00D4AA;text-transform:uppercase;margin-bottom:4px;">
            ▦ PORTOPT // CVXPY OPTIMIZATION ENGINE v1.0
        </div>
        <div style="font-family:'IBM Plex Sans',sans-serif;font-size:26px;
                    font-weight:300;color:#C8D8E8;letter-spacing:-0.02em;">
            Portfolio Optimization Suite
        </div>
        <div style="font-family:'IBM Plex Mono',monospace;font-size:10px;
                    color:#2A5A6A;margin-top:4px;letter-spacing:0.05em;">
            Mean-Variance · CVaR · Robust SOCP · Risk Parity · Factor Models · Regime Detection
        </div>
    </div>
    """, unsafe_allow_html=True)
with c2:
    st.markdown("""
    <div style="text-align:right;padding-top:12px;">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:9px;
                    color:#2A5A6A;letter-spacing:0.15em;">SYSTEM STATUS</div>
        <div style="font-family:'IBM Plex Mono',monospace;font-size:13px;
                    color:#00D4AA;margin-top:2px;">● ONLINE</div>
        <div style="font-family:'IBM Plex Mono',monospace;font-size:9px;
                    color:#2A5A6A;margin-top:6px;">SOLVER ENGINE</div>
        <div style="font-family:'IBM Plex Mono',monospace;font-size:11px;
                    color:#C8D8E8;">CLARABEL / SCS</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("""
    <div style="font-family:'IBM Plex Mono',monospace;font-size:10px;
                letter-spacing:0.2em;color:#00D4AA;text-transform:uppercase;
                padding:4px 0 12px;border-bottom:1px solid rgba(0,212,170,0.1);">
        ▸ Configuration
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**DATA RANGE**")
    data_start = st.text_input("", value=DATA_START, key="ds")
    data_end   = st.text_input("", value=DATA_END,   key="de")

    st.markdown("**BACKTEST WINDOW**")
    col1, col2 = st.columns(2)
    with col1:
        bt_start = st.text_input("", value=BACKTEST.start, key="bs")
    with col2:
        bt_end = st.text_input("", value=BACKTEST.end, key="be")

    st.markdown("**UNIVERSE**")
    selected_tickers = st.multiselect("", options=TICKERS, default=TICKERS[:12], key="tickers")

    st.markdown("**STRATEGIES**")
    run_strategies = st.multiselect(
        "",
        options=["mean_variance","max_sharpe","robust_socp","cvar","risk_parity","factor_model","regime_aware"],
        default=["max_sharpe","robust_socp","risk_parity","regime_aware"],
        key="strats"
    )

    st.markdown("**PARAMETERS**")
    risk_aversion = st.slider("Risk Aversion λ", 0.5, 10.0, 3.0, 0.5)
    cvar_alpha    = st.slider("CVaR α",           0.90, 0.99, 0.95, 0.01)
    kappa         = st.slider("Robustness κ",     0.0,  3.0,  1.0,  0.25)
    tc_bps        = st.slider("Transaction Cost (bps)", 0, 30, 10)

    st.markdown("")
    run_button = st.button("▶  EXECUTE BACKTEST", use_container_width=True)

    st.markdown("""
    <div style="font-family:'IBM Plex Mono',monospace;font-size:9px;color:#1A3A4A;
                text-align:center;margin-top:24px;letter-spacing:0.08em;line-height:2;">
        CVXPY 1.4 · CLARABEL SOLVER<br>
        LEDOIT-WOLF SHRINKAGE<br>
        K-MEANS REGIME DETECTION<br>
        ROCKAFELLAR-URYASEV CVaR
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

for key in ["results","benchmarks","regimes","inputs"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if run_button:
    if len(selected_tickers) < 4:
        st.error("[ ERROR ] Minimum 4 tickers required.")
        st.stop()

    with st.status("Initialising pipeline...", expanded=True) as status:
        st.write("↳ Fetching market data...")
        data      = load_all(tickers=selected_tickers, start=data_start, end=data_end)
        prices    = data["prices"]
        benchmark = data["benchmark"]

        st.write("↳ Computing Ledoit-Wolf covariance + shrinkage μ...")
        inputs = prepare_inputs(prices, benchmark)
        st.session_state["inputs"] = inputs

        st.write("↳ K-Means regime detection (Bull/Bear/Crisis)...")
        returns    = compute_log_returns(prices, freq="ME")
        regimes, _ = detect_regimes(returns)
        st.session_state["regimes"] = regimes

        st.write("↳ Computing benchmarks (EW + SPY)...")
        BACKTEST.start = bt_start
        BACKTEST.end   = bt_end
        BACKTEST.transaction_cost_bps = tc_bps
        benchmarks = compute_all_benchmarks(prices, benchmark, start=bt_start, end=bt_end)
        st.session_state["benchmarks"] = benchmarks

        results = {}
        for i, strategy in enumerate(run_strategies):
            st.write(f"↳ [{i+1}/{len(run_strategies)}] Running {strategy.upper()} optimizer...")
            engine   = BacktestEngine(prices, benchmark, cfg=BACKTEST)
            override = None if strategy == "regime_aware" else strategy
            results[strategy] = engine.run(strategy=override)

        st.session_state["results"] = results
        status.update(label=f"[ COMPLETE ] {len(results)} strategies optimized", state="complete")

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

results    = st.session_state.get("results")
benchmarks = st.session_state.get("benchmarks")
regimes    = st.session_state.get("regimes")
inputs     = st.session_state.get("inputs")

if results is None:
    st.markdown("""
    <div style="text-align:center;padding:80px 0;font-family:'IBM Plex Mono',monospace;">
        <div style="font-size:48px;color:rgba(0,212,170,0.15);margin-bottom:16px;">▦</div>
        <div style="font-size:12px;color:#2A5A6A;letter-spacing:0.2em;">
            AWAITING INPUT — CONFIGURE PARAMETERS AND EXECUTE BACKTEST
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

returns_dict = {n: r.returns for n, r in results.items()}
if benchmarks is not None:
    returns_dict["equal_weight"] = benchmarks["equal_weight"]
    returns_dict["SPY"]          = benchmarks["SPY"]

# KPI strip
st.markdown("**LIVE METRICS**")
kpi_cols = st.columns(len(results) + 2)
for col, (name, res) in zip(kpi_cols, results.items()):
    with col:
        total_r = float((1 + res.returns).prod() - 1)
        sharpe  = float(res.returns.mean() / res.returns.std() * 12**0.5) if res.returns.std() > 0 else 0
        st.metric(name.replace("_"," ").upper(), f"{total_r:+.1%}", delta=f"SR {sharpe:.2f}")

if benchmarks is not None:
    with kpi_cols[len(results)]:
        st.metric("SPY", f"{float((1+benchmarks['SPY']).prod()-1):+.1%}", delta="benchmark")
    with kpi_cols[len(results)+1]:
        st.metric("EQ WEIGHT", f"{float((1+benchmarks['equal_weight']).prod()-1):+.1%}", delta="1/N")

st.markdown("---")

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "PERFORMANCE", "FRONTIER", "DEEP DIVE", "COMPARISON", "REGIMES"
])

# ── Tab 1 ──
with tab1:
    st.plotly_chart(cumulative_return_chart(returns_dict), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(drawdown_chart(returns_dict), use_container_width=True)
    with c2:
        st.plotly_chart(rolling_sharpe_chart(returns_dict), use_container_width=True)

# ── Tab 2 ──
with tab2:
    if inputs is not None:
        mu, sigma = inputs["mu"], inputs["sigma"]
        pts = {}
        for name, res in results.items():
            if len(res.weights) > 0:
                w  = res.weights.iloc[-1].values
                ma = mu.reindex(res.weights.columns).fillna(0)
                sa = sigma.reindex(index=res.weights.columns, columns=res.weights.columns).fillna(0)
                pts[name] = (float(np.sqrt(w @ sa.values @ w)), float(ma.values @ w))
        st.plotly_chart(efficient_frontier_chart(mu, sigma, pts), use_container_width=True)

# ── Tab 3 ──
with tab3:
    sel = st.selectbox("STRATEGY", list(results.keys()), format_func=lambda x: x.replace("_"," ").upper())
    res = results[sel]
    if len(res.weights) > 0:
        st.plotly_chart(weight_heatmap(res.weights, sel), use_container_width=True)
        st.markdown("**LATEST ALLOCATION**")
        lw = res.weights.iloc[-1].sort_values(ascending=False)
        lw.index = lw.index.str.replace("-", "_")
        fig_w = px.bar(x=lw.index, y=lw.values,
                       color=lw.values,
                       color_continuous_scale=[[0,"#0D1421"],[0.5,"#006D5B"],[1,"#00D4AA"]])
        fig_w.update_layout(
            paper_bgcolor="#080C14", plot_bgcolor="#080C14",
            font=dict(family="IBM Plex Mono", color="#C8D8E8", size=11),
            showlegend=False, coloraxis_showscale=False,
            height=260, margin=dict(l=0,r=0,t=10,b=0),
            yaxis=dict(tickformat=".1%", gridcolor="rgba(0,212,170,0.05)"),
            xaxis=dict(gridcolor="rgba(0,212,170,0.05)"),
        )
        fig_w.update_traces(marker_line_width=0)
        st.plotly_chart(fig_w, use_container_width=True)

    if regimes is not None and len(res.returns) > 0:
        aligned = pd.concat([res.returns, regimes], axis=1).dropna()
        aligned.columns = ["return", "regime"]
        rp = aligned.groupby("regime")["return"].agg(["mean","std","count"])
        rp.columns = ["Avg Return","Std Dev","Periods"]
        rp["Avg Return"] = rp["Avg Return"].map("{:.2%}".format)
        rp["Std Dev"]    = rp["Std Dev"].map("{:.2%}".format)
        st.markdown("**PERFORMANCE BY REGIME**")
        st.dataframe(rp, use_container_width=True)

# ── Tab 4 ──
with tab4:
    spy_series = benchmarks["SPY"] if benchmarks is not None else None
    st.markdown("**STRATEGY COMPARISON MATRIX**")
    st.dataframe(build_comparison_table(results, benchmark_returns=spy_series),
                 use_container_width=True, height=480)

    st.markdown("**COMPOSITE RANKING**")
    st.dataframe(rank_strategies(results, benchmark_returns=spy_series), use_container_width=True)

    st.markdown("**STRATEGY CARDS**")
    s_cols = st.columns(len(results))
    for col, (name, res) in zip(s_cols, results.items()):
        with col:
            total_r = float((1+res.returns).prod()-1)
            sharpe  = float(res.returns.mean()/res.returns.std()*12**0.5) if res.returns.std()>0 else 0
            max_dd  = float(((1+res.returns).cumprod()/(1+res.returns).cumprod().cummax()-1).min())
            cvar_95 = float(-res.returns.nsmallest(max(1,int(len(res.returns)*0.05))).mean())
            ret_color = "#00D4AA" if total_r > 0 else "#FF4A6E"
            st.markdown(f"""
            <div style="background:#0D1421;border:1px solid rgba(0,212,170,0.1);
                        border-top:2px solid #00D4AA;padding:16px;border-radius:2px;
                        font-family:'IBM Plex Mono',monospace;margin-bottom:8px;">
                <div style="font-size:9px;letter-spacing:0.2em;color:#4A7A8A;
                            text-transform:uppercase;margin-bottom:10px;">
                    {name.replace("_"," ")}
                </div>
                <div style="font-size:20px;color:{ret_color};font-weight:600;margin-bottom:10px;">
                    {total_r:+.1%}
                </div>
                <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                    <span style="font-size:10px;color:#4A7A8A;">Sharpe</span>
                    <span style="font-size:11px;color:#C8D8E8;">{sharpe:.3f}</span>
                </div>
                <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                    <span style="font-size:10px;color:#4A7A8A;">Max DD</span>
                    <span style="font-size:11px;color:#FF4A6E;">{max_dd:.1%}</span>
                </div>
                <div style="display:flex;justify-content:space-between;">
                    <span style="font-size:10px;color:#4A7A8A;">CVaR 95%</span>
                    <span style="font-size:11px;color:#C8D8E8;">{cvar_95:.2%}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

# ── Tab 5 ──
with tab5:
    if regimes is not None:
        st.plotly_chart(regime_timeline(regimes), use_container_width=True)
        counts = regimes.value_counts()
        r_cols = st.columns(3)
        colors = {"Bull":"#00D4AA","Bear":"#F5A623","Crisis":"#FF4A6E"}
        for col, (regime, count) in zip(r_cols, counts.items()):
            with col:
                c = colors.get(regime, "#C8D8E8")
                st.markdown(f"""
                <div style="background:#0D1421;border:1px solid rgba(255,255,255,0.04);
                            border-left:3px solid {c};padding:16px;border-radius:2px;
                            font-family:'IBM Plex Mono',monospace;">
                    <div style="font-size:9px;color:#4A7A8A;letter-spacing:0.2em;
                                text-transform:uppercase;">{regime} REGIME</div>
                    <div style="font-size:28px;color:{c};font-weight:500;margin:6px 0 2px;">{count}</div>
                    <div style="font-size:10px;color:#4A7A8A;">
                        periods · {count/len(regimes):.0%} of sample
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("**RETURN MATRIX: STRATEGY × REGIME**")
        rows = {}
        for name, res in results.items():
            aligned = pd.concat([res.returns, regimes], axis=1).dropna()
            aligned.columns = ["return","regime"]
            rows[name] = aligned.groupby("regime")["return"].mean()
        st.dataframe(pd.DataFrame(rows).T.style.format("{:.2%}"), use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="font-family:'IBM Plex Mono',monospace;font-size:9px;color:#1A3A4A;
            display:flex;justify-content:space-between;letter-spacing:0.08em;padding-bottom:8px;">
    <span>PORTOPT ENGINE v1.0 · CVXPY 1.4</span>
    <span>LEDOIT-WOLF · ROCKAFELLAR-URYASEV · K-MEANS</span>
    <span>FOR RESEARCH PURPOSES ONLY</span>
</div>
""", unsafe_allow_html=True)
