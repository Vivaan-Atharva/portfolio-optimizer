"""
app/charts.py
=============
Plotly chart builders. Each function takes data → returns a plotly Figure.
No Streamlit imports here — pure chart logic, easy to test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


PALETTE = {
    "mean_variance": "#6366F1",   # indigo
    "max_sharpe":    "#06B6D4",   # cyan
    "robust_socp":   "#F59E0B",   # amber
    "cvar":          "#EF4444",   # red
    "risk_parity":   "#10B981",   # emerald
    "factor_model":  "#8B5CF6",   # violet
    "equal_weight":  "#9CA3AF",   # gray
    "SPY":           "#374151",   # dark gray
}


# ---------------------------------------------------------------------------
# 1. Cumulative returns
# ---------------------------------------------------------------------------

def cumulative_return_chart(
    returns_dict: dict[str, pd.Series],
    title: str = "Cumulative Portfolio Growth ($1 invested)",
) -> go.Figure:
    fig = go.Figure()
    for name, ret in returns_dict.items():
        cum = (1 + ret).cumprod()
        fig.add_trace(go.Scatter(
            x=cum.index,
            y=cum.values,
            name=name.replace("_", " ").title(),
            line=dict(color=PALETTE.get(name, "#000"), width=2),
            hovertemplate=f"<b>{name}</b><br>%{{x}}<br>$%{{y:.3f}}<extra></extra>",
        ))
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Portfolio Value ($)",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.15),
        height=420,
    )
    return fig


# ---------------------------------------------------------------------------
# 2. Efficient frontier
# ---------------------------------------------------------------------------

def efficient_frontier_chart(
    mu: pd.Series,
    sigma: pd.DataFrame,
    strategy_points: dict[str, tuple[float, float]],  # name → (vol, ret)
) -> go.Figure:
    """Plot the efficient frontier + strategy scatter points."""
    from optimization.mean_variance import MinimumVarianceOptimizer, MeanVarianceOptimizer
    import cvxpy as cp

    tickers = list(mu.index)
    n = len(tickers)

    # Generate frontier by sweeping risk-aversion parameter
    frontier_vols, frontier_rets = [], []
    for lam in np.logspace(-1, 2, 60):
        opt = MeanVarianceOptimizer(tickers)
        try:
            res = opt.solve(mu, sigma, risk_aversion=lam)
            if res.is_valid:
                w = res.weights.values
                frontier_rets.append(float(mu.values @ w))
                frontier_vols.append(float(np.sqrt(w @ sigma.values @ w)))
        except Exception:
            pass

    fig = go.Figure()

    # Frontier curve
    if frontier_vols:
        fig.add_trace(go.Scatter(
            x=frontier_vols,
            y=frontier_rets,
            mode="lines",
            name="Efficient Frontier",
            line=dict(color="#E5E7EB", width=2, dash="dot"),
        ))

    # Individual assets
    asset_vols = np.sqrt(np.diag(sigma.values))
    fig.add_trace(go.Scatter(
        x=asset_vols,
        y=mu.values,
        mode="markers+text",
        text=tickers,
        textposition="top center",
        textfont=dict(size=10),
        marker=dict(size=7, color="#9CA3AF"),
        name="Assets",
    ))

    # Strategy points
    for name, (vol, ret) in strategy_points.items():
        fig.add_trace(go.Scatter(
            x=[vol], y=[ret],
            mode="markers",
            marker=dict(size=14, color=PALETTE.get(name, "#000"),
                        symbol="diamond", line=dict(width=1.5, color="white")),
            name=name.replace("_", " ").title(),
        ))

    fig.update_layout(
        title="Efficient Frontier & Strategy Portfolios",
        xaxis_title="Annual Volatility",
        yaxis_title="Expected Annual Return",
        height=450,
        legend=dict(orientation="h", y=-0.15),
        xaxis_tickformat=".1%",
        yaxis_tickformat=".1%",
    )
    return fig


# ---------------------------------------------------------------------------
# 3. Drawdown chart
# ---------------------------------------------------------------------------

def drawdown_chart(returns_dict: dict[str, pd.Series]) -> go.Figure:
    fig = go.Figure()
    for name, ret in returns_dict.items():
        cum  = (1 + ret).cumprod()
        peak = cum.cummax()
        dd   = (cum - peak) / peak
        fig.add_trace(go.Scatter(
            x=dd.index,
            y=dd.values,
            fill="tozeroy",
            name=name.replace("_", " ").title(),
            line=dict(color=PALETTE.get(name, "#000"), width=1),
            opacity=0.6,
        ))
    fig.update_layout(
        title="Drawdown",
        xaxis_title="Date",
        yaxis_title="Drawdown",
        yaxis_tickformat=".1%",
        height=320,
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------------------
# 4. Weight allocation heatmap
# ---------------------------------------------------------------------------

def weight_heatmap(weights_df: pd.DataFrame, strategy_name: str) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=weights_df.values.T,
        x=[str(d.date()) for d in weights_df.index],
        y=weights_df.columns.tolist(),
        colorscale="Blues",
        colorbar=dict(title="Weight"),
        hovertemplate="Date: %{x}<br>Ticker: %{y}<br>Weight: %{z:.2%}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Portfolio Weights Over Time — {strategy_name.replace('_', ' ').title()}",
        xaxis_title="Rebalance Date",
        yaxis_title="Asset",
        height=400,
    )
    return fig


# ---------------------------------------------------------------------------
# 5. Regime timeline
# ---------------------------------------------------------------------------

def regime_timeline(regimes: pd.Series) -> go.Figure:
    color_map = {"Bull": "#10B981", "Bear": "#F59E0B", "Crisis": "#EF4444"}
    fig = go.Figure()
    for regime, color in color_map.items():
        mask = regimes == regime
        dates = regimes[mask].index
        if len(dates) == 0:
            continue
        fig.add_trace(go.Scatter(
            x=dates,
            y=[regime] * len(dates),
            mode="markers",
            marker=dict(size=14, color=color, symbol="square"),
            name=regime,
        ))
    fig.update_layout(
        title="Detected Market Regimes",
        xaxis_title="Date",
        height=200,
        showlegend=True,
        yaxis=dict(categoryorder="array", categoryarray=["Crisis", "Bear", "Bull"]),
    )
    return fig


# ---------------------------------------------------------------------------
# 6. Rolling Sharpe
# ---------------------------------------------------------------------------

def rolling_sharpe_chart(
    returns_dict: dict[str, pd.Series],
    window: int = 12,
    risk_free_monthly: float = 0.04 / 12,
) -> go.Figure:
    fig = go.Figure()
    for name, ret in returns_dict.items():
        excess        = ret - risk_free_monthly
        rolling_mean  = excess.rolling(window).mean() * 12
        rolling_std   = ret.rolling(window).std() * (12 ** 0.5)
        rolling_sharp = rolling_mean / (rolling_std + 1e-12)
        fig.add_trace(go.Scatter(
            x=rolling_sharp.index,
            y=rolling_sharp.values,
            name=name.replace("_", " ").title(),
            line=dict(color=PALETTE.get(name, "#000"), width=1.5),
        ))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(
        title=f"Rolling {window}-Month Sharpe Ratio",
        xaxis_title="Date",
        yaxis_title="Sharpe Ratio",
        height=320,
        hovermode="x unified",
    )
    return fig
