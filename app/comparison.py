"""
app/comparison.py
==================
Builds the strategy comparison table from BacktestResult objects.
"""

from __future__ import annotations

import pandas as pd

from backtesting.metrics import performance_summary


def build_comparison_table(
    results_dict: dict[str, "BacktestResult"],  # type: ignore
    benchmark_returns: pd.Series | None = None,
    risk_free: float = 0.04,
) -> pd.DataFrame:
    """
    Build a metrics × strategy comparison DataFrame.

    Parameters
    ----------
    results_dict      : strategy_name → BacktestResult
    benchmark_returns : SPY returns for relative metrics

    Returns
    -------
    pd.DataFrame  rows = metrics, columns = strategy names
    """
    rows = {}
    for name, result in results_dict.items():
        rows[name] = performance_summary(
            result.returns,
            benchmark=benchmark_returns,
            risk_free=risk_free,
            weights_df=result.weights,
        )

    df = pd.DataFrame(rows)

    # Format for display
    pct_rows = [
        "Total Return", "Ann. Return", "Ann. Volatility",
        "Max Drawdown", "CVaR (95%)", "VaR (95%)", "Avg. Turnover",
        "Alpha (ann.)",
    ]
    for metric in pct_rows:
        if metric in df.index:
            df.loc[metric] = df.loc[metric].map(lambda x: f"{x:.2%}")

    float_rows = ["Sharpe Ratio", "Sortino Ratio", "Calmar Ratio",
                  "Beta", "Info. Ratio", "Skewness", "Kurtosis"]
    for metric in float_rows:
        if metric in df.index:
            df.loc[metric] = df.loc[metric].map(lambda x: f"{x:.3f}")

    return df


def rank_strategies(
    results_dict: dict[str, "BacktestResult"],  # type: ignore
    benchmark_returns: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Rank strategies by key metrics: Sharpe, Sortino, Max Drawdown, CVaR.
    Lower rank = better.
    """
    raw_rows = {}
    for name, result in results_dict.items():
        summary = performance_summary(result.returns, benchmark=benchmark_returns)
        raw_rows[name] = {
            "Sharpe":   float(result.returns.mean() / result.returns.std() * (12**0.5)),
            "Sortino":  summary["Sortino Ratio"],
            "Max DD":   summary["Max Drawdown"],
            "CVaR":    -summary["CVaR (95%)"],   # negate so higher = better
        }

    df = pd.DataFrame(raw_rows).T
    ranks = df.rank(ascending=False)
    ranks["Composite Rank"] = ranks.mean(axis=1)
    return ranks.sort_values("Composite Rank")
