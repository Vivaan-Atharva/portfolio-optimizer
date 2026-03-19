"""
backtesting/metrics.py
=======================
All performance metrics used in the comparison dashboard.

Every metric operates on a pd.Series of portfolio returns (simple or log).
Functions are pure (no side effects) — easy to test and compose.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ANN = 12.0   # months per year (for monthly return series)


def total_return(returns: pd.Series) -> float:
    """Compound total return over the full period."""
    return float((1 + returns).prod() - 1)


def annualised_return(returns: pd.Series) -> float:
    """Geometrically annualised return."""
    n_months = len(returns)
    if n_months == 0:
        return 0.0
    total = (1 + returns).prod()
    return float(total ** (ANN / n_months) - 1)


def annualised_volatility(returns: pd.Series) -> float:
    """Annualised standard deviation of returns."""
    return float(returns.std() * np.sqrt(ANN))


def sharpe_ratio(returns: pd.Series, risk_free_annual: float = 0.04) -> float:
    """
    Sharpe Ratio = (annualised return - risk-free) / annualised vol

    A Sharpe > 1.0 is considered good for an equity portfolio.
    """
    excess = annualised_return(returns) - risk_free_annual
    vol    = annualised_volatility(returns)
    return float(excess / (vol + 1e-12))


def sortino_ratio(returns: pd.Series, risk_free_annual: float = 0.04) -> float:
    """
    Sortino Ratio: like Sharpe but uses downside deviation only.

    Penalises downside risk, not upside volatility — more appropriate
    for asymmetric return distributions (crisis periods).
    """
    excess   = annualised_return(returns) - risk_free_annual
    downside = returns[returns < 0].std() * np.sqrt(ANN)
    return float(excess / (downside + 1e-12))


def max_drawdown(returns: pd.Series) -> float:
    """
    Maximum peak-to-trough decline as a fraction (negative number).

    MDD = min_t (P_t - max_{s≤t} P_s) / max_{s≤t} P_s
    """
    cum  = (1 + returns).cumprod()
    peak = cum.cummax()
    dd   = (cum - peak) / peak
    return float(dd.min())


def calmar_ratio(returns: pd.Series) -> float:
    """
    Calmar Ratio = annualised return / |max drawdown|

    High Calmar = good return-to-drawdown trade-off.
    """
    mdd = max_drawdown(returns)
    return float(annualised_return(returns) / (abs(mdd) + 1e-12))


def cvar_realised(returns: pd.Series, alpha: float = 0.95) -> float:
    """
    Realised Conditional Value at Risk (Expected Shortfall).

    CVaR_α = -E[r | r ≤ VaR_α]

    Computes the average loss in the worst (1-α)% of months.
    """
    losses   = -returns
    var      = np.percentile(losses, alpha * 100)
    tail     = losses[losses >= var]
    return float(tail.mean()) if len(tail) > 0 else float("nan")


def var_realised(returns: pd.Series, alpha: float = 0.95) -> float:
    """
    Realised Value at Risk at confidence level alpha.
    VaR_α = -quantile(r, 1-α)
    """
    return float(-np.percentile(returns, (1 - alpha) * 100))


def information_ratio(
    returns:    pd.Series,
    benchmark:  pd.Series,
) -> float:
    """
    Information Ratio = annualised active return / tracking error.

    Measures the quality of active management vs the benchmark.
    IR > 0.5 is considered good.
    """
    aligned     = pd.concat([returns, benchmark], axis=1).dropna()
    active      = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    ann_active  = active.mean() * ANN
    tracking_er = active.std() * np.sqrt(ANN)
    return float(ann_active / (tracking_er + 1e-12))


def beta(returns: pd.Series, benchmark: pd.Series) -> float:
    """Portfolio beta with respect to benchmark."""
    aligned = pd.concat([returns, benchmark], axis=1).dropna()
    cov_mat = np.cov(aligned.values, rowvar=False)
    return float(cov_mat[0, 1] / (cov_mat[1, 1] + 1e-12))


def alpha_annualised(
    returns:   pd.Series,
    benchmark: pd.Series,
    risk_free: float = 0.04,
) -> float:
    """
    Jensen's Alpha: annualised return above CAPM expectation.
    α = E[r_p] - [r_f + β(E[r_m] - r_f)]
    """
    b        = beta(returns, benchmark)
    r_p      = annualised_return(returns)
    r_m      = annualised_return(benchmark.reindex(returns.index).dropna())
    return float(r_p - (risk_free + b * (r_m - risk_free)))


def skewness(returns: pd.Series) -> float:
    """Return skewness.  Negative skew = fat left tail (bad)."""
    return float(stats.skew(returns.dropna()))


def kurtosis(returns: pd.Series) -> float:
    """Excess kurtosis.  High positive = fat tails."""
    return float(stats.kurtosis(returns.dropna()))


def turnover_series(weights_df: pd.DataFrame) -> pd.Series:
    """
    Compute one-way portfolio turnover at each rebalance date.
    Turnover_t = sum(|w_t - w_{t-1}|) / 2
    """
    diffs = weights_df.diff().dropna().abs()
    return diffs.sum(axis=1) / 2


# ---------------------------------------------------------------------------
# Composite summary
# ---------------------------------------------------------------------------

def performance_summary(
    returns:    pd.Series,
    benchmark:  pd.Series | None = None,
    risk_free:  float = 0.04,
    weights_df: pd.DataFrame | None = None,
) -> pd.Series:
    """
    Compute all metrics and return as a labelled Series.
    Used to populate the comparison table in the dashboard.
    """
    metrics = {
        "Total Return":          total_return(returns),
        "Ann. Return":           annualised_return(returns),
        "Ann. Volatility":       annualised_volatility(returns),
        "Sharpe Ratio":          sharpe_ratio(returns, risk_free),
        "Sortino Ratio":         sortino_ratio(returns, risk_free),
        "Max Drawdown":          max_drawdown(returns),
        "Calmar Ratio":          calmar_ratio(returns),
        "CVaR (95%)":            cvar_realised(returns),
        "VaR (95%)":             var_realised(returns),
        "Skewness":              skewness(returns),
        "Kurtosis":              kurtosis(returns),
    }

    if benchmark is not None:
        metrics["Beta"]            = beta(returns, benchmark)
        metrics["Alpha (ann.)"]    = alpha_annualised(returns, benchmark, risk_free)
        metrics["Info. Ratio"]     = information_ratio(returns, benchmark)

    if weights_df is not None:
        t = turnover_series(weights_df)
        metrics["Avg. Turnover"] = float(t.mean())

    return pd.Series(metrics)
