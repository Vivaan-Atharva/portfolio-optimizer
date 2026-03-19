"""
data/processor.py
=================
Transforms raw prices into the statistical inputs that every optimizer needs:

  1. Log returns  — additive, normally approximated, time-consistent
  2. Covariance   — Ledoit-Wolf shrinkage (better conditioned than sample cov)
  3. Expected returns — several estimators (historical mean, CAPM, shrinkage)
  4. Factor loadings  — OLS betas on Fama-French-style factors

Why Ledoit-Wolf?
  The sample covariance matrix Σ̂ = (1/T) Xᵀ X is singular when N > T and
  noisy when T is only moderately larger than N. Ledoit-Wolf finds the
  optimal linear combination  Σ_lw = α F + (1-α) Σ̂  where F is a structured
  target (constant-correlation or identity scaled), minimising the expected
  Frobenius error. This gives a well-conditioned, invertible matrix — critical
  for CVXPY's Cholesky-based SOCP solver.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from utils.helpers import annualisation_factor, get_logger

log = get_logger(__name__)

ANN = annualisation_factor("ME")   # 12 — annualise monthly stats


# ---------------------------------------------------------------------------
# 1. Returns
# ---------------------------------------------------------------------------

def compute_log_returns(prices: pd.DataFrame, freq: str = "ME") -> pd.DataFrame:
    """
    Compute log returns and resample to the given frequency.

    Log returns  r_t = ln(P_t / P_{t-1})  are:
    - Time-additive:  r_{0→2} = r_{0→1} + r_{1→2}
    - Symmetric:      +10% and -10% are equal in magnitude
    - Approximately normal for daily data

    Parameters
    ----------
    prices : daily adjusted close prices
    freq   : pandas offset string for resampling (default "ME" = month-end)
    """
    daily_log = np.log(prices / prices.shift(1)).dropna()

    if freq == "D":
        return daily_log

    # Resample: sum log returns within each period (equivalent to compounding)
    monthly = daily_log.resample(freq).sum()
    return monthly.dropna(how="all")


def compute_simple_returns(prices: pd.DataFrame, freq: str = "ME") -> pd.DataFrame:
    """Simple percentage returns — used for P&L calculations, not optimization."""
    daily = prices.pct_change().dropna()
    if freq == "D":
        return daily
    return (1 + daily).resample(freq).prod() - 1


# ---------------------------------------------------------------------------
# 2. Covariance estimation
# ---------------------------------------------------------------------------

def compute_covariance(
    returns: pd.DataFrame,
    method: str = "ledoit_wolf",
    annualise: bool = True,
) -> pd.DataFrame:
    """
    Estimate the covariance matrix of asset returns.

    Parameters
    ----------
    returns  : T × N DataFrame of log returns (monthly)
    method   : "ledoit_wolf" | "sample"
    annualise: multiply by 12 to get annual covariance

    Returns
    -------
    N × N DataFrame — positive definite covariance matrix
    """
    X = returns.dropna().values  # shape (T, N)

    if method == "ledoit_wolf":
        lw = LedoitWolf().fit(X)
        cov = lw.covariance_
        log.info(
            "Ledoit-Wolf shrinkage coefficient α=%.4f (higher = more shrinkage)",
            lw.shrinkage_,
        )
    elif method == "sample":
        cov = np.cov(X, rowvar=False)
    else:
        raise ValueError(f"Unknown method '{method}'")

    if annualise:
        cov = cov * ANN   # monthly → annual: multiply by 12

    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def compute_correlation(returns: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix — for visualisation and regime features."""
    return returns.corr()


# ---------------------------------------------------------------------------
# 3. Expected return estimators
# ---------------------------------------------------------------------------

def historical_mean(returns: pd.DataFrame, annualise: bool = True) -> pd.Series:
    """
    Sample mean of log returns.
    Noisy but unbiased — we'll use shrinkage / robust methods in the optimizers.
    """
    mu = returns.mean()
    return mu * ANN if annualise else mu


def capm_expected_returns(
    returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    risk_free_annual: float = 0.04,
) -> pd.Series:
    """
    CAPM:  E[r_i] = r_f + β_i * (E[r_m] - r_f)

    Computes OLS betas of each asset against the market (benchmark),
    then scales by the market risk premium.
    """
    rf_monthly = risk_free_annual / ANN
    excess_mkt = benchmark_returns - rf_monthly
    betas = {}
    for ticker in returns.columns:
        excess_asset = returns[ticker] - rf_monthly
        aligned = pd.concat([excess_asset, excess_mkt], axis=1).dropna()
        # β = Cov(r_i, r_m) / Var(r_m)
        beta = aligned.cov().iloc[0, 1] / aligned.iloc[:, 1].var()
        betas[ticker] = beta

    mkt_premium = excess_mkt.mean() * ANN
    rf_annual   = risk_free_annual

    return pd.Series({t: rf_annual + b * mkt_premium for t, b in betas.items()})


def shrinkage_mean(
    returns: pd.DataFrame,
    shrink_target: float | None = None,
    annualise: bool = True,
) -> pd.Series:
    """
    James-Stein shrinkage of the mean toward a grand mean target.
    Reduces estimation error when N is large relative to T.

    μ_shrunk = (1 - α) μ̂ + α * μ_target
    where α is set analytically to minimise MSE.
    """
    mu_hat = returns.mean()
    target = shrink_target if shrink_target is not None else mu_hat.mean()

    T, N = returns.shape
    # James-Stein shrinkage intensity
    alpha = min(1.0, (N - 2) / (T * ((mu_hat - target) ** 2).sum() + 1e-12))

    mu_shrunk = (1 - alpha) * mu_hat + alpha * target
    log.info("JS shrinkage α=%.4f applied to expected returns", alpha)
    return mu_shrunk * ANN if annualise else mu_shrunk


# ---------------------------------------------------------------------------
# 4. Factor loadings (for factor_model.py)
# ---------------------------------------------------------------------------

def compute_factor_loadings(
    returns: pd.DataFrame,
    factors: pd.DataFrame,
) -> pd.DataFrame:
    """
    Estimate factor betas via OLS:  r_i = α_i + B_i F + ε_i

    Parameters
    ----------
    returns : T × N asset log returns
    factors : T × K factor returns (e.g. Mkt-RF, SMB, HML)

    Returns
    -------
    N × K DataFrame of factor loadings (betas)

    Note: we construct proxy Fama-French factors from the universe itself
    in regime_detector.py to avoid an external data dependency.
    """
    from numpy.linalg import lstsq

    aligned = returns.join(factors, how="inner").dropna()
    X = aligned[factors.columns].values            # (T, K)
    X_aug = np.c_[np.ones(len(X)), X]             # add intercept column

    loadings = {}
    for ticker in returns.columns:
        y = aligned[ticker].values                 # (T,)
        coef, _, _, _ = lstsq(X_aug, y, rcond=None)
        loadings[ticker] = coef[1:]                # drop intercept

    return pd.DataFrame(loadings, index=factors.columns).T  # N × K


def build_proxy_factors(
    returns: pd.DataFrame,
    benchmark_returns: pd.Series,
) -> pd.DataFrame:
    """
    Build three proxy Fama-French factors directly from the universe.

    Factor 1 — Market (Mkt): benchmark excess return
    Factor 2 — Size  (SMB):  equal-weight small minus large
                              (bottom 25% market-cap proxy = high vol vs low vol)
    Factor 3 — Value (HML):  high-vol minus low-vol (momentum reversal proxy)

    This avoids a hard dependency on the Ken French data library while still
    producing meaningful multi-factor loadings.
    """
    mkt = benchmark_returns.reindex(returns.index).fillna(0)

    # Proxy SMB: high-volatility stocks (tend to be smaller) minus low-vol
    vols = returns.std()
    q25, q75 = vols.quantile(0.25), vols.quantile(0.75)
    small = returns.loc[:, vols >= q75].mean(axis=1)
    large = returns.loc[:, vols <= q25].mean(axis=1)
    smb   = small - large

    # Proxy HML: momentum reversal — past-12m losers minus winners
    cum_12m = returns.iloc[-12:].sum()
    q25r, q75r = cum_12m.quantile(0.25), cum_12m.quantile(0.75)
    value   = returns.loc[:, cum_12m <= q25r].mean(axis=1)
    growth  = returns.loc[:, cum_12m >= q75r].mean(axis=1)
    hml     = value - growth

    return pd.DataFrame({"Mkt": mkt, "SMB": smb, "HML": hml})


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def prepare_inputs(
    prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    window_start: str | None = None,
    window_end:   str | None = None,
    return_method: str = "ledoit_wolf",
) -> dict:
    """
    One-call function used by the backtester for each rolling window.

    Returns
    -------
    dict with keys:
      "returns"      : T × N log return DataFrame
      "mu"           : N expected annual returns (shrinkage)
      "sigma"        : N × N annual covariance
      "factors"      : T × 3 proxy factor returns
      "factor_betas" : N × 3 factor loadings
    """
    returns = compute_log_returns(prices, freq="ME")
    bench_r = compute_log_returns(benchmark_prices.to_frame(), freq="ME").squeeze()

    if window_start:
        returns = returns.loc[window_start:]
    if window_end:
        returns = returns.loc[:window_end]
        bench_r = bench_r.loc[:window_end]

    mu    = shrinkage_mean(returns)
    sigma = compute_covariance(returns, method=return_method)
    facs  = build_proxy_factors(returns, bench_r)
    betas = compute_factor_loadings(returns, facs)

    return {
        "returns":      returns,
        "mu":           mu,
        "sigma":        sigma,
        "factors":      facs,
        "factor_betas": betas,
    }
