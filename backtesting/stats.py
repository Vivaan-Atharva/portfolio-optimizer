"""
backtesting/stats.py
====================
Statistical rigour module — the difference between a student project
and something a quant would take seriously.

1. Bootstrap Sharpe confidence intervals
   — Is strategy A's Sharpe of 0.8 meaningfully different from 0.6?
   — We resample returns with replacement 10,000 times and compute
     the distribution of Sharpe ratios. If the 95% CI doesn't overlap
     between two strategies, the difference is statistically significant.

2. Sharpe ratio t-test (Jobson-Korkie 1981)
   — Formal hypothesis test: H0: Sharpe(A) = Sharpe(B)
   — Used by practitioners to compare strategy performance

3. Regime label validation
   — Checks whether detected regimes align with known market events:
     * COVID crash: Feb-Mar 2020 → should be "Crisis"
     * 2022 rate hike bear market: Jan-Dec 2022 → should be "Bear"
     * 2019 bull run → should be "Bull"
   — If your model doesn't catch these, the regime detector is broken

4. Maximum Drawdown significance
   — Bootstrap distribution of max drawdown
   — Answers: "is this strategy's drawdown profile genuinely better?"
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from typing import Optional
import warnings

from utils.helpers import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# 1. Bootstrap Sharpe Confidence Interval
# ---------------------------------------------------------------------------

def bootstrap_sharpe(
    returns:       pd.Series,
    n_bootstrap:   int   = 10_000,
    confidence:    float = 0.95,
    risk_free:     float = 0.04,
    ann_factor:    float = 12.0,
    random_state:  int   = 42,
) -> dict:
    """
    Bootstrap confidence interval for the annualised Sharpe ratio.

    Method: resample returns WITH replacement n_bootstrap times,
    compute Sharpe on each resample, take percentile bounds.

    Why bootstrap and not analytical?
    Returns are not normally distributed — they have fat tails and
    negative skew. The analytical Sharpe CI (Lo 2002) assumes normality.
    Bootstrap makes no distributional assumptions.

    Parameters
    ----------
    returns     : monthly return series
    n_bootstrap : number of bootstrap resamples (10k is standard)
    confidence  : CI level (0.95 = 95% CI)
    risk_free   : annual risk-free rate
    ann_factor  : periods per year (12 for monthly)

    Returns
    -------
    dict with keys:
        sharpe       : point estimate
        ci_lower     : lower bound of CI
        ci_upper     : upper bound of CI
        std_error    : bootstrap standard error
        significant  : bool — is Sharpe significantly > 0?
    """
    rng = np.random.default_rng(random_state)
    r   = returns.dropna().values
    T   = len(r)

    if T < 12:
        log.warning("Too few observations (%d) for reliable bootstrap", T)
        return {"sharpe": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
                "std_error": np.nan, "significant": False}

    rf_monthly = risk_free / ann_factor

    # Point estimate
    excess     = r - rf_monthly
    sharpe_pt  = float(excess.mean() / (excess.std() + 1e-12) * np.sqrt(ann_factor))

    # Bootstrap distribution
    sharpe_boot = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample      = rng.choice(r, size=T, replace=True)
        exc         = sample - rf_monthly
        sharpe_boot[i] = exc.mean() / (exc.std() + 1e-12) * np.sqrt(ann_factor)

    alpha    = 1 - confidence
    ci_lower = float(np.percentile(sharpe_boot, alpha / 2 * 100))
    ci_upper = float(np.percentile(sharpe_boot, (1 - alpha / 2) * 100))
    std_err  = float(sharpe_boot.std())

    # Significant if CI lower bound > 0
    significant = ci_lower > 0

    log.info(
        "Bootstrap Sharpe: %.3f [%.3f, %.3f] (SE=%.3f) significant=%s",
        sharpe_pt, ci_lower, ci_upper, std_err, significant
    )

    return {
        "sharpe":      round(sharpe_pt, 4),
        "ci_lower":    round(ci_lower, 4),
        "ci_upper":    round(ci_upper, 4),
        "std_error":   round(std_err, 4),
        "significant": significant,
        "bootstrap_dist": sharpe_boot,  # full distribution for plotting
    }


def bootstrap_sharpe_all(
    returns_dict: dict[str, pd.Series],
    n_bootstrap:  int   = 10_000,
    confidence:   float = 0.95,
    risk_free:    float = 0.04,
) -> pd.DataFrame:
    """
    Run bootstrap Sharpe CI for all strategies and return a summary DataFrame.
    """
    rows = {}
    for name, ret in returns_dict.items():
        result = bootstrap_sharpe(ret, n_bootstrap, confidence, risk_free)
        rows[name] = {
            "Sharpe":       result["sharpe"],
            "CI Lower":     result["ci_lower"],
            "CI Upper":     result["ci_upper"],
            "Std Error":    result["std_error"],
            "Significant":  result["significant"],
        }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# 2. Jobson-Korkie Sharpe Difference Test
# ---------------------------------------------------------------------------

def jobson_korkie_test(
    returns_a: pd.Series,
    returns_b: pd.Series,
    risk_free: float = 0.04,
    ann_factor: float = 12.0,
) -> dict:
    """
    Jobson-Korkie (1981) test for equality of Sharpe ratios.

    H0: Sharpe(A) = Sharpe(B)
    H1: Sharpe(A) ≠ Sharpe(B)

    The test statistic is asymptotically standard normal under H0.
    Memmel (2003) correction applied for finite samples.

    Returns
    -------
    dict with z_stat, p_value, reject_h0 (at 5% level)
    """
    aligned = pd.concat([returns_a, returns_b], axis=1).dropna()
    r_a = aligned.iloc[:, 0].values
    r_b = aligned.iloc[:, 1].values
    T   = len(r_a)

    rf = risk_free / ann_factor

    # Excess returns
    e_a = r_a - rf
    e_b = r_b - rf

    mu_a  = e_a.mean()
    mu_b  = e_b.mean()
    sig_a = e_a.std()
    sig_b = e_b.std()

    sr_a  = mu_a / (sig_a + 1e-12) * np.sqrt(ann_factor)
    sr_b  = mu_b / (sig_b + 1e-12) * np.sqrt(ann_factor)

    # Memmel (2003) variance estimator
    cov_ab = np.cov(e_a, e_b)[0, 1]
    rho    = cov_ab / (sig_a * sig_b + 1e-12)

    var_sr_diff = (1 / T) * (
        2 - 2 * rho * (sr_a * sr_b) / ann_factor
        + 0.5 * (sr_a**2 + sr_b**2)
        - (sr_a * sr_b) * (rho**2)
    )

    if var_sr_diff <= 0:
        return {"z_stat": np.nan, "p_value": np.nan, "reject_h0": False,
                "sr_a": sr_a, "sr_b": sr_b}

    z_stat  = (sr_a - sr_b) / np.sqrt(max(var_sr_diff, 1e-12))
    p_value = float(2 * (1 - stats.norm.cdf(abs(z_stat))))

    return {
        "z_stat":    round(float(z_stat), 4),
        "p_value":   round(p_value, 4),
        "reject_h0": p_value < 0.05,
        "sr_a":      round(float(sr_a), 4),
        "sr_b":      round(float(sr_b), 4),
    }


def pairwise_sharpe_tests(
    returns_dict: dict[str, pd.Series],
    risk_free:    float = 0.04,
) -> pd.DataFrame:
    """
    Run Jobson-Korkie test for all pairs of strategies.
    Returns a p-value matrix.
    """
    names  = list(returns_dict.keys())
    n      = len(names)
    pvals  = pd.DataFrame(np.ones((n, n)), index=names, columns=names)

    for i in range(n):
        for j in range(i + 1, n):
            result = jobson_korkie_test(
                returns_dict[names[i]],
                returns_dict[names[j]],
                risk_free,
            )
            pvals.iloc[i, j] = result["p_value"]
            pvals.iloc[j, i] = result["p_value"]

    return pvals.round(4)


# ---------------------------------------------------------------------------
# 3. Regime Label Validation
# ---------------------------------------------------------------------------

# Known market events with expected regime labels
KNOWN_EVENTS = {
    "COVID Crash":        ("2020-02", "2020-04", "Crisis"),
    "COVID Recovery":     ("2020-05", "2020-12", "Bull"),
    "2019 Bull Run":      ("2019-01", "2019-12", "Bull"),
    "2022 Bear Market":   ("2022-01", "2022-12", "Bear"),
    "2018 Q4 Selloff":    ("2018-10", "2018-12", "Bear"),
    "2023 Recovery":      ("2023-01", "2023-12", "Bull"),
}


def validate_regimes(regimes: pd.Series) -> pd.DataFrame:
    """
    Check whether detected regimes align with known market events.

    For each known event, computes what fraction of that period
    was labelled with the expected regime.

    A score > 0.5 means the model got the regime right for that event.
    A score < 0.3 means the model probably missed it — red flag.

    Returns
    -------
    pd.DataFrame with columns:
        Event, Expected, Dominant Detected, Match Score, Pass
    """
    results = []

    for event_name, (start, end, expected) in KNOWN_EVENTS.items():
        try:
            window = regimes.loc[start:end]
            if len(window) == 0:
                continue

            counts        = window.value_counts()
            dominant      = counts.index[0]
            match_score   = float(counts.get(expected, 0) / len(window))
            passed        = match_score >= 0.5

            results.append({
                "Event":             event_name,
                "Period":            f"{start} → {end}",
                "Expected":          expected,
                "Dominant Detected": dominant,
                "Match Score":       f"{match_score:.0%}",
                "Pass":              "✓" if passed else "✗",
            })

        except Exception as e:
            log.warning("Could not validate event '%s': %s", event_name, e)

    df = pd.DataFrame(results)
    if len(df) > 0:
        passes = (df["Pass"] == "✓").sum()
        log.info("Regime validation: %d/%d events correctly identified", passes, len(df))
    return df


def regime_validation_score(regimes: pd.Series) -> float:
    """
    Single number: fraction of known events correctly identified.
    1.0 = perfect, 0.0 = completely wrong.
    """
    df = validate_regimes(regimes)
    if len(df) == 0:
        return float("nan")
    return float((df["Pass"] == "✓").sum() / len(df))


# ---------------------------------------------------------------------------
# 4. Bootstrap Max Drawdown
# ---------------------------------------------------------------------------

def bootstrap_max_drawdown(
    returns:      pd.Series,
    n_bootstrap:  int   = 5_000,
    confidence:   float = 0.95,
    random_state: int   = 42,
) -> dict:
    """
    Bootstrap confidence interval for maximum drawdown.

    Note: bootstrapping drawdown by resampling individual returns
    breaks the path-dependency of drawdown. We use block bootstrap
    (blocks of 3 months) to preserve short-term autocorrelation.
    """
    rng    = np.random.default_rng(random_state)
    r      = returns.dropna().values
    T      = len(r)
    block  = 3   # 3-month blocks

    def _max_dd(ret_array: np.ndarray) -> float:
        cum  = np.cumprod(1 + ret_array)
        peak = np.maximum.accumulate(cum)
        dd   = (cum - peak) / (peak + 1e-12)
        return float(dd.min())

    point_mdd = _max_dd(r)

    # Block bootstrap
    n_blocks    = T // block
    mdd_boot    = np.empty(n_bootstrap)
    block_starts = np.arange(0, T - block + 1)

    for i in range(n_bootstrap):
        chosen = rng.choice(block_starts, size=n_blocks, replace=True)
        sample = np.concatenate([r[s:s+block] for s in chosen])[:T]
        mdd_boot[i] = _max_dd(sample)

    alpha    = 1 - confidence
    ci_lower = float(np.percentile(mdd_boot, alpha / 2 * 100))
    ci_upper = float(np.percentile(mdd_boot, (1 - alpha / 2) * 100))

    return {
        "max_drawdown": round(point_mdd, 4),
        "ci_lower":     round(ci_lower, 4),
        "ci_upper":     round(ci_upper, 4),
        "bootstrap_dist": mdd_boot,
    }
