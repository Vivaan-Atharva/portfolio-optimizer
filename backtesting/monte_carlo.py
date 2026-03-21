"""
backtesting/monte_carlo.py
==========================
Monte Carlo stress testing for portfolio strategies.

What this does:
  Simulates N random market scenarios by drawing from the estimated
  return distribution and shows how each portfolio performs across
  the full distribution of outcomes — not just the historical path.

Why this matters:
  Historical backtesting shows ONE path the market took.
  Monte Carlo shows the DISTRIBUTION of possible paths.
  A strategy that looks great historically might have massive
  downside risk in scenarios that didn't happen but could have.

Methods implemented:
  1. Parametric Monte Carlo
     Draw returns from N(μ, Σ) — assumes normality.
     Fast, simple, understates tail risk.

  2. Historical Bootstrap (block)
     Resample blocks of historical returns with replacement.
     Preserves autocorrelation and fat tails.
     More realistic than parametric.

  3. Stressed scenarios
     Apply deliberate shocks: 2008-style crash, COVID-style crash,
     rate spike, correlation breakdown.
     Tests portfolio resilience to specific stress events.

Output:
  - Distribution of terminal wealth across all simulations
  - P5/P25/P50/P75/P95 percentile paths
  - Probability of loss, probability of beating benchmark
  - CVaR across simulated paths (not just historical)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from utils.helpers import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class MonteCarloResult:
    """
    Output from a Monte Carlo simulation run.

    Attributes
    ----------
    terminal_wealth   : (N,) array of final portfolio values ($1 invested)
    paths             : (T, N) array of cumulative wealth paths
    percentile_paths  : DataFrame with P5/P25/P50/P75/P95 paths
    prob_loss         : probability of losing money
    prob_beat_bench   : probability of beating benchmark
    expected_cvar     : expected CVaR across simulated paths
    """
    terminal_wealth:  np.ndarray
    paths:            np.ndarray
    percentile_paths: pd.DataFrame
    prob_loss:        float
    prob_beat_bench:  float
    expected_cvar:    float
    method:           str
    n_simulations:    int
    horizon_months:   int

    @property
    def median_terminal(self) -> float:
        return float(np.median(self.terminal_wealth))

    @property
    def p5_terminal(self) -> float:
        return float(np.percentile(self.terminal_wealth, 5))

    @property
    def p95_terminal(self) -> float:
        return float(np.percentile(self.terminal_wealth, 95))


# ---------------------------------------------------------------------------
# 1. Parametric Monte Carlo
# ---------------------------------------------------------------------------

def parametric_monte_carlo(
    weights:        np.ndarray,        # (N,) portfolio weights
    mu:             np.ndarray,        # (N,) expected monthly returns
    sigma:          np.ndarray,        # (N, N) monthly covariance
    horizon_months: int   = 36,
    n_simulations:  int   = 1_000,
    random_state:   int   = 42,
) -> MonteCarloResult:
    """
    Simulate portfolio returns by drawing from multivariate normal.

    At each time step t:
        r_t ~ N(μ, Σ)
        portfolio_return_t = wᵀ r_t

    Assumptions:
    - Returns are i.i.d. multivariate normal
    - No rebalancing (buy-and-hold for the horizon)
    - No transaction costs

    This understates tail risk because real returns have fat tails
    and negative skew. Use historical bootstrap for more realism.
    """
    rng = np.random.default_rng(random_state)
    n   = len(weights)

    # Draw (horizon × n_assets) returns for each simulation
    # Shape: (n_simulations, horizon_months, n_assets)
    all_returns = rng.multivariate_normal(
        mean=mu,
        cov=sigma,
        size=(n_simulations, horizon_months),
    )

    # Portfolio returns: (n_simulations, horizon_months)
    port_returns = all_returns @ weights

    # Cumulative wealth paths: (n_simulations, horizon_months)
    cum_wealth = np.cumprod(1 + port_returns, axis=1)

    terminal = cum_wealth[:, -1]

    return _package_result(
        terminal, cum_wealth, horizon_months, n_simulations,
        benchmark_terminal=None, method="parametric"
    )


# ---------------------------------------------------------------------------
# 2. Historical Block Bootstrap
# ---------------------------------------------------------------------------

def historical_bootstrap_monte_carlo(
    weights:        np.ndarray,
    historical_returns: pd.DataFrame,  # (T, N) historical return matrix
    horizon_months: int = 36,
    n_simulations:  int = 1_000,
    block_size:     int = 3,           # 3-month blocks preserve autocorrelation
    random_state:   int = 42,
    benchmark_weights: np.ndarray | None = None,
) -> MonteCarloResult:
    """
    Bootstrap portfolio paths from historical return blocks.

    Instead of assuming normality, we resample actual historical
    return vectors (preserving cross-sectional correlation).
    Block sampling preserves short-run autocorrelation.

    This is more realistic than parametric MC because:
    - Real fat tails and negative skew are preserved
    - Cross-asset correlations are realistic
    - Autocorrelation structure is partially preserved
    """
    rng = np.random.default_rng(random_state)
    R   = historical_returns.values   # (T, N)
    T   = len(R)

    # Number of blocks needed
    n_blocks = int(np.ceil(horizon_months / block_size))

    # All valid block starting indices
    valid_starts = np.arange(0, T - block_size + 1)

    cum_wealth   = np.empty((n_simulations, horizon_months))
    bench_term   = np.empty(n_simulations) if benchmark_weights is not None else None

    for sim in range(n_simulations):
        # Sample block start indices
        starts   = rng.choice(valid_starts, size=n_blocks, replace=True)
        # Concatenate blocks to get a path
        path_ret = np.concatenate([R[s:s+block_size] for s in starts])
        path_ret = path_ret[:horizon_months]   # trim to exact horizon

        # Portfolio return at each step
        port_r = path_ret @ weights
        cum_wealth[sim] = np.cumprod(1 + port_r)

        if benchmark_weights is not None:
            bench_r = path_ret @ benchmark_weights
            bench_term[sim] = np.prod(1 + bench_r)

    terminal = cum_wealth[:, -1]

    return _package_result(
        terminal, cum_wealth, horizon_months, n_simulations,
        benchmark_terminal=bench_term, method="historical_bootstrap"
    )


# ---------------------------------------------------------------------------
# 3. Stress Scenarios
# ---------------------------------------------------------------------------

STRESS_SCENARIOS = {
    "2008 GFC":  {
        "description": "Global Financial Crisis — equity crash + correlation spike",
        "monthly_shock": -0.08,     # avg monthly return during crisis
        "vol_multiplier": 3.5,      # volatility 3.5x normal
        "correlation_floor": 0.85,  # all assets become highly correlated
        "duration_months": 12,
    },
    "COVID Crash": {
        "description": "COVID-19 crash — sharp fast drawdown then recovery",
        "monthly_shock": -0.15,
        "vol_multiplier": 4.0,
        "correlation_floor": 0.90,
        "duration_months": 3,
    },
    "Rate Spike": {
        "description": "Rapid rate hike — growth stocks crushed, bonds fall",
        "monthly_shock": -0.04,
        "vol_multiplier": 1.8,
        "correlation_floor": 0.60,
        "duration_months": 12,
    },
    "Stagflation": {
        "description": "High inflation + low growth — 1970s style",
        "monthly_shock": -0.02,
        "vol_multiplier": 2.0,
        "correlation_floor": 0.70,
        "duration_months": 24,
    },
    "Tech Crash": {
        "description": "Dot-com style collapse — high-multiple stocks hit hardest",
        "monthly_shock": -0.06,
        "vol_multiplier": 2.5,
        "correlation_floor": 0.75,
        "duration_months": 18,
    },
}


def stress_test_portfolio(
    weights:    np.ndarray,
    mu:         np.ndarray,
    sigma:      np.ndarray,
    n_simulations: int = 1_000,
    random_state:  int = 42,
) -> pd.DataFrame:
    """
    Run each stress scenario and report portfolio outcome.

    Returns
    -------
    pd.DataFrame with one row per scenario:
        Scenario, Description, Median Return, P5 Return,
        Prob Loss, Max Drawdown (median)
    """
    rng = np.random.default_rng(random_state)
    rows = []

    for name, params in STRESS_SCENARIOS.items():
        T   = params["duration_months"]
        vol = params["vol_multiplier"]
        rho = params["correlation_floor"]
        mu_stress = np.full(len(weights), params["monthly_shock"])

        # Stressed covariance: scale variance + increase correlations
        std_diag  = np.sqrt(np.diag(sigma)) * vol
        corr_base = sigma / (np.outer(np.sqrt(np.diag(sigma)), np.sqrt(np.diag(sigma))) + 1e-12)
        # Push correlations toward floor
        corr_stressed = np.clip(corr_base, rho, 1.0)
        np.fill_diagonal(corr_stressed, 1.0)
        sigma_stressed = np.outer(std_diag, std_diag) * corr_stressed

        # Simulate under stress
        try:
            sim_returns = rng.multivariate_normal(
                mean=mu_stress,
                cov=sigma_stressed,
                size=(n_simulations, T),
            )
            port_rets    = sim_returns @ weights
            cum_wealth   = np.cumprod(1 + port_rets, axis=1)
            terminal     = cum_wealth[:, -1] - 1   # total return

            # Max drawdown per simulation
            peak = np.maximum.accumulate(cum_wealth, axis=1)
            dd   = (cum_wealth - peak) / (peak + 1e-12)
            max_dd = dd.min(axis=1)

            rows.append({
                "Scenario":       name,
                "Description":    params["description"],
                "Duration":       f"{T}m",
                "Median Return":  f"{np.median(terminal):.1%}",
                "P5 Return":      f"{np.percentile(terminal, 5):.1%}",
                "Prob Loss":      f"{(terminal < 0).mean():.0%}",
                "Median Max DD":  f"{np.median(max_dd):.1%}",
            })
        except Exception as e:
            log.warning("Stress scenario '%s' failed: %s", name, e)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Helper: package simulation results
# ---------------------------------------------------------------------------

def _package_result(
    terminal:           np.ndarray,
    cum_wealth:         np.ndarray,
    horizon_months:     int,
    n_simulations:      int,
    benchmark_terminal: np.ndarray | None,
    method:             str,
) -> MonteCarloResult:

    # Percentile paths
    pctiles = [5, 25, 50, 75, 95]
    pct_paths = pd.DataFrame(
        {f"P{p}": np.percentile(cum_wealth, p, axis=0) for p in pctiles},
        index=range(1, horizon_months + 1),
    )
    pct_paths.index.name = "Month"

    prob_loss = float((terminal < 1.0).mean())

    if benchmark_terminal is not None:
        prob_beat = float((terminal > benchmark_terminal).mean())
    else:
        prob_beat = float((terminal > 1.0).mean())

    # CVaR across simulated paths
    losses    = 1 - terminal
    var_95    = np.percentile(losses, 95)
    tail      = losses[losses >= var_95]
    exp_cvar  = float(tail.mean()) if len(tail) > 0 else float("nan")

    return MonteCarloResult(
        terminal_wealth=terminal,
        paths=cum_wealth,
        percentile_paths=pct_paths,
        prob_loss=prob_loss,
        prob_beat_bench=prob_beat,
        expected_cvar=exp_cvar,
        method=method,
        n_simulations=n_simulations,
        horizon_months=horizon_months,
    )


# ---------------------------------------------------------------------------
# Compare strategies via Monte Carlo
# ---------------------------------------------------------------------------

def compare_strategies_mc(
    results_dict:   dict,             # strategy_name → BacktestResult
    mu:             pd.Series,
    sigma:          pd.DataFrame,
    horizon_months: int = 36,
    n_simulations:  int = 1_000,
) -> dict[str, MonteCarloResult]:
    """
    Run historical bootstrap MC for all strategies.
    Uses each strategy's latest weights and full return history.
    """
    mc_results = {}

    for name, bt_result in results_dict.items():
        if len(bt_result.weights) == 0 or len(bt_result.returns) < 12:
            continue

        latest_w = bt_result.weights.iloc[-1].values
        tickers  = list(bt_result.weights.columns)

        # Align historical returns to this strategy's tickers
        from data.processor import compute_log_returns
        try:
            mc_results[name] = historical_bootstrap_monte_carlo(
                weights=latest_w,
                historical_returns=bt_result.returns.to_frame().join(
                    pd.DataFrame(index=bt_result.returns.index), how="left"
                ).fillna(0) if False else _make_return_matrix(bt_result),
                horizon_months=horizon_months,
                n_simulations=n_simulations,
            )
        except Exception as e:
            log.warning("MC failed for %s: %s", name, e)

    return mc_results


def _make_return_matrix(bt_result) -> pd.DataFrame:
    """Convert a BacktestResult to a return matrix for MC simulation."""
    r = bt_result.returns
    return r.to_frame(name="portfolio")
