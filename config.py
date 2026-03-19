"""
config.py
=========
Single source of truth for every tuneable parameter in the project.
Changing a value here propagates everywhere — no magic numbers scattered across modules.
"""

from __future__ import annotations
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------

# 20-stock universe across 5 sectors — enough diversification to make
# sector constraints and factor models meaningful.
TICKERS: list[str] = [
    # Technology
    "AAPL", "MSFT", "NVDA", "GOOGL",
    # Financials
    "JPM", "GS", "BAC", "BRK-B",
    # Healthcare
    "JNJ", "UNH", "PFE", "ABBV",
    # Consumer Discretionary
    "AMZN", "TSLA", "HD", "NKE",
    # Energy
    "XOM", "CVX", "COP", "SLB",
]

SECTOR_MAP: dict[str, str] = {
    "AAPL": "Technology",   "MSFT": "Technology",
    "NVDA": "Technology",   "GOOGL": "Technology",
    "JPM": "Financials",    "GS": "Financials",
    "BAC": "Financials",    "BRK-B": "Financials",
    "JNJ": "Healthcare",    "UNH": "Healthcare",
    "PFE": "Healthcare",    "ABBV": "Healthcare",
    "AMZN": "ConsDisc",     "TSLA": "ConsDisc",
    "HD": "ConsDisc",       "NKE": "ConsDisc",
    "XOM": "Energy",        "CVX": "Energy",
    "COP": "Energy",        "SLB": "Energy",
}

BENCHMARK_TICKER: str = "SPY"    # S&P 500 ETF — main benchmark
RISK_FREE_TICKER: str = "^IRX"   # 13-week T-bill rate proxy

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

DATA_START: str = "2015-01-01"
DATA_END:   str = "2024-12-31"
CACHE_DIR:  str = ".cache"          # local disk cache for yfinance data
RETURNS_FREQ: str = "ME"            # monthly-end resampling for optimization


# ---------------------------------------------------------------------------
# Backtesting
# ---------------------------------------------------------------------------

@dataclass
class BacktestConfig:
    start: str = "2018-01-01"       # burn-in: 3 yrs of data before first trade
    end:   str = "2024-12-31"
    rebalance_freq: str = "QE"      # quarterly rebalancing
    lookback_months: int = 36       # rolling window for cov / return estimation
    transaction_cost_bps: float = 10.0   # one-way cost in basis points
    turnover_limit: float = 0.30    # max L1 turnover per rebalance (30%)


# ---------------------------------------------------------------------------
# Optimization parameters
# ---------------------------------------------------------------------------

@dataclass
class OptimizationConfig:
    # General
    min_weight: float = 0.00        # allow zero (no shorts)
    max_weight: float = 0.25        # single-name concentration cap
    max_sector_weight: float = 0.40 # sector cap

    # Mean-variance
    risk_aversion: float = 3.0      # λ in: max μᵀw - λ wᵀΣw

    # CVaR
    cvar_alpha: float = 0.95        # tail probability (95% CVaR = Expected Shortfall)

    # Robust optimization — SOCP uncertainty set
    # Uncertainty in mean returns modelled as ellipsoid: {μ̂ + Δ : ||Ω^½ Δ||₂ ≤ κ}
    robustness_kappa: float = 1.0   # radius of uncertainty ellipsoid

    # Risk parity
    risk_parity_tol: float = 1e-8   # convergence tolerance for SCA iterations
    risk_parity_max_iter: int = 500

    # Factor model
    factor_exposure_limit: float = 0.30   # max net exposure to any single factor


# ---------------------------------------------------------------------------
# Regime detection
# ---------------------------------------------------------------------------

@dataclass
class RegimeConfig:
    n_regimes: int = 3              # Bull / Bear / Crisis
    lookback_days: int = 252        # 1-year rolling window for features
    random_state: int = 42          # K-Means seed for reproducibility

    # Feature weights (normalised inside detector)
    # Features: [rolling_vol, momentum_12m, drawdown, correlation_avg]
    regime_labels: dict[int, str] = field(default_factory=lambda: {
        0: "Bull",
        1: "Bear",
        2: "Crisis",
    })


# ---------------------------------------------------------------------------
# Convenience singletons
# ---------------------------------------------------------------------------

BACKTEST  = BacktestConfig()
OPT       = OptimizationConfig()
REGIME    = RegimeConfig()
