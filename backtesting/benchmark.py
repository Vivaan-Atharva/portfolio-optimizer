"""
backtesting/benchmark.py
=========================
Benchmark portfolio return series for comparison.

Two benchmarks:
  1. Equal-weight (EW): 1/N allocation, rebalanced monthly.
     Simple to implement, hard to beat consistently in practice.

  2. SPY (S&P 500 ETF): the standard institutional benchmark.
     Provides a market-cap-weighted baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import BACKTEST
from data.processor import compute_log_returns, compute_simple_returns
from utils.helpers import get_logger

log = get_logger(__name__)


def equal_weight_returns(
    prices: pd.DataFrame,
    start:  str = BACKTEST.start,
    end:    str = BACKTEST.end,
    freq:   str = "ME",
) -> pd.Series:
    """
    Equal-weight (1/N) portfolio monthly returns.

    Assumes monthly rebalancing back to 1/N — zero transaction costs
    (so slightly optimistic vs a live 1/N fund).

    Returns
    -------
    pd.Series  monthly returns, index = pd.DatetimeIndex
    """
    returns = compute_log_returns(prices, freq=freq).loc[start:end]
    # Equal weight is the simple row mean of log returns
    # In log space: equally weighted portfolio ≈ average of log returns
    # (exact for small returns, very close otherwise)
    ew = returns.mean(axis=1)
    ew.name = "equal_weight"
    log.info("Equal-weight portfolio computed | %d periods", len(ew))
    return ew


def spy_returns(
    benchmark_prices: pd.Series,
    start:            str = BACKTEST.start,
    end:              str = BACKTEST.end,
    freq:             str = "ME",
) -> pd.Series:
    """
    SPY (S&P 500 ETF) monthly log returns.

    Returns
    -------
    pd.Series  monthly returns, index = pd.DatetimeIndex
    """
    r = compute_log_returns(benchmark_prices.to_frame(), freq=freq).squeeze()
    r = r.loc[start:end]
    r.name = "SPY"
    log.info("SPY benchmark computed | %d periods", len(r))
    return r


def compute_all_benchmarks(
    prices:           pd.DataFrame,
    benchmark_prices: pd.Series,
    start:            str = BACKTEST.start,
    end:              str = BACKTEST.end,
) -> pd.DataFrame:
    """
    Return a DataFrame with all benchmark returns aligned on the same index.

    Columns: ["equal_weight", "SPY"]
    """
    ew  = equal_weight_returns(prices, start, end)
    spy = spy_returns(benchmark_prices, start, end)

    df = pd.DataFrame({"equal_weight": ew, "SPY": spy}).dropna()
    log.info("Benchmarks shape: %s", df.shape)
    return df
