"""
data/fetcher.py
===============
Downloads price data from Yahoo Finance and caches it locally so you
never burn an API call twice during development.

All other modules import from here — nothing else touches yfinance directly.
"""

from __future__ import annotations

import pandas as pd
import yfinance as yf

from config import BENCHMARK_TICKER, DATA_END, DATA_START, RISK_FREE_TICKER, TICKERS
from utils.helpers import disk_cache, get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Core downloaders
# ---------------------------------------------------------------------------

@disk_cache(subdir="prices")
def fetch_prices(
    tickers: tuple[str, ...] = tuple(TICKERS),
    start: str = DATA_START,
    end:   str = DATA_END,
) -> pd.DataFrame:
    """
    Download adjusted close prices for a list of tickers.

    Returns
    -------
    pd.DataFrame  shape (T, N)  — dates × tickers, adjusted close prices.
    """
    log.info("Downloading prices for %d tickers (%s → %s)", len(tickers), start, end)

    raw = yf.download(
        list(tickers),
        start=start,
        end=end,
        auto_adjust=True,   # split + dividend adjusted
        progress=False,
    )

    # yfinance returns MultiIndex columns when >1 ticker; normalise to single level
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    # Drop days where ALL tickers are NaN (e.g. market holidays)
    prices = prices.dropna(how="all")

    # Forward-fill up to 5 days for thin markets / late listings
    prices = prices.ffill(limit=5)

    log.info("Price matrix shape: %s", prices.shape)
    return prices


@disk_cache(subdir="prices")
def fetch_benchmark(
    ticker: str = BENCHMARK_TICKER,
    start:  str = DATA_START,
    end:    str = DATA_END,
) -> pd.Series:
    """Download benchmark (SPY) adjusted close prices as a Series."""
    log.info("Downloading benchmark: %s", ticker)
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    return raw["Close"].squeeze().rename(ticker)


@disk_cache(subdir="prices")
def fetch_risk_free(
    ticker: str = RISK_FREE_TICKER,
    start:  str = DATA_START,
    end:    str = DATA_END,
) -> pd.Series:
    """
    Download 13-week T-bill yield (^IRX) as a proxy for the risk-free rate.
    Yahoo Finance returns it as an annualised percentage — we convert to
    a daily decimal rate inside processor.py.
    """
    log.info("Downloading risk-free rate: %s", ticker)
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    return raw["Close"].squeeze().rename("risk_free_annual_pct")


# ---------------------------------------------------------------------------
# Convenience: load everything at once
# ---------------------------------------------------------------------------

def load_all(
    tickers: list[str] | None = None,
    start: str = DATA_START,
    end:   str = DATA_END,
) -> dict[str, pd.DataFrame | pd.Series]:
    """
    One-call loader used by the Streamlit dashboard and backtester.

    Returns
    -------
    dict with keys: "prices", "benchmark", "risk_free"
    """
    t = tuple(tickers or TICKERS)
    return {
        "prices":     fetch_prices(t, start, end),
        "benchmark":  fetch_benchmark(start=start, end=end),
        "risk_free":  fetch_risk_free(start=start, end=end),
    }
