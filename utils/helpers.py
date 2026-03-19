"""
utils/helpers.py
================
Shared utilities: structured logging, a simple disk-cache decorator,
and date helpers used across every module.

Nothing optimization-specific lives here — pure infrastructure.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from config import CACHE_DIR


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """
    Return a logger that writes structured lines to stdout.
    Each module calls:   log = get_logger(__name__)
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------

def _cache_key(*args: Any, **kwargs: Any) -> str:
    """Stable SHA-256 key from arbitrary positional + keyword args."""
    payload = str(args) + str(sorted(kwargs.items()))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def disk_cache(subdir: str = "") -> Callable:
    """
    Decorator: cache the return value of a function to disk (pickle).

    Usage:
        @disk_cache(subdir="prices")
        def fetch_prices(tickers, start, end): ...

    The cache is keyed on all arguments, so different inputs never collide.
    Delete .cache/ to force a fresh fetch.
    """
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            cache_dir = Path(CACHE_DIR) / subdir
            cache_dir.mkdir(parents=True, exist_ok=True)

            key  = _cache_key(*args, **kwargs)
            path = cache_dir / f"{fn.__name__}_{key}.pkl"

            if path.exists():
                with open(path, "rb") as f:
                    return pickle.load(f)

            result = fn(*args, **kwargs)

            with open(path, "wb") as f:
                pickle.dump(result, f)

            return result
        return wrapper
    return decorator


def clear_cache(subdir: str = "") -> None:
    """Delete all cached files in a subdir (or the entire cache)."""
    cache_dir = Path(CACHE_DIR) / subdir
    if cache_dir.exists():
        for p in cache_dir.glob("*.pkl"):
            p.unlink()


# ---------------------------------------------------------------------------
# Date utilities
# ---------------------------------------------------------------------------

def date_range_monthly(start: str, end: str) -> pd.DatetimeIndex:
    """Return a monthly-end DatetimeIndex between start and end."""
    return pd.date_range(start=start, end=end, freq="ME")


def rolling_windows(
    dates: pd.DatetimeIndex,
    lookback: int,
    step: int = 3,          # quarterly step in months
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """
    Yield (window_start, window_end) pairs for rolling backtests.

    Parameters
    ----------
    dates    : monthly date index spanning the full data period
    lookback : number of months in each rolling estimation window
    step     : months between rebalance dates (3 = quarterly)
    """
    windows = []
    for i in range(lookback, len(dates), step):
        win_start = dates[i - lookback]
        win_end   = dates[i]
        windows.append((win_start, win_end))
    return windows


def annualisation_factor(freq: str = "ME") -> float:
    """
    Return the number of periods per year for a given pandas frequency string.
    Used to annualise returns and volatilities consistently.
    """
    mapping = {
        "ME": 12,   # monthly-end
        "QE": 4,    # quarterly-end
        "W":  52,   # weekly
        "D":  252,  # daily
    }
    if freq not in mapping:
        raise ValueError(f"Unknown freq '{freq}'. Choose from {list(mapping)}")
    return float(mapping[freq])
