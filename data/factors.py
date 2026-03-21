"""
data/factors.py
===============
Downloads REAL Fama-French factors from Ken French's data library.

Previously the project used proxy factors constructed from the stock
universe itself — that's a shortcut that introduces look-ahead bias
and circularity (the factors depend on the same stocks being optimized).

This module downloads the actual published factors:
  - Mkt-RF : market excess return
  - SMB    : small minus big (size factor)
  - HML    : high minus low (value factor)
  - Mom    : momentum factor (from separate file)
  - RF     : risk-free rate

Source: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
The data is freely available and widely used in academic finance.

Why real factors matter:
  - Proxy SMB/HML built from 20 stocks is noisy and biased
  - Real factors are constructed from thousands of stocks with
    careful size/book-to-market breakpoints
  - Using real factors makes your factor model comparable to
    the academic literature and practitioner implementations
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from utils.helpers import disk_cache, get_logger

log = get_logger(__name__)

# Ken French data library URLs
FF3_URL  = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
MOM_URL  = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip"


def _download_french_zip(url: str) -> str:
    """Download a zip from Ken French's website and return the CSV content."""
    log.info("Downloading from Ken French data library: %s", url.split("/")[-1])
    headers = {"User-Agent": "Mozilla/5.0 (academic research)"}
    resp    = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = [n for n in zf.namelist() if n.endswith(".CSV") or n.endswith(".csv")][0]
        return zf.read(csv_name).decode("utf-8", errors="replace")


def _parse_french_csv(content: str, monthly: bool = True) -> pd.DataFrame:
    """
    Parse Ken French's CSV format.

    The files have an unusual format:
    - Header rows of description text
    - Monthly data section
    - Annual data section (separated by blank lines)
    - Percentages stored as decimals × 100 (e.g. 1.23 means 1.23%)

    We want the monthly section only and convert to decimal returns.
    """
    lines = content.split("\n")

    # Find the start of the data (first line that starts with a 6-digit date)
    data_start = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped and stripped[:6].isdigit() and len(stripped[:6]) == 6:
            data_start = i
            break

    if data_start is None:
        raise ValueError("Could not find data start in French CSV")

    # Find end of monthly section (blank line or annual section)
    data_end = data_start
    for i in range(data_start, len(lines)):
        stripped = lines[i].strip()
        if not stripped:
            data_end = i
            break
        # Annual data starts with 4-digit year
        if i > data_start and stripped[:4].isdigit() and len(stripped.split(",")[0].strip()) == 4:
            data_end = i
            break

    # Parse the data section
    data_lines = lines[data_start:data_end]
    rows = []
    for line in data_lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            rows.append(parts)

    if not rows:
        raise ValueError("No data rows found in French CSV")

    # First column is YYYYMM, rest are factor returns in percent
    df = pd.DataFrame(rows)
    df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0], format="%Y%m")
    df = df.set_index(0)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df / 100.0   # convert percent to decimal

    return df.dropna()


@disk_cache(subdir="factors")
def fetch_ff3_monthly(start: str = "2015-01-01", end: str = "2024-12-31") -> pd.DataFrame:
    """
    Download Fama-French 3-factor monthly data.

    Returns
    -------
    pd.DataFrame with columns: Mkt-RF, SMB, HML, RF
    Index: monthly DatetimeIndex
    """
    try:
        content = _download_french_zip(FF3_URL)
        df      = _parse_french_csv(content, monthly=True)

        # Rename columns
        col_map = {}
        for i, col in enumerate(df.columns):
            if i == 0:   col_map[col] = "Mkt_RF"
            elif i == 1: col_map[col] = "SMB"
            elif i == 2: col_map[col] = "HML"
            elif i == 3: col_map[col] = "RF"
        df = df.rename(columns=col_map)

        # Filter to requested period
        df.index = pd.to_datetime(df.index)
        df       = df.loc[start:end]

        log.info("FF3 factors loaded: %s rows, %s to %s",
                 len(df), df.index[0].date(), df.index[-1].date())
        return df

    except Exception as e:
        log.error("Failed to download FF3 factors: %s", e)
        log.warning("Falling back to proxy factors")
        return pd.DataFrame()


@disk_cache(subdir="factors")
def fetch_momentum_monthly(start: str = "2015-01-01", end: str = "2024-12-31") -> pd.Series:
    """
    Download Fama-French momentum factor monthly data.

    Returns
    -------
    pd.Series named "Mom"
    """
    try:
        content = _download_french_zip(MOM_URL)
        df      = _parse_french_csv(content, monthly=True)
        mom     = df.iloc[:, 0].rename("Mom")
        mom.index = pd.to_datetime(mom.index)
        return mom.loc[start:end]
    except Exception as e:
        log.error("Failed to download momentum factor: %s", e)
        return pd.Series(dtype=float, name="Mom")


def fetch_ff4_monthly(start: str = "2015-01-01", end: str = "2024-12-31") -> pd.DataFrame:
    """
    Fama-French 4-factor model: Mkt-RF + SMB + HML + Momentum.

    Returns
    -------
    pd.DataFrame with columns: Mkt_RF, SMB, HML, Mom
    """
    ff3 = fetch_ff3_monthly(start=start, end=end)
    mom = fetch_momentum_monthly(start=start, end=end)

    if ff3.empty:
        return pd.DataFrame()

    ff4 = ff3.drop(columns=["RF"], errors="ignore")
    if not mom.empty:
        ff4 = ff4.join(mom, how="left")

    return ff4.dropna()


def align_factors_to_returns(
    factors:  pd.DataFrame,
    returns:  pd.DataFrame,
) -> pd.DataFrame:
    """
    Align factor dates to the asset returns index.
    Factors are month-end; returns may be on slightly different dates.
    Uses month-period matching to handle the alignment.
    """
    if factors.empty:
        return factors

    # Convert both to period for matching
    factors_monthly = factors.copy()
    factors_monthly.index = factors_monthly.index.to_period("M")

    returns_monthly = returns.copy()
    returns_monthly.index = returns_monthly.index.to_period("M")

    aligned = factors_monthly.reindex(returns_monthly.index)
    aligned.index = returns.index   # restore original datetime index
    return aligned.dropna()


def get_risk_free_rate(
    start: str = "2015-01-01",
    end:   str = "2024-12-31",
) -> pd.Series:
    """
    Extract the risk-free rate from FF3 data.
    More reliable than using ^IRX from yfinance.
    """
    ff3 = fetch_ff3_monthly(start=start, end=end)
    if ff3.empty or "RF" not in ff3.columns:
        return pd.Series(dtype=float, name="RF")
    return ff3["RF"].rename("RF")
