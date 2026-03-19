"""
optimization/constraints.py
============================
Reusable CVXPY constraint builders that any optimizer can import.

Separating constraints from objective functions is good software design:
  - Each optimizer focuses only on its objective
  - Constraints are tested independently
  - Adding a new constraint (e.g. ESG score floor) requires editing one file

All functions accept a cp.Variable `w` and return list[cp.Constraint].
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import cvxpy as cp
from typing import Optional

from config import OPT, SECTOR_MAP, TICKERS


# ---------------------------------------------------------------------------
# Sector constraint matrix builder
# ---------------------------------------------------------------------------

def build_sector_matrix(
    tickers: list[str],
    sector_map: dict[str, str] = SECTOR_MAP,
) -> np.ndarray:
    """
    Build a K × N binary matrix A where A[k, i] = 1 if ticker i is in sector k.

    Used in the constraint:  A @ w <= max_sector_weight
    which limits total allocation to any single sector.

    Example (5 sectors, 20 tickers):
      A @ w gives a 5-vector of per-sector weight sums.
      Requiring each ≤ 0.40 ensures no sector dominates the portfolio.
    """
    sectors = sorted(set(sector_map[t] for t in tickers if t in sector_map))
    A = np.zeros((len(sectors), len(tickers)))
    for s_idx, sector in enumerate(sectors):
        for t_idx, ticker in enumerate(tickers):
            if sector_map.get(ticker) == sector:
                A[s_idx, t_idx] = 1.0
    return A


# ---------------------------------------------------------------------------
# Individual constraint builders
# ---------------------------------------------------------------------------

def long_only(w: cp.Variable) -> list[cp.Constraint]:
    """No short positions: w_i >= 0 for all i."""
    return [w >= 0]


def fully_invested(w: cp.Variable) -> list[cp.Constraint]:
    """Weights sum to 1 (fully invested, no cash)."""
    return [cp.sum(w) == 1]


def position_limits(
    w: cp.Variable,
    min_weight: float = OPT.min_weight,
    max_weight: float = OPT.max_weight,
) -> list[cp.Constraint]:
    """
    Per-asset weight bounds:  min_weight <= w_i <= max_weight

    Setting max_weight = 0.25 prevents any single stock from dominating,
    which is both a regulatory requirement in some funds and a risk-mgmt practice.
    """
    return [w >= min_weight, w <= max_weight]


def sector_limits(
    w: cp.Variable,
    sector_matrix: np.ndarray,
    max_sector_weight: float = OPT.max_sector_weight,
) -> list[cp.Constraint]:
    """
    Per-sector weight cap: (A @ w)_k <= max_sector_weight

    A is the K × N binary sector membership matrix from build_sector_matrix().
    """
    return [sector_matrix @ w <= max_sector_weight]


def turnover_limit(
    w: cp.Variable,
    w_prev: np.ndarray,
    max_turnover: float = 0.30,
) -> list[cp.Constraint]:
    """
    L1 turnover constraint: ||w - w_prev||₁ <= max_turnover

    The L1 norm ||Δw||₁ = sum(|w_i - w_prev_i|) is the total one-way
    portfolio turnover.  CVXPY handles the absolute value via cp.norm1().

    Economically: limiting turnover to 30% per rebalance bounds transaction costs.
    A 30% turnover at 10bps one-way = 3bps drag on the portfolio per rebalance.
    """
    return [cp.norm1(w - w_prev) <= max_turnover]


def cardinality_relaxation(
    w: cp.Variable,
    min_positions: int = 5,
    max_positions: int = 15,
) -> list[cp.Constraint]:
    """
    Soft cardinality via minimum weight floor on held positions.
    
    True cardinality (integer constraint on # held assets) is combinatorial.
    The convex relaxation: require any non-zero weight to be >= min_weight,
    which implicitly limits the number of active positions.

    This is an approximation — exact cardinality requires MILP.
    """
    # At min_weight=0.01, max 100 positions possible; effectively bounds cardinality
    return [w >= 0]   # already enforced by long_only; placeholder for extension


# ---------------------------------------------------------------------------
# Composite builder
# ---------------------------------------------------------------------------

def standard_constraints(
    w:             cp.Variable,
    tickers:       list[str],
    w_prev:        Optional[np.ndarray] = None,
    include_sector: bool = True,
    max_turnover:  float = 0.30,
) -> list[cp.Constraint]:
    """
    Build the full standard constraint set for any optimizer.

    Combines:
      - Long-only
      - Fully invested
      - Position limits (per-asset min/max)
      - Sector limits   (if include_sector=True)
      - Turnover limit  (if w_prev is not None)
    """
    constraints  = long_only(w)
    constraints += fully_invested(w)
    constraints += position_limits(w)

    if include_sector:
        A = build_sector_matrix(tickers)
        constraints += sector_limits(w, A)

    if w_prev is not None:
        constraints += turnover_limit(w, w_prev, max_turnover)

    return constraints
