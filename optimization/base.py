"""
optimization/base.py
====================
Abstract base class for every optimizer in this project.

All concrete optimizers inherit from BaseOptimizer and override `solve()`.
The base class owns:
  - The CVXPY weight variable `w`
  - Standard constraints (long-only, fully-invested, position limits)
  - A unified result dataclass
  - Solver configuration (SCS for large SOCP, CLARABEL for LP/QP)

CVXPY concepts used here:
  - cp.Variable(N)       — N-dimensional decision variable (the weights)
  - cp.sum(w) == 1       — equality constraint (budget)
  - w >= 0               — elementwise inequality (no shorts)
  - Problem.solve()      — invokes the backend solver
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import cvxpy as cp
import numpy as np
import pandas as pd

from config import OPT, OptimizationConfig
from utils.helpers import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class OptimizationResult:
    """
    Unified output from every optimizer.

    weights       : pd.Series  ticker → allocation (sums to 1)
    objective_val : float      optimal objective value (sign depends on optimizer)
    status        : str        CVXPY solver status ("optimal", "infeasible", ...)
    solve_time_s  : float      wall-clock seconds
    metadata      : dict       optimizer-specific extras (e.g. CVaR value, regime)
    """
    weights:       pd.Series
    objective_val: float
    status:        str
    solve_time_s:  float = 0.0
    metadata:      dict  = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return self.status in ("optimal", "optimal_inaccurate")

    def __repr__(self) -> str:
        w = self.weights
        top3 = w.nlargest(3)
        return (
            f"OptimizationResult(status={self.status}, "
            f"obj={self.objective_val:.6f}, "
            f"top3={top3.to_dict()})"
        )


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseOptimizer(ABC):
    """
    All portfolio optimizers share this interface.

    Subclasses must implement:
        solve(mu, sigma, **kwargs) -> OptimizationResult

    They may optionally override:
        _extra_constraints(w, **kwargs) -> list[cp.Constraint]
    """

    def __init__(
        self,
        tickers:       list[str],
        cfg:           OptimizationConfig = OPT,
        solver:        str = cp.CLARABEL,   # default: interior-point QP/SOCP
        solver_verbose: bool = False,
    ):
        self.tickers        = tickers
        self.n              = len(tickers)
        self.cfg            = cfg
        self.solver         = solver
        self.solver_verbose = solver_verbose

    # ------------------------------------------------------------------
    # Shared CVXPY setup
    # ------------------------------------------------------------------

    def _weight_variable(self) -> cp.Variable:
        """
        Create the N-dimensional weight variable.

        CVXPY variables are symbolic — no values yet.  The solver fills them
        in when Problem.solve() is called.
        """
        return cp.Variable(self.n, name="w")

    def _base_constraints(
        self,
        w: cp.Variable,
        w_prev: Optional[np.ndarray] = None,
        sector_matrix: Optional[np.ndarray] = None,
    ) -> list[cp.Constraint]:
        """
        Constraints that apply to EVERY optimizer:

        1. Budget:         sum(w) == 1
        2. Long-only:      w >= min_weight  (default 0)
        3. Position cap:   w <= max_weight  (default 0.25)
        4. Turnover:       ||w - w_prev||₁ <= turnover_limit  (if w_prev given)
        5. Sector cap:     A w <= max_sector  (if sector_matrix given)

        The turnover constraint is the L1 norm of weight changes.  This is
        not directly convex in w (it involves |·|), but CVXPY handles it
        via its disciplined convex programming (DCP) ruleset using the
        cp.norm1() atom.
        """
        constraints: list[cp.Constraint] = [
            cp.sum(w) == 1,                         # fully invested
            w >= self.cfg.min_weight,               # no shorts
            w <= self.cfg.max_weight,               # concentration cap
        ]

        if w_prev is not None:
            # L1 turnover:  sum of absolute weight changes ≤ τ
            constraints.append(cp.norm1(w - w_prev) <= self.cfg.max_weight * 2)

        if sector_matrix is not None:
            # sector_matrix: K × N binary matrix.  Row k sums weights in sector k.
            # Each sector sum ≤ max_sector_weight
            constraints.append(
                sector_matrix @ w <= self.cfg.max_sector_weight
            )

        return constraints

    def _solve_problem(
        self,
        problem:  cp.Problem,
        tickers:  list[str],
        w_var:    cp.Variable,
    ) -> OptimizationResult:
        """
        Solve the CVXPY problem and package the result.

        Handles:
          - Solver warm-starting (CLARABEL) for speed
          - Fallback to SCS if primary solver fails
          - Numerical cleanup (clip tiny negatives, renormalise)
        """
        import time

        t0 = time.perf_counter()

        try:
            problem.solve(solver=self.solver, verbose=self.solver_verbose)
        except cp.SolverError:
            log.warning("Primary solver %s failed — retrying with SCS", self.solver)
            problem.solve(solver=cp.SCS, verbose=False)

        elapsed = time.perf_counter() - t0

        if w_var.value is None:
            log.error("Solver returned None — problem infeasible or unbounded")
            # Fall back to equal weights
            weights = pd.Series(
                np.ones(self.n) / self.n, index=tickers, name="weight"
            )
            return OptimizationResult(
                weights=weights,
                objective_val=float("nan"),
                status=problem.status or "failed",
                solve_time_s=elapsed,
                metadata={"fallback": "equal_weight"},
            )

        # Clip tiny numerical artifacts (e.g. w = -1e-9) and renormalise
        raw = np.clip(w_var.value, 0, None)
        raw = raw / raw.sum()

        weights = pd.Series(raw, index=tickers, name="weight")

        log.info(
            "%s solved in %.3fs | status=%s | obj=%.6f",
            self.__class__.__name__,
            elapsed,
            problem.status,
            float(problem.value) if problem.value is not None else float("nan"),
        )

        return OptimizationResult(
            weights=weights,
            objective_val=float(problem.value) if problem.value is not None else float("nan"),
            status=problem.status,
            solve_time_s=elapsed,
        )

    # ------------------------------------------------------------------
    # Interface to implement
    # ------------------------------------------------------------------

    @abstractmethod
    def solve(
        self,
        mu:    pd.Series,
        sigma: pd.DataFrame,
        *,
        w_prev:        Optional[np.ndarray] = None,
        sector_matrix: Optional[np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:
        """
        Set up and solve the CVXPY optimization problem.

        Parameters
        ----------
        mu            : N expected annual returns
        sigma         : N × N annual covariance matrix (PSD, Ledoit-Wolf)
        w_prev        : N previous weights (for turnover constraint)
        sector_matrix : K × N binary sector membership matrix
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(n={self.n}, solver={self.solver})"
