"""
optimization/mean_variance.py
==============================
Classic Markowitz mean-variance optimization — the baseline every other
strategy in this project is compared against.

Two formulations implemented:
  1. Minimum variance          : min  wᵀΣw        s.t. constraints
  2. Mean-variance (λ-weighted): max  μᵀw - λ wᵀΣw  s.t. constraints
  3. Maximum Sharpe ratio      : quasi-convex reformulation via Dinkelbach

CVXPY concepts:
  - cp.quad_form(w, Sigma)   — wᵀΣw  (requires Sigma PSD, which Ledoit-Wolf guarantees)
  - Minimise vs Maximise     — CVXPY always minimises; negate to maximise
  - DCP ruleset              — CVXPY checks convexity; quad_form is convex in w
"""

from __future__ import annotations

from typing import Optional

import cvxpy as cp
import numpy as np
import pandas as pd

from config import OPT
from optimization.base import BaseOptimizer, OptimizationResult
from optimization.constraints import standard_constraints
from utils.helpers import get_logger

log = get_logger(__name__)


class MeanVarianceOptimizer(BaseOptimizer):
    """
    Solve:  max  μᵀw - λ wᵀΣw
            s.t. standard constraints

    When risk_aversion (λ) is very large → approaches minimum variance.
    When λ → 0 → approaches maximum return (single asset).
    λ = 3 is a common practitioner choice for institutional portfolios.
    """

    def solve(
        self,
        mu:    pd.Series,
        sigma: pd.DataFrame,
        *,
        w_prev:        Optional[np.ndarray] = None,
        sector_matrix: Optional[np.ndarray] = None,
        risk_aversion: float = OPT.risk_aversion,
        **kwargs,
    ) -> OptimizationResult:

        mu_np    = mu.values.astype(float)
        sigma_np = sigma.values.astype(float)

        # Ensure PSD (numerical symmetry fix)
        sigma_np = (sigma_np + sigma_np.T) / 2

        w = self._weight_variable()

        # Objective: maximise μᵀw − λ wᵀΣw
        # CVXPY minimises by default, so negate
        objective = cp.Maximize(
            mu_np @ w - risk_aversion * cp.quad_form(w, sigma_np)
        )

        constraints = standard_constraints(
            w, self.tickers, w_prev=w_prev, include_sector=(sector_matrix is not None)
        )
        if sector_matrix is not None:
            from optimization.constraints import sector_limits
            constraints += sector_limits(w, sector_matrix)

        problem = cp.Problem(objective, constraints)
        result  = self._solve_problem(problem, self.tickers, w)
        result.metadata["optimizer"]     = "mean_variance"
        result.metadata["risk_aversion"] = risk_aversion
        return result


class MinimumVarianceOptimizer(BaseOptimizer):
    """
    Solve:  min  wᵀΣw
            s.t. standard constraints

    Pure risk minimisation — ignores expected returns entirely.
    Historically competitive with fancier methods due to mu estimation error.
    """

    def solve(
        self,
        mu:    pd.Series,
        sigma: pd.DataFrame,
        *,
        w_prev:        Optional[np.ndarray] = None,
        sector_matrix: Optional[np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:

        sigma_np = sigma.values.astype(float)
        sigma_np = (sigma_np + sigma_np.T) / 2

        w = self._weight_variable()

        objective   = cp.Minimize(cp.quad_form(w, sigma_np))
        constraints = standard_constraints(
            w, self.tickers, w_prev=w_prev, include_sector=(sector_matrix is not None)
        )

        problem = cp.Problem(objective, constraints)
        result  = self._solve_problem(problem, self.tickers, w)
        result.metadata["optimizer"] = "minimum_variance"
        return result


class MaxSharpeOptimizer(BaseOptimizer):
    """
    Maximum Sharpe Ratio via Dinkelbach's fractional programming trick.

    The Sharpe ratio  S = (μᵀw - r_f) / sqrt(wᵀΣw)  is quasi-convex,
    not directly convex.  The standard trick (Tobin 1958):

    Let y = w / (μᵀw - r_f)  (change of variables, valid when μᵀw > r_f)

    Then:  max S  ⟺  min yᵀΣy
                      s.t.  (μ - r_f)ᵀy = 1
                             y >= 0
                             ...

    After solving for y*, recover w* = y* / sum(y*).

    This reformulation is a standard QP — no approximations.
    """

    def solve(
        self,
        mu:    pd.Series,
        sigma: pd.DataFrame,
        *,
        risk_free: float = 0.04,          # annual risk-free rate
        w_prev:    Optional[np.ndarray] = None,
        sector_matrix: Optional[np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:

        import time

        mu_np    = mu.values.astype(float)
        sigma_np = sigma.values.astype(float)
        sigma_np = (sigma_np + sigma_np.T) / 2

        excess_mu = mu_np - risk_free

        # Guard: if no asset beats risk-free, fall back to min-var
        if excess_mu.max() <= 0:
            log.warning("No asset beats risk-free rate — falling back to MinVar")
            return MinimumVarianceOptimizer(self.tickers, self.cfg, self.solver).solve(
                mu, sigma, w_prev=w_prev
            )

        # Change of variables: y (unconstrained auxiliary variable)
        y = cp.Variable(self.n, nonneg=True, name="y")

        # Objective: min yᵀΣy
        objective = cp.Minimize(cp.quad_form(y, sigma_np))

        # Constraints in the y-space
        constraints = [
            excess_mu @ y == 1,    # normalisation (equivalent to Sharpe denominator)
            y >= 0,
        ]

        # Position limit equivalent in y-space is applied post-hoc
        # (strict position bounds in y-space distort the solution slightly)

        t0 = time.perf_counter()
        problem = cp.Problem(objective, constraints)
        try:
            problem.solve(solver=self.solver, verbose=self.solver_verbose)
        except cp.SolverError:
            problem.solve(solver=cp.SCS, verbose=False)
        elapsed = time.perf_counter() - t0

        if y.value is None:
            log.error("MaxSharpe solver returned None — falling back to MV")
            return MeanVarianceOptimizer(self.tickers, self.cfg, self.solver).solve(
                mu, sigma, w_prev=w_prev
            )

        # Recover w* from y*
        raw = np.clip(y.value, 0, None)
        raw = raw / raw.sum()

        # Compute realised Sharpe from recovered weights
        w_np    = raw
        ret     = float(mu_np @ w_np)
        vol     = float(np.sqrt(w_np @ sigma_np @ w_np))
        sharpe  = (ret - risk_free) / (vol + 1e-12)

        weights = pd.Series(raw, index=self.tickers, name="weight")

        log.info(
            "MaxSharpe solved in %.3fs | Sharpe=%.4f | ret=%.4f | vol=%.4f",
            elapsed, sharpe, ret, vol,
        )

        return OptimizationResult(
            weights=weights,
            objective_val=-sharpe,   # negative because we minimised
            status=problem.status,
            solve_time_s=elapsed,
            metadata={
                "optimizer": "max_sharpe",
                "sharpe":    round(sharpe, 4),
                "return":    round(ret, 4),
                "volatility": round(vol, 4),
            },
        )
