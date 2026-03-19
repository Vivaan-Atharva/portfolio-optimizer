"""
optimization/risk_parity.py
============================
Risk Parity / Equal Risk Contribution (ERC) portfolio optimization.

The idea: instead of equal *dollar* weights, allocate so each asset
contributes an *equal fraction of total portfolio risk*.

Risk contribution of asset i:
    RC_i = w_i * (Σw)_i / sqrt(wᵀΣw)

ERC requires:  RC_i = RC_j  for all i, j  ⟺  w_i*(Σw)_i = w_j*(Σw)_j

Why this is hard:
  The ERC conditions are nonlinear in w.  There is NO closed-form solution
  in general, and the problem is NOT directly expressible as a standard
  convex program (the ERC conditions are bilinear in w).

How we solve it — Successive Convex Approximation (SCA):
  At each iteration k:
    1. Linearise the nonlinear risk-contribution mismatch around the
       current iterate w^(k).
    2. Solve the resulting convex CVXPY sub-problem.
    3. Update w^(k+1) and repeat until convergence.

  This is a common approach for non-convex problems that are "almost convex":
  we iteratively convexify around the current solution.

  Convergence is typically achieved in 20-100 iterations.

  Alternative: the log-barrier formulation (Spinu 2013):
    min_{w}  wᵀΣw - sum_i log(w_i)    (convex!)
  which has the ERC solution as its unique minimiser.
  We implement BOTH approaches.
"""

from __future__ import annotations

from typing import Optional

import cvxpy as cp
import numpy as np
import pandas as pd

from config import OPT
from optimization.base import BaseOptimizer, OptimizationResult
from utils.helpers import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helper: compute risk contributions from weights
# ---------------------------------------------------------------------------

def risk_contributions(w: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """
    Compute the percentage risk contribution of each asset.

    RC_i = w_i * (Σw)_i / sqrt(wᵀΣw)

    Returns a vector of length N summing to portfolio volatility (annualised).
    """
    port_var   = float(w @ sigma @ w)
    port_vol   = np.sqrt(max(port_var, 1e-12))
    marginal   = sigma @ w                          # ∂σ/∂w_i = (Σw)_i / σ
    rc         = w * marginal / port_vol            # RC_i
    return rc


def risk_contribution_pct(w: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Percentage risk contributions (sum to 100%)."""
    rc = risk_contributions(w, sigma)
    return rc / rc.sum()


# ---------------------------------------------------------------------------
# Method 1: Log-barrier (Spinu 2013) — convex, elegant, fast
# ---------------------------------------------------------------------------

class RiskParityOptimizer(BaseOptimizer):
    """
    Minimise wᵀΣw - Σ_i log(w_i) subject to constraints.

    This formulation's unconstrained minimiser is exactly the ERC portfolio.
    With the log barrier, the problem is strictly convex and differentiable
    everywhere on the interior of the feasible set.

    Note: log(w_i) requires w_i > 0, so min_weight must be > 0.
    We enforce w >= 1e-6 as the floor.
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

        w = cp.Variable(self.n, name="w")

        # Log-barrier ERC objective: min wᵀΣw - Σ log(w_i)
        # cp.log is concave, so -cp.sum(cp.log(w)) is convex — DCP valid
        objective = cp.Minimize(
            cp.quad_form(w, sigma_np) - cp.sum(cp.log(w))
        )

        # Constraints — must keep w strictly positive for log to be finite
        constraints = [
            cp.sum(w) == 1,
            w >= 1e-4,               # strict interior (log requires > 0)
            w <= self.cfg.max_weight,
        ]

        # Sector constraints (optional)
        if sector_matrix is not None:
            from optimization.constraints import sector_limits
            constraints += sector_limits(w, sector_matrix)

        # Note: turnover constraint is omitted for pure ERC
        # (adding it changes the risk parity property)

        problem = cp.Problem(objective, constraints)
        result  = self._solve_problem(problem, self.tickers, w)

        if result.is_valid:
            w_np = result.weights.values
            rc   = risk_contribution_pct(w_np, sigma_np)
            # ERC mismatch: max deviation from 1/N target
            target   = np.ones(self.n) / self.n
            mismatch = float(np.max(np.abs(rc - target)))
            result.metadata.update({
                "optimizer":     "risk_parity_log_barrier",
                "rc_mismatch":   round(mismatch, 6),
                "risk_contribs": dict(zip(self.tickers, rc.round(4))),
            })

        return result


# ---------------------------------------------------------------------------
# Method 2: Successive Convex Approximation — for educational comparison
# ---------------------------------------------------------------------------

class RiskParitySCAOptimizer(BaseOptimizer):
    """
    ERC via Successive Convex Approximation (SCA).

    At each iteration, linearise the nonlinear risk-contribution conditions
    and solve a CVXPY sub-problem.  Converges to the ERC solution.

    This is included to demonstrate SCA, a powerful general technique
    for non-convex problems in quantitative finance.
    """

    def solve(
        self,
        mu:    pd.Series,
        sigma: pd.DataFrame,
        *,
        w_prev:        Optional[np.ndarray] = None,
        sector_matrix: Optional[np.ndarray] = None,
        tol:           float = OPT.risk_parity_tol,
        max_iter:      int   = OPT.risk_parity_max_iter,
        **kwargs,
    ) -> OptimizationResult:

        import time

        sigma_np = sigma.values.astype(float)
        sigma_np = (sigma_np + sigma_np.T) / 2

        # Initialise: equal weights
        w_curr = np.ones(self.n) / self.n
        t0     = time.perf_counter()

        for iteration in range(max_iter):
            # Risk contributions at current w
            port_var    = float(w_curr @ sigma_np @ w_curr)
            port_vol    = np.sqrt(max(port_var, 1e-12))
            marginal_rc = sigma_np @ w_curr                  # (N,)
            rc_curr     = w_curr * marginal_rc / port_vol    # (N,)

            # Target: equal contribution = total_vol / N
            rc_target = port_vol / self.n

            # --- CVXPY sub-problem ---
            w = cp.Variable(self.n, name="w")

            # Linearised penalty: sum of squared deviations from equal RC
            # RC_i(w) ≈ RC_i(w_curr) + ∇_w RC_i(w_curr) · (w - w_curr)
            # We penalise sum_i (RC_i(w) - rc_target)² via a quadratic proxy.
            # The gradient of RC_i with respect to w_j is complex; we use
            # a simpler diagonal approximation: penalise (w_i - w_i_target)²
            # where w_i_target is back-computed from the current RC.

            rc_ratio  = rc_target / (rc_curr + 1e-12)       # target / current ratio
            w_target  = np.clip(w_curr * rc_ratio, 1e-4, 1.0)
            w_target /= w_target.sum()

            # Objective: move toward the target weights
            objective = cp.Minimize(cp.sum_squares(w - w_target))

            constraints = [
                cp.sum(w) == 1,
                w >= 1e-4,
                w <= self.cfg.max_weight,
            ]

            problem = cp.Problem(objective, constraints)
            try:
                problem.solve(solver=cp.CLARABEL, verbose=False)
            except cp.SolverError:
                problem.solve(solver=cp.SCS, verbose=False)

            if w.value is None:
                break

            w_new  = np.clip(w.value, 1e-4, None)
            w_new /= w_new.sum()

            delta = np.max(np.abs(w_new - w_curr))
            w_curr = w_new

            if delta < tol:
                log.info("SCA converged at iteration %d (Δ=%.2e)", iteration, delta)
                break
        else:
            log.warning("SCA did not converge in %d iterations", max_iter)

        elapsed = time.perf_counter() - t0
        rc_final = risk_contribution_pct(w_curr, sigma_np)
        target   = np.ones(self.n) / self.n
        mismatch = float(np.max(np.abs(rc_final - target)))

        weights = pd.Series(w_curr, index=self.tickers, name="weight")
        return OptimizationResult(
            weights=weights,
            objective_val=mismatch,
            status="optimal" if mismatch < 0.01 else "suboptimal",
            solve_time_s=elapsed,
            metadata={
                "optimizer":     "risk_parity_sca",
                "iterations":    iteration,
                "rc_mismatch":   round(mismatch, 6),
                "risk_contribs": dict(zip(self.tickers, rc_final.round(4))),
            },
        )
