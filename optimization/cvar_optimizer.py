"""
optimization/cvar_optimizer.py
===============================
Two advanced optimizers built on CVXPY:

1. CVaR Minimizer (Conditional Value at Risk / Expected Shortfall)
   ---------------------------------------------------------------
   CVaR at confidence level α is the *expected loss* in the worst (1-α)%
   of scenarios.  It is a coherent risk measure (Artzner et al. 1999),
   unlike variance, which penalises upside equally with downside.

   Rockafellar-Uryasev (2000) reformulation as a LINEAR PROGRAM:
   
   CVaR_α(w) = min_{z}  z + (1/(1-α)T) Σ_t max(-rᵀ_t w - z, 0)
   
   Introducing auxiliary variables u_t = max(-rᵀ_t w - z, 0):
   
   min_{w, z, u}  z + (1/(1-α)T) Σ_t u_t
   s.t.  u_t >= 0
         u_t >= -rᵀ_t w - z      ← linearises the max()
         standard portfolio constraints

   This turns a non-smooth risk minimisation into a clean LP / QP.

2. Robust SOCP Optimizer (Worst-Case Expected Return)
   ---------------------------------------------------
   Return estimates μ̂ are uncertain.  Instead of plugging in a point
   estimate, we model uncertainty as an *ellipsoidal set*:
   
       U = { μ : ||Ω^(1/2)(μ - μ̂)||₂ ≤ κ }
   
   where Ω is the estimation covariance of μ̂ (often diag(σ²_i / T))
   and κ controls the size of the uncertainty set.

   The robust counterpart (maximise worst-case return):
   
   max_{w}  min_{μ ∈ U} μᵀw - λ wᵀΣw
   = max_{w}  μ̂ᵀw - κ ||Ω^(1/2) w||₂ - λ wᵀΣw
   
   The term ||Ω^(1/2) w||₂ is a second-order cone constraint (SOCP),
   which CVXPY handles natively with cp.norm2().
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


# ---------------------------------------------------------------------------
# 1. CVaR Minimizer
# ---------------------------------------------------------------------------

class CVaROptimizer(BaseOptimizer):
    """
    Minimise CVaR (Expected Shortfall) at confidence level α.

    Uses the Rockafellar-Uryasev LP reformulation.
    Requires a scenario matrix R of shape (T, N) — historical return realisations.
    """

    def solve(
        self,
        mu:    pd.Series,          # used only for metadata, not in objective
        sigma: pd.DataFrame,       # used only for metadata
        *,
        scenarios:     pd.DataFrame,         # T × N historical returns
        alpha:         float = OPT.cvar_alpha,  # e.g. 0.95
        w_prev:        Optional[np.ndarray] = None,
        sector_matrix: Optional[np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:
        """
        Parameters
        ----------
        scenarios : T × N DataFrame of historical return realisations.
                    Each row is one scenario (one period of observed returns).
        alpha     : CVaR confidence level.  0.95 means: minimise the expected
                    loss in the worst 5% of historical scenarios.
        """
        R  = scenarios.values.astype(float)   # (T, N)
        T, N = R.shape

        if N != self.n:
            raise ValueError(f"Scenario columns ({N}) ≠ optimizer assets ({self.n})")

        # --- Decision variables ---
        w = self._weight_variable()                      # N portfolio weights
        z = cp.Variable(name="z")                        # VaR threshold (value-at-risk)
        u = cp.Variable(T, nonneg=True, name="u")        # exceedance variables

        # --- Objective: min CVaR via Rockafellar-Uryasev ---
        # Portfolio loss in scenario t = -R[t] @ w  (negative return = loss)
        # CVaR = z + (1 / ((1-α) * T)) * sum(u_t)
        cvar = z + (1.0 / ((1 - alpha) * T)) * cp.sum(u)
        objective = cp.Minimize(cvar)

        # --- Constraints ---
        # Linearisation of max(-R[t] @ w - z, 0):
        # u_t >= 0  (already via nonneg=True)
        # u_t >= -R[t] @ w - z  for all t
        scenario_constraints = [u >= -R @ w - z]

        portfolio_constraints = standard_constraints(
            w, self.tickers, w_prev=w_prev,
            include_sector=(sector_matrix is not None),
        )

        all_constraints = scenario_constraints + portfolio_constraints

        problem = cp.Problem(objective, all_constraints)
        result  = self._solve_problem(problem, self.tickers, w)

        # Compute realised CVaR for metadata
        if result.is_valid:
            w_np   = result.weights.values
            losses = -(R @ w_np)
            var_95 = np.percentile(losses, alpha * 100)
            tail   = losses[losses >= var_95]
            cvar_r = float(tail.mean()) if len(tail) > 0 else float("nan")
        else:
            cvar_r = float("nan")

        result.metadata.update({
            "optimizer": "cvar",
            "alpha":     alpha,
            "cvar":      round(cvar_r, 6),
        })
        return result


# ---------------------------------------------------------------------------
# 2. Robust SOCP Optimizer
# ---------------------------------------------------------------------------

class RobustSOCPOptimizer(BaseOptimizer):
    """
    Robust mean-variance optimisation under ellipsoidal uncertainty in μ.

    Solves:
        max_{w}  μ̂ᵀw - κ ||Ω^(1/2) w||₂ - λ wᵀΣw
        s.t.     standard constraints

    The SOCP term  κ ||Ω^(1/2) w||₂  penalises portfolios that concentrate
    weight on assets with high estimation uncertainty.  It shrinks
    allocations toward more diversified positions — a convex, tractable
    alternative to Monte Carlo sensitivity analysis.
    """

    def solve(
        self,
        mu:    pd.Series,
        sigma: pd.DataFrame,
        *,
        kappa:         float = OPT.robustness_kappa,
        risk_aversion: float = OPT.risk_aversion,
        w_prev:        Optional[np.ndarray] = None,
        sector_matrix: Optional[np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:
        """
        Parameters
        ----------
        kappa : uncertainty radius.
                kappa=0    → reduces to standard mean-variance (no robustness)
                kappa=1    → ≈ 1 standard deviation of estimation uncertainty
                kappa=2+   → very conservative, closer to minimum variance
        """
        mu_np    = mu.values.astype(float)
        sigma_np = sigma.values.astype(float)
        sigma_np = (sigma_np + sigma_np.T) / 2

        # Ω: estimation covariance of μ̂.
        # Under standard assumptions: Var(μ̂_i) ≈ σ²_i / T
        # We use the diagonal of Sigma as a proxy (σ²_i per asset)
        T_eff = 36    # approximate estimation window (months)
        omega_diag = np.diag(sigma_np) / T_eff    # (N,)

        # Ω^(1/2) — square root of diagonal matrix = sqrt of each element
        omega_sqrt_diag = np.sqrt(omega_diag)   # (N,)
        # As a matrix: Omega_sqrt = diag(omega_sqrt_diag)
        Omega_sqrt = np.diag(omega_sqrt_diag)   # (N, N)

        w = self._weight_variable()

        # Worst-case return adjustment: κ ||Ω^(1/2) w||₂
        # cp.norm2(Omega_sqrt @ w) is a second-order cone expression — convex in w
        socp_penalty = kappa * cp.norm2(Omega_sqrt @ w)

        # Objective: max  μ̂ᵀw - κ||Ω^½w||₂ - λ wᵀΣw
        # (negate to minimise)
        objective = cp.Maximize(
            mu_np @ w - socp_penalty - risk_aversion * cp.quad_form(w, sigma_np)
        )

        constraints = standard_constraints(
            w, self.tickers, w_prev=w_prev,
            include_sector=(sector_matrix is not None),
        )

        problem = cp.Problem(objective, constraints)
        result  = self._solve_problem(problem, self.tickers, w)

        if result.is_valid:
            w_np = result.weights.values
            worst_case_ret = float(mu_np @ w_np) - kappa * float(
                np.sqrt(w_np @ (Omega_sqrt @ Omega_sqrt) @ w_np)
            )
        else:
            worst_case_ret = float("nan")

        result.metadata.update({
            "optimizer":       "robust_socp",
            "kappa":           kappa,
            "risk_aversion":   risk_aversion,
            "worst_case_return": round(worst_case_ret, 6),
        })
        return result
