"""
optimization/factor_model.py
=============================
Factor-model based portfolio optimization.

Why factor models?
  Modern portfolio theory says risk comes from factor exposures, not individual
  assets.  A portfolio loaded heavily on the "market" factor has the same
  risk profile as owning the index — and gets no diversification benefit.

  By explicitly controlling factor exposures, we can:
  1. Build portfolios with specific factor tilts (e.g. value or momentum)
  2. Neutralise unwanted systematic risks (market-neutral)
  3. Decompose risk into systematic vs idiosyncratic components

The optimizer here:
  - Uses the proxy Fama-French factors (Mkt, SMB, HML) from processor.py
  - Constrains net factor exposure: |Bᵀw|_∞ ≤ factor_limit
  - Optimises mean-variance in the *residual* (idiosyncratic) space

Factor risk decomposition (Barra-style):
  Σ = B F Bᵀ + D
  where B = (N × K) factor loading matrix
        F = (K × K) factor return covariance
        D = diagonal matrix of idiosyncratic variances

  Total portfolio variance = wᵀΣw = wᵀBFBᵀw + wᵀDw
                                   = systematic risk + specific risk

Constraints:
  |Bᵀw|_∞ ≤ κ   (limit maximum factor exposure)
  Equivalent to:  -κ ≤ (Bᵀw)_k ≤ κ  for each factor k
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
# Factor covariance decomposition
# ---------------------------------------------------------------------------

def decompose_covariance(
    sigma:        pd.DataFrame,
    factor_betas: pd.DataFrame,
    factor_returns: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """
    Barra-style factor decomposition of the covariance matrix.

    Returns
    -------
    dict with:
      "B"    : (N, K) factor loading matrix
      "F"    : (K, K) factor return covariance
      "D"    : (N, N) diagonal specific risk matrix
      "sigma_systematic": wᵀ B F Bᵀ w component
      "sigma_specific"  : wᵀ D w component
    """
    N = len(sigma)
    B = factor_betas.values        # (N, K)
    F = np.cov(factor_returns.values, rowvar=False)   # (K, K)

    # Systematic covariance: B F Bᵀ
    sigma_systematic = B @ F @ B.T    # (N, N)

    # Specific (idiosyncratic) covariance: residuals
    # D = Sigma - B F Bᵀ, kept diagonal only
    residual = sigma.values - sigma_systematic
    specific_variances = np.diag(residual)
    specific_variances = np.maximum(specific_variances, 1e-8)  # floor at zero
    D = np.diag(specific_variances)

    log.info(
        "Factor decomposition: systematic = %.1f%%, specific = %.1f%%",
        np.trace(sigma_systematic) / np.trace(sigma.values) * 100,
        np.trace(D) / np.trace(sigma.values) * 100,
    )

    return {"B": B, "F": F, "D": D, "sigma_systematic": sigma_systematic}


# ---------------------------------------------------------------------------
# Factor-constrained optimizer
# ---------------------------------------------------------------------------

class FactorModelOptimizer(BaseOptimizer):
    """
    Mean-variance optimization with explicit factor exposure constraints.

    Solve:
        max  μᵀw - λ wᵀΣw
        s.t. -κ ≤ (Bᵀw)_k ≤ κ   for each factor k   [factor limit]
             standard portfolio constraints
    """

    def solve(
        self,
        mu:    pd.Series,
        sigma: pd.DataFrame,
        *,
        factor_betas:    pd.DataFrame,         # N × K loadings
        factor_returns:  pd.DataFrame,         # T × K factor returns
        risk_aversion:   float = OPT.risk_aversion,
        factor_limit:    float = OPT.factor_exposure_limit,
        w_prev:          Optional[np.ndarray] = None,
        sector_matrix:   Optional[np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:
        """
        Parameters
        ----------
        factor_betas   : N × K DataFrame.  index = tickers, columns = factors.
                         Rows that don't align with self.tickers are filtered.
        factor_returns : T × K DataFrame of factor return realisations.
        factor_limit   : max absolute net factor exposure per factor.
                         κ=0.30 means no factor can have >30% net weight.
        """
        mu_np    = mu.values.astype(float)
        sigma_np = sigma.values.astype(float)
        sigma_np = (sigma_np + sigma_np.T) / 2

        # Align factor betas to optimizer's ticker order
        aligned_betas = factor_betas.reindex(self.tickers).fillna(0.0)
        B = aligned_betas.values.astype(float)   # (N, K)

        w = self._weight_variable()

        # Objective: max μᵀw - λ wᵀΣw
        objective = cp.Maximize(
            mu_np @ w - risk_aversion * cp.quad_form(w, sigma_np)
        )

        # Factor exposure constraints:  -κ ≤ Bᵀw ≤ κ  (elementwise)
        # Bᵀ is (K, N), so Bᵀw is (K,) — one exposure per factor
        B_T = B.T   # (K, N)
        factor_constraints = [
            B_T @ w <=  factor_limit,
            B_T @ w >= -factor_limit,
        ]

        portfolio_constraints = standard_constraints(
            w, self.tickers, w_prev=w_prev,
            include_sector=(sector_matrix is not None),
        )

        all_constraints = factor_constraints + portfolio_constraints

        problem = cp.Problem(objective, all_constraints)
        result  = self._solve_problem(problem, self.tickers, w)

        if result.is_valid:
            w_np = result.weights.values
            exposures = dict(zip(aligned_betas.columns, (B.T @ w_np).round(4)))
            # Risk decomposition
            decomp = decompose_covariance(sigma, aligned_betas, factor_returns)
            systematic_risk = float(w_np @ decomp["sigma_systematic"] @ w_np)
            total_risk      = float(w_np @ sigma_np @ w_np)
            result.metadata.update({
                "optimizer":         "factor_model",
                "factor_exposures":  exposures,
                "systematic_risk_pct": round(systematic_risk / (total_risk + 1e-12) * 100, 2),
                "factor_limit":      factor_limit,
            })

        return result


# ---------------------------------------------------------------------------
# Factor-neutral (market-neutral) variant
# ---------------------------------------------------------------------------

class MarketNeutralOptimizer(BaseOptimizer):
    """
    Market-neutral: constrain market-factor exposure to near zero.

    Betas to the market factor sum to ≈ 0:  β_mkt ᵀ w ≈ 0

    This builds a long-only portfolio with minimal market beta.
    In practice, with long-only constraints, full market neutrality requires
    short positions — we relax to a soft constraint here.
    """

    def solve(
        self,
        mu:    pd.Series,
        sigma: pd.DataFrame,
        *,
        factor_betas:  pd.DataFrame,
        factor_returns: pd.DataFrame,
        market_factor:  str = "Mkt",
        beta_target:    float = 0.0,
        beta_tolerance: float = 0.15,      # allow ±15% market beta
        risk_aversion:  float = OPT.risk_aversion,
        w_prev:         Optional[np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:

        mu_np    = mu.values.astype(float)
        sigma_np = sigma.values.astype(float)
        sigma_np = (sigma_np + sigma_np.T) / 2

        aligned_betas = factor_betas.reindex(self.tickers).fillna(0.0)

        if market_factor not in aligned_betas.columns:
            log.warning("Market factor '%s' not found — skipping market neutrality", market_factor)
            market_betas = np.zeros(self.n)
        else:
            market_betas = aligned_betas[market_factor].values.astype(float)

        w = self._weight_variable()

        objective = cp.Maximize(
            mu_np @ w - risk_aversion * cp.quad_form(w, sigma_np)
        )

        # Market-neutral constraint: |βᵀw - β_target| ≤ tolerance
        portfolio_beta = market_betas @ w
        constraints = standard_constraints(w, self.tickers, w_prev=w_prev)
        constraints += [
            portfolio_beta <= beta_target + beta_tolerance,
            portfolio_beta >= beta_target - beta_tolerance,
        ]

        problem = cp.Problem(objective, constraints)
        result  = self._solve_problem(problem, self.tickers, w)

        if result.is_valid:
            w_np          = result.weights.values
            realised_beta = float(market_betas @ w_np)
            result.metadata.update({
                "optimizer":       "market_neutral",
                "portfolio_beta":  round(realised_beta, 4),
                "beta_target":     beta_target,
                "beta_tolerance":  beta_tolerance,
            })

        return result
