"""
optimization/regime_switcher.py
================================
Maps the current market regime → the most appropriate optimizer.

Regime → Strategy rationale:
  Bull   → Mean-Variance / Max-Sharpe
            In calm trending markets, return estimates are more reliable
            and the classic Sharpe-maximising approach works well.

  Bear   → CVaR + Robust SOCP
            In falling markets, tail risk matters most.  CVaR penalises
            left-tail losses explicitly.  The robust SOCP guards against
            the regime-flip uncertainty in return estimates.

  Crisis → Risk Parity + Factor-constrained
            In crisis, correlations spike toward 1 and factor exposures
            dominate.  Risk parity ensures no single asset blows up the
            portfolio.  Factor constraints limit market-beta loading.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from config import OPT
from optimization.base import BaseOptimizer, OptimizationResult
from optimization.mean_variance import MeanVarianceOptimizer, MaxSharpeOptimizer
from optimization.cvar_optimizer import CVaROptimizer, RobustSOCPOptimizer
from optimization.risk_parity import RiskParityOptimizer
from optimization.factor_model import FactorModelOptimizer
from utils.helpers import get_logger

log = get_logger(__name__)

REGIME_STRATEGIES: dict[str, str] = {
    "Bull":   "max_sharpe",
    "Bear":   "robust_socp",
    "Crisis": "risk_parity",
}


class RegimeSwitcher:
    """
    Wraps all optimizers and dispatches to the right one based on regime.

    Usage:
        switcher = RegimeSwitcher(tickers)
        result   = switcher.solve(regime="Bull", mu=mu, sigma=sigma, ...)
    """

    def __init__(
        self,
        tickers: list[str],
        strategy_map: dict[str, str] = REGIME_STRATEGIES,
    ):
        self.tickers      = tickers
        self.strategy_map = strategy_map

        # Instantiate all optimizers once — avoids re-building CVXPY problems
        self._optimizers: dict[str, BaseOptimizer] = {
            "mean_variance": MeanVarianceOptimizer(tickers),
            "max_sharpe":    MaxSharpeOptimizer(tickers),
            "robust_socp":   RobustSOCPOptimizer(tickers),
            "cvar":          CVaROptimizer(tickers),
            "risk_parity":   RiskParityOptimizer(tickers),
            "factor_model":  FactorModelOptimizer(tickers),
        }

    def solve(
        self,
        regime: str,
        mu:     pd.Series,
        sigma:  pd.DataFrame,
        *,
        scenarios:     Optional[pd.DataFrame] = None,
        factor_betas:  Optional[pd.DataFrame] = None,
        factor_returns: Optional[pd.DataFrame] = None,
        w_prev:        Optional[np.ndarray] = None,
        sector_matrix: Optional[np.ndarray] = None,
        override_strategy: Optional[str] = None,
    ) -> OptimizationResult:
        """
        Solve the portfolio optimization for the given regime.

        Parameters
        ----------
        regime   : "Bull" | "Bear" | "Crisis"
        override_strategy : if set, ignores regime and uses this strategy directly
        """
        strategy = override_strategy or self.strategy_map.get(regime, "mean_variance")
        optimizer = self._optimizers[strategy]

        log.info("Regime=%s → Strategy=%s", regime, strategy)

        kwargs: dict = {
            "mu":            mu,
            "sigma":         sigma,
            "w_prev":        w_prev,
            "sector_matrix": sector_matrix,
        }

        # Strategy-specific extra arguments
        if strategy == "cvar":
            if scenarios is None:
                log.warning("CVaR requires scenarios — falling back to robust_socp")
                strategy  = "robust_socp"
                optimizer = self._optimizers[strategy]
            else:
                kwargs["scenarios"] = scenarios

        elif strategy == "robust_socp":
            pass   # no extra kwargs needed

        elif strategy in ("factor_model",):
            if factor_betas is None or factor_returns is None:
                log.warning("Factor model requires betas/returns — falling back to mean_variance")
                strategy  = "mean_variance"
                optimizer = self._optimizers[strategy]
            else:
                kwargs["factor_betas"]   = factor_betas
                kwargs["factor_returns"] = factor_returns

        result = optimizer.solve(**kwargs)
        result.metadata["regime"]   = regime
        result.metadata["strategy"] = strategy
        return result

    def solve_all(
        self,
        mu:            pd.Series,
        sigma:         pd.DataFrame,
        scenarios:     Optional[pd.DataFrame] = None,
        factor_betas:  Optional[pd.DataFrame] = None,
        factor_returns: Optional[pd.DataFrame] = None,
        w_prev:        Optional[np.ndarray] = None,
    ) -> dict[str, OptimizationResult]:
        """
        Run ALL strategies on the same inputs.
        Used by the dashboard to compare strategies side-by-side.
        """
        results = {}
        for strategy_name, optimizer in self._optimizers.items():
            extra: dict = {}
            try:
                if strategy_name == "cvar":
                    if scenarios is None:
                        continue
                    extra["scenarios"] = scenarios
                elif strategy_name in ("factor_model",):
                    if factor_betas is None or factor_returns is None:
                        continue
                    extra["factor_betas"]   = factor_betas
                    extra["factor_returns"] = factor_returns

                results[strategy_name] = optimizer.solve(
                    mu=mu, sigma=sigma, w_prev=w_prev, **extra
                )
            except Exception as e:
                log.error("Strategy %s failed: %s", strategy_name, e)

        return results
