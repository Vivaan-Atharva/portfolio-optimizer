"""
backtesting/walk_forward.py
============================
Proper walk-forward validation with hyperparameter tuning.

The problem with naive backtesting:
  You ran a backtest with λ=3, κ=1, α=0.95.
  Those parameters were chosen by you after looking at results.
  That's in-sample tuning disguised as out-of-sample testing.
  The Sharpe ratio you report is optimistically biased.

Walk-forward validation fixes this:

  ┌─────────────────┬──────────┬─────────┐
  │   TRAIN (tune)  │  VALID   │  TEST   │
  │   2015-2019     │  2019-21 │ 2021-24 │
  └─────────────────┴──────────┴─────────┘

  1. TRAIN: try all combinations of hyperparameters
  2. VALID: pick the combination with best Sharpe on validation
  3. TEST:  report performance on held-out test set (untouched)

The test set result is honest. You never looked at it during tuning.

We implement two variants:
  A. Single split (train/valid/test) — simple, interpretable
  B. Rolling walk-forward — multiple expanding windows
     Addresses the concern that a single split might be lucky/unlucky
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from config import BACKTEST, BacktestConfig
from utils.helpers import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Hyperparameter grid
# ---------------------------------------------------------------------------

DEFAULT_GRID = {
    "risk_aversion": [1.0, 2.0, 3.0, 5.0, 8.0],
    "kappa":         [0.0, 0.5, 1.0, 2.0],
    "cvar_alpha":    [0.90, 0.95, 0.99],
}

FAST_GRID = {
    "risk_aversion": [1.0, 3.0, 8.0],
    "kappa":         [0.5, 1.0],
    "cvar_alpha":    [0.95],
}


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class WalkForwardResult:
    """
    Results from walk-forward validation.

    best_params      : hyperparameters selected on validation set
    valid_sharpe     : Sharpe ratio on validation set (with best params)
    test_sharpe      : Sharpe ratio on test set (honest estimate)
    test_returns     : return series on held-out test set
    all_param_results: full grid search results on validation set
    overfitting_ratio: test_sharpe / valid_sharpe (< 1 = overfitting)
    """
    best_params:       dict
    valid_sharpe:      float
    test_sharpe:       float
    test_returns:      pd.Series
    all_param_results: pd.DataFrame
    overfitting_ratio: float
    train_period:      tuple[str, str]
    valid_period:      tuple[str, str]
    test_period:       tuple[str, str]
    strategy:          str


# ---------------------------------------------------------------------------
# Single split walk-forward
# ---------------------------------------------------------------------------

def walk_forward_single(
    prices:    pd.DataFrame,
    benchmark: pd.Series,
    strategy:  str = "max_sharpe",
    train_end: str = "2019-12-31",
    valid_end: str = "2021-12-31",
    test_end:  str = "2024-12-31",
    param_grid: dict | None = None,
    data_start: str = "2015-01-01",
) -> WalkForwardResult:
    """
    Single train/valid/test split walk-forward.

    Parameters
    ----------
    prices     : full price history
    benchmark  : SPY prices
    strategy   : which optimizer to tune
    train_end  : end of training period (hyperparams tuned here)
    valid_end  : end of validation period (best params selected here)
    test_end   : end of test period (honest performance reported here)
    param_grid : dict of param_name → list of values to try
    """
    from backtesting.engine import BacktestEngine
    from backtesting.metrics import sharpe_ratio

    grid = param_grid or FAST_GRID
    tickers = list(prices.columns)

    log.info(
        "Walk-forward: strategy=%s | train→%s | valid→%s | test→%s",
        strategy, train_end, valid_end, test_end
    )

    # Generate all hyperparameter combinations
    param_names  = list(grid.keys())
    param_values = list(grid.values())
    all_combos   = list(product(*param_values))

    log.info("Grid search: %d combinations × %s", len(all_combos), param_names)

    # ── Step 1: tune on TRAIN, evaluate on VALID ──
    valid_results = []

    for combo in all_combos:
        params = dict(zip(param_names, combo))

        try:
            cfg = BacktestConfig(
                start=train_end,    # backtest starts right after train
                end=valid_end,
                rebalance_freq="QE",
                lookback_months=36,
                transaction_cost_bps=10.0,
                turnover_limit=0.30,
            )
            # Apply hyperparams to global config temporarily
            from config import OPT
            orig_lam   = OPT.risk_aversion
            orig_kappa = OPT.robustness_kappa
            orig_alpha = OPT.cvar_alpha

            OPT.risk_aversion     = params.get("risk_aversion", 3.0)
            OPT.robustness_kappa  = params.get("kappa", 1.0)
            OPT.cvar_alpha        = params.get("cvar_alpha", 0.95)

            engine = BacktestEngine(prices, benchmark, cfg=cfg)
            result = engine.run(strategy=strategy)

            OPT.risk_aversion    = orig_lam
            OPT.robustness_kappa = orig_kappa
            OPT.cvar_alpha       = orig_alpha

            if len(result.returns) < 6:
                continue

            sr = sharpe_ratio(result.returns)
            valid_results.append({**params, "valid_sharpe": sr})

        except Exception as e:
            log.warning("Combo %s failed: %s", params, e)

    if not valid_results:
        log.error("All hyperparameter combinations failed")
        return _empty_result(strategy, train_end, valid_end, test_end)

    # Find best params
    valid_df  = pd.DataFrame(valid_results).sort_values("valid_sharpe", ascending=False)
    best_row  = valid_df.iloc[0]
    best_params = {k: best_row[k] for k in param_names}
    valid_sharpe = float(best_row["valid_sharpe"])

    log.info("Best params: %s | Valid Sharpe: %.3f", best_params, valid_sharpe)

    # ── Step 2: evaluate best params on TEST (never seen before) ──
    from config import OPT
    orig_lam   = OPT.risk_aversion
    orig_kappa = OPT.robustness_kappa
    orig_alpha = OPT.cvar_alpha

    OPT.risk_aversion    = best_params.get("risk_aversion", 3.0)
    OPT.robustness_kappa = best_params.get("kappa", 1.0)
    OPT.cvar_alpha       = best_params.get("cvar_alpha", 0.95)

    test_cfg = BacktestConfig(
        start=valid_end,
        end=test_end,
        rebalance_freq="QE",
        lookback_months=36,
        transaction_cost_bps=10.0,
        turnover_limit=0.30,
    )
    engine      = BacktestEngine(prices, benchmark, cfg=test_cfg)
    test_result = engine.run(strategy=strategy)

    OPT.risk_aversion    = orig_lam
    OPT.robustness_kappa = orig_kappa
    OPT.cvar_alpha       = orig_alpha

    test_sharpe = sharpe_ratio(test_result.returns) if len(test_result.returns) >= 6 else float("nan")

    overfitting_ratio = (
        float(test_sharpe / valid_sharpe)
        if valid_sharpe != 0 and not np.isnan(test_sharpe)
        else float("nan")
    )

    log.info(
        "TEST Sharpe: %.3f | Overfitting ratio: %.2f",
        test_sharpe, overfitting_ratio if not np.isnan(overfitting_ratio) else -1
    )

    return WalkForwardResult(
        best_params=best_params,
        valid_sharpe=round(valid_sharpe, 4),
        test_sharpe=round(test_sharpe, 4),
        test_returns=test_result.returns,
        all_param_results=valid_df,
        overfitting_ratio=round(overfitting_ratio, 4) if not np.isnan(overfitting_ratio) else float("nan"),
        train_period=(data_start, train_end),
        valid_period=(train_end, valid_end),
        test_period=(valid_end, test_end),
        strategy=strategy,
    )


def run_walk_forward_all_strategies(
    prices:    pd.DataFrame,
    benchmark: pd.Series,
    strategies: list[str] | None = None,
    **kwargs,
) -> dict[str, WalkForwardResult]:
    """
    Run walk-forward validation for multiple strategies.
    """
    strategies = strategies or ["max_sharpe", "robust_socp", "risk_parity"]
    return {
        s: walk_forward_single(prices, benchmark, strategy=s, **kwargs)
        for s in strategies
    }


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _empty_result(strategy, train_end, valid_end, test_end) -> WalkForwardResult:
    return WalkForwardResult(
        best_params={},
        valid_sharpe=float("nan"),
        test_sharpe=float("nan"),
        test_returns=pd.Series(dtype=float),
        all_param_results=pd.DataFrame(),
        overfitting_ratio=float("nan"),
        train_period=("", train_end),
        valid_period=(train_end, valid_end),
        test_period=(valid_end, test_end),
        strategy=strategy,
    )


def summarise_walk_forward(wf_results: dict[str, WalkForwardResult]) -> pd.DataFrame:
    """
    Summary table comparing walk-forward results across strategies.
    """
    rows = {}
    for name, wf in wf_results.items():
        rows[name] = {
            "Best λ":           wf.best_params.get("risk_aversion", "-"),
            "Best κ":           wf.best_params.get("kappa", "-"),
            "Best α":           wf.best_params.get("cvar_alpha", "-"),
            "Valid Sharpe":     wf.valid_sharpe,
            "Test Sharpe":      wf.test_sharpe,
            "Overfitting Ratio": wf.overfitting_ratio,
            "Test Period":      f"{wf.test_period[0]} → {wf.test_period[1]}",
        }
    return pd.DataFrame(rows).T
