"""
backtesting/engine.py
======================
Rolling-window portfolio backtest engine.

Architecture:
  At each rebalance date t:
    1. Slice a lookback_months window of historical data
    2. Estimate μ, Σ from that window (via processor.py)
    3. Detect regime (via regime_detector.py)
    4. Solve the appropriate optimization problem
    5. Apply transaction costs (proportional to turnover)
    6. Record weights and realised returns

Output: BacktestResult containing weight history, return series, and metadata.

Why rolling (not expanding) window?
  Expanding windows weight old data equally with recent data.
  A 36-month rolling window better captures current regime statistics
  — 2008 data shouldn't dominate a 2024 covariance estimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import BACKTEST, BacktestConfig, OPT, TICKERS
from data.processor import prepare_inputs
from data.regime_detector import RegimeDetector, build_regime_features
from optimization.constraints import build_sector_matrix
from optimization.regime_switcher import RegimeSwitcher
from utils.helpers import get_logger, rolling_windows

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    """
    Full backtest output for one strategy.

    Attributes
    ----------
    returns          : monthly portfolio returns  (pd.Series)
    weights          : weight at each rebalance   (pd.DataFrame, dates × tickers)
    regimes          : detected regime per period (pd.Series)
    turnover         : one-way turnover per period (pd.Series)
    strategy_meta    : list of OptimizationResult.metadata dicts
    """
    returns:       pd.Series
    weights:       pd.DataFrame
    regimes:       pd.Series
    turnover:      pd.Series
    strategy_meta: list[dict] = field(default_factory=list)

    @property
    def cumulative_returns(self) -> pd.Series:
        return (1 + self.returns).cumprod()


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class BacktestEngine:
    """
    Runs rolling rebalance backtests for any strategy via RegimeSwitcher.

    Parameters
    ----------
    prices         : daily price DataFrame (all tickers + benchmark)
    benchmark      : daily benchmark price Series (SPY)
    cfg            : BacktestConfig
    regime_detector: pre-fitted RegimeDetector (fitted on full in-sample data)
    """

    def __init__(
        self,
        prices:          pd.DataFrame,
        benchmark:       pd.Series,
        cfg:             BacktestConfig = BACKTEST,
        regime_detector: RegimeDetector | None = None,
    ):
        self.prices    = prices
        self.benchmark = benchmark
        self.cfg       = cfg
        self.tickers   = list(prices.columns)
        self.switcher  = RegimeSwitcher(self.tickers)
        self.sector_A  = build_sector_matrix(self.tickers)
        self._regime_detector = regime_detector

    # ------------------------------------------------------------------
    # Main backtest loop
    # ------------------------------------------------------------------

    def run(
        self,
        strategy: str | None = None,   # None = regime-aware, else force a strategy
    ) -> BacktestResult:
        """
        Execute the full rolling backtest.

        Parameters
        ----------
        strategy : if set, override regime dispatch and use this optimizer every period.
                   Options: "mean_variance", "max_sharpe", "robust_socp", "cvar",
                            "risk_parity", "factor_model"
        """
        log.info("Starting backtest | strategy=%s | %s → %s",
                 strategy or "regime_aware", self.cfg.start, self.cfg.end)

        # Monthly date index for the full data period
        from data.processor import compute_log_returns
        all_returns  = compute_log_returns(self.prices, freq="ME")
        bench_monthly = compute_log_returns(self.benchmark.to_frame(), freq="ME").squeeze()

        # Filter to backtest period
        bt_returns  = all_returns.loc[self.cfg.start : self.cfg.end]
        bt_bench    = bench_monthly.loc[self.cfg.start : self.cfg.end]
        dates       = bt_returns.index

        # Build rebalance dates (quarterly by default)
        from utils.helpers import rolling_windows
        windows = rolling_windows(
            all_returns.index,                        # full history for lookback
            lookback=self.cfg.lookback_months,
            step=3,                                   # quarterly
        )
        # Filter windows to backtest period
        windows = [(s, e) for s, e in windows if str(e.date()) >= self.cfg.start]

        # Fit regime detector on pre-backtest data
        if self._regime_detector is None:
            from data.regime_detector import RegimeDetector, build_regime_features
            pre_bt = all_returns.loc[:self.cfg.start]
            features = build_regime_features(pre_bt)
            self._regime_detector = RegimeDetector()
            if len(features) >= 10:
                self._regime_detector.fit(features)

        # Storage
        weight_records: list[pd.Series] = []
        return_records: list[float]     = []
        regime_records: list[str]       = []
        date_records:   list[pd.Timestamp] = []
        meta_records:   list[dict]      = []
        prev_weights    = np.ones(len(self.tickers)) / len(self.tickers)

        # ---- Rolling loop ----
        for win_start, win_end in windows:
            try:
                # 1. Prepare statistical inputs from lookback window
                inputs = prepare_inputs(
                    self.prices,
                    self.benchmark,
                    window_start=str(win_start.date()),
                    window_end=str(win_end.date()),
                )
                mu    = inputs["mu"]
                sigma = inputs["sigma"]

                # 2. Detect regime
                from data.regime_detector import build_regime_features
                window_returns = inputs["returns"]
                features       = build_regime_features(window_returns)

                if len(features) > 0 and self._regime_detector._fitted:
                    regime = self._regime_detector.current_regime(features)
                else:
                    regime = "Bull"   # default if detector not yet fitted

                # 3. Solve optimization
                result = self.switcher.solve(
                    regime=regime,
                    mu=mu,
                    sigma=sigma,
                    scenarios=window_returns,
                    factor_betas=inputs["factor_betas"],
                    factor_returns=inputs["factors"],
                    w_prev=prev_weights,
                    sector_matrix=self.sector_A,
                    override_strategy=strategy,
                )

                new_weights = result.weights.values

                # 4. Record next period's returns (out-of-sample)
                # Find the next rebalance period's return
                next_period = all_returns.loc[win_end:].iloc[1:4]   # up to 3 months
                if len(next_period) == 0:
                    continue

                for date, row in next_period.iterrows():
                    r_assets   = row.reindex(self.tickers).fillna(0).values
                    port_return = float(new_weights @ r_assets)

                    # 5. Transaction costs (applied once at rebalance, amortised)
                    if date == next_period.index[0]:
                        turnover   = float(np.sum(np.abs(new_weights - prev_weights)))
                        tc_drag    = turnover * self.cfg.transaction_cost_bps / 10_000
                        port_return -= tc_drag

                    return_records.append(port_return)
                    date_records.append(date)

                # Record weight snapshot at each rebalance
                weight_records.append(
                    pd.Series(new_weights, index=self.tickers, name=win_end)
                )
                regime_records.append(regime)
                meta_records.append(result.metadata)
                prev_weights = new_weights

            except Exception as e:
                log.error("Error at window (%s, %s): %s", win_start, win_end, e)
                continue

        # ---- Assemble results ----
        returns_series = pd.Series(
            return_records, index=date_records, name="portfolio"
        ).sort_index().loc[self.cfg.start : self.cfg.end]

        # Deduplicate in case windows overlap
        returns_series = returns_series[~returns_series.index.duplicated(keep="first")]

        weights_df = pd.DataFrame(
            weight_records,
            index=[s.name for s in weight_records],
        ) if weight_records else pd.DataFrame()

        regimes_series = pd.Series(
            regime_records,
            index=[s.name for s in weight_records] if weight_records else [],
            name="regime",
        )

        from backtesting.metrics import turnover_series
        turnover = turnover_series(weights_df) if not weights_df.empty else pd.Series()

        log.info(
            "Backtest complete | periods=%d | mean_ret=%.4f | mean_turnover=%.3f",
            len(returns_series),
            float(returns_series.mean()) if len(returns_series) > 0 else 0,
            float(turnover.mean()) if len(turnover) > 0 else 0,
        )

        return BacktestResult(
            returns=returns_series,
            weights=weights_df,
            regimes=regimes_series,
            turnover=turnover,
            strategy_meta=meta_records,
        )
