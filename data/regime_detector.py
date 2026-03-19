"""
data/regime_detector.py
=======================
Detects the current market regime (Bull / Bear / Crisis) using unsupervised
K-Means clustering on a set of market-state features computed from returns.

Why K-Means?
  We don't have labelled regime data, so this is unsupervised learning.
  K-Means partitions the feature space into K clusters, each representing a
  distinct market environment.  The cluster assignment for the *current*
  rolling window tells the regime_switcher.py which optimizer to deploy.

Feature engineering:
  The quality of clustering depends entirely on what features we feed it.
  We use four features that capture different dimensions of market state:

  1. Rolling volatility     — magnitude of price fluctuations
  2. 12-month momentum      — direction and strength of the trend
  3. Maximum drawdown       — tail-risk / stress measure
  4. Average pairwise corr  — contagion indicator (all stocks move together in crises)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from config import REGIME
from utils.helpers import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def _rolling_volatility(returns: pd.DataFrame, window: int) -> pd.Series:
    """
    Annualised cross-sectional average rolling volatility.
    High in Bear / Crisis regimes, low in Bull regimes.
    """
    # Per-asset rolling std, averaged across assets, annualised
    per_asset_vol = returns.rolling(window).std() * np.sqrt(12)
    return per_asset_vol.mean(axis=1)


def _momentum_12m(returns: pd.DataFrame) -> pd.Series:
    """
    Cross-sectional average 12-month cumulative log return.
    Positive = Bull, negative = Bear / Crisis.
    """
    return returns.rolling(12).sum().mean(axis=1)


def _max_drawdown_rolling(returns: pd.DataFrame, window: int) -> pd.Series:
    """
    Rolling max drawdown of the equal-weight portfolio.
    Larger drawdown → higher stress.
    """
    eq_weight   = returns.mean(axis=1)
    cum_returns = (1 + eq_weight).cumprod()
    rolling_max = cum_returns.rolling(window).max()
    drawdown    = (cum_returns - rolling_max) / (rolling_max + 1e-10)
    return drawdown.rolling(window).min()   # most negative in window


def _avg_pairwise_correlation(returns: pd.DataFrame, window: int) -> pd.Series:
    """
    Rolling average pairwise correlation across all assets.
    Spikes toward 1 during crisis periods (correlation contagion).
    """
    corr_series = []
    for i in range(window, len(returns) + 1):
        window_data = returns.iloc[i - window : i]
        corr_matrix = window_data.corr().values
        # Average off-diagonal elements
        n = corr_matrix.shape[0]
        upper_tri = corr_matrix[np.triu_indices(n, k=1)]
        corr_series.append(upper_tri.mean())
    idx = returns.index[window - 1:]
    return pd.Series(corr_series, index=idx)


def build_regime_features(
    returns: pd.DataFrame,
    lookback_months: int = REGIME.lookback_days // 21,  # ≈ 12 months
) -> pd.DataFrame:
    """
    Construct the 4-dimensional feature matrix for K-Means.

    Parameters
    ----------
    returns        : T × N monthly log return DataFrame
    lookback_months: window size in months for rolling statistics

    Returns
    -------
    pd.DataFrame  with columns ["vol", "momentum", "drawdown", "avg_corr"]
    Rows with any NaN dropped (first `lookback_months` rows).
    """
    window = max(lookback_months, 6)   # at least 6 months

    vol      = _rolling_volatility(returns, window)
    momentum = _momentum_12m(returns)
    drawdown = _max_drawdown_rolling(returns, window)
    avg_corr = _avg_pairwise_correlation(returns, window)

    features = pd.DataFrame({
        "vol":      vol,
        "momentum": momentum,
        "drawdown": drawdown,
        "avg_corr": avg_corr,
    }).dropna()

    log.info("Regime features built: %s rows × %s features", *features.shape)
    return features


# ---------------------------------------------------------------------------
# K-Means regime fitting
# ---------------------------------------------------------------------------

class RegimeDetector:
    """
    Fits K-Means on historical feature data, then assigns regime labels
    to each date.  Regime labels are sorted so that:
      - 0 = Bull   (low vol, high momentum, low drawdown)
      - 1 = Bear   (moderate vol, negative momentum)
      - 2 = Crisis (high vol, low momentum, high avg_corr)

    This sorting makes the label semantics deterministic despite K-Means'
    non-deterministic centroid initialization.
    """

    def __init__(self, n_regimes: int = REGIME.n_regimes, random_state: int = REGIME.random_state):
        self.n_regimes    = n_regimes
        self.random_state = random_state
        self.scaler       = StandardScaler()
        self.kmeans       = KMeans(
            n_clusters=n_regimes,
            n_init=20,           # more restarts = more stable centroids
            random_state=random_state,
        )
        self.label_map: dict[int, str] = {}
        self._fitted = False

    def fit(self, features: pd.DataFrame) -> "RegimeDetector":
        """
        Fit the scaler and K-Means on the full feature history.
        Should be called once on the full in-sample data.
        """
        X = self.scaler.fit_transform(features.values)
        self.kmeans.fit(X)
        self._fitted = True

        # Sort clusters by volatility centroid (ascending) to get stable labels:
        # cluster with lowest vol centroid → Bull (0)
        # middle vol → Bear (1)
        # highest vol → Crisis (2)
        centroids_orig = self.scaler.inverse_transform(self.kmeans.cluster_centers_)
        vol_idx = list(features.columns).index("vol")
        order = np.argsort(centroids_orig[:, vol_idx])

        self.label_map = {
            int(order[0]): "Bull",
            int(order[1]): "Bear",
            int(order[2]): "Crisis",
        }
        log.info("Regime centroids (original scale):\n%s",
                 pd.DataFrame(centroids_orig, columns=features.columns).round(4))
        log.info("Regime label map: %s", self.label_map)
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        """
        Assign a regime label (string) to each row of features.

        Returns
        -------
        pd.Series  index = features.index, values = "Bull" | "Bear" | "Crisis"
        """
        if not self._fitted:
            raise RuntimeError("Call .fit() before .predict()")
        X       = self.scaler.transform(features.values)
        raw_ids = self.kmeans.predict(X)
        labels  = [self.label_map[int(r)] for r in raw_ids]
        return pd.Series(labels, index=features.index, name="regime")

    def fit_predict(self, features: pd.DataFrame) -> pd.Series:
        """Convenience: fit then predict on the same dataset."""
        return self.fit(features).predict(features)

    def current_regime(self, features: pd.DataFrame) -> str:
        """Return the regime for the most recent row of features."""
        return self.predict(features).iloc[-1]


# ---------------------------------------------------------------------------
# Convenience entry point
# ---------------------------------------------------------------------------

def detect_regimes(returns: pd.DataFrame) -> tuple[pd.Series, RegimeDetector]:
    """
    Full pipeline: feature engineering → fit → predict.

    Returns
    -------
    (regime_series, fitted_detector)
    regime_series  : DatetimeIndex → "Bull" | "Bear" | "Crisis"
    fitted_detector: can call .current_regime() on new data
    """
    features = build_regime_features(returns)
    detector = RegimeDetector()
    regimes  = detector.fit_predict(features)

    counts = regimes.value_counts()
    log.info("Regime distribution:\n%s", counts.to_string())
    return regimes, detector
