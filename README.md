# ▦ Portfolio Optimizer — CVXPY Engine

> Convex portfolio optimization engine with regime-aware strategy switching, robust SOCP, CVaR minimization, and risk parity. Built with CVXPY. Backtested on real market data 2018–2024.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![CVXPY](https://img.shields.io/badge/CVXPY-1.4-green?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

---

## Overview

This project implements six portfolio optimization strategies using **CVXPY** as the core convex optimization engine, backtested on 20 real stocks across 5 sectors from 2018–2024.

The key differentiator is the **regime-aware layer** — a K-Means clustering model detects market regimes (Bull / Bear / Crisis) in real time and automatically switches to the most appropriate optimizer for current conditions.

---

## Strategies

| Strategy | Formulation | Key Idea |
|---|---|---|
| **Mean-Variance** | QP: max μᵀw − λ wᵀΣw | Classic Markowitz (1952) |
| **Max Sharpe** | Fractional QP via Dinkelbach | Best return per unit of risk |
| **CVaR** | LP: Rockafellar-Uryasev (2000) | Minimise expected tail loss |
| **Robust SOCP** | SOCP: ellipsoidal uncertainty set | Worst-case return estimation |
| **Risk Parity** | Log-barrier convex program | Equal risk contribution |
| **Factor Model** | QP + factor exposure constraints | Barra-style systematic risk control |
| **Regime Aware** | K-Means → strategy dispatch | Adapts to market conditions |

---

## Architecture

```
portfolio_optimizer/
├── config.py                    # All parameters in one place
├── data/
│   ├── fetcher.py               # yfinance downloader with disk cache
│   ├── processor.py             # Ledoit-Wolf covariance, shrinkage μ, factor loadings
│   └── regime_detector.py      # K-Means on vol/momentum/drawdown/correlation
├── optimization/
│   ├── base.py                  # Abstract BaseOptimizer + CVXPY scaffold
│   ├── constraints.py           # Turnover, sector caps, position limits
│   ├── mean_variance.py         # Markowitz, MinVar, MaxSharpe (Dinkelbach)
│   ├── cvar_optimizer.py        # CVaR LP + Robust SOCP
│   ├── risk_parity.py           # Log-barrier ERC + SCA
│   ├── factor_model.py          # Barra decomposition + factor constraints
│   └── regime_switcher.py       # Bull→MaxSharpe, Bear→RobustSOCP, Crisis→RiskParity
├── backtesting/
│   ├── engine.py                # Rolling 36-month window backtest loop
│   ├── metrics.py               # Sharpe, Sortino, CVaR, Calmar, Alpha, IR, MDD
│   └── benchmark.py             # Equal-weight + SPY
└── app/
    ├── dashboard.py             # Streamlit entry point
    ├── charts.py                # Plotly chart builders
    └── comparison.py            # Strategy ranking table
```

---

## Key Technical Details

**CVaR as a Linear Program** — uses the Rockafellar-Uryasev (2000) auxiliary variable formulation to linearise the non-smooth `max()` operator, making tail-risk minimisation tractable as a standard LP.

**Robust SOCP** — models uncertainty in return estimates as an ellipsoidal set `{μ : ||Ω^½(μ−μ̂)||₂ ≤ κ}`. The worst-case return has a closed-form SOCP penalty `κ||Ω^½w||₂`, implemented natively in CVXPY.

**Risk Parity via Log-Barrier** — the Equal Risk Contribution conditions are bilinear (not convex), but minimising `wᵀΣw − Σ log(wᵢ)` is strictly convex with the ERC solution as its unique minimiser (Spinu 2013).

**Max Sharpe via Dinkelbach** — the Sharpe ratio is quasi-convex. The change of variables `y = w/(μᵀw − rf)` transforms it into a standard QP with no approximations.

**Ledoit-Wolf Shrinkage** — replaces the noisy sample covariance matrix with an analytically optimal linear combination of the sample covariance and a structured target, producing a well-conditioned PSD matrix for the CVXPY solver.

**Regime Detection** — K-Means clustering on four features: rolling volatility, 12-month momentum, maximum drawdown, and average pairwise correlation. Clusters are sorted by volatility centroid to produce stable Bull/Bear/Crisis labels.

---

## Setup

```bash
# Clone
git clone https://github.com/Vivaan-Atharva/portfolio-optimizer.git
cd portfolio-optimizer

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set Python path
export PYTHONPATH=$(pwd)

# Run dashboard
streamlit run app/dashboard.py
```

---

## Dashboard

Five tabs:

- **Performance** — cumulative returns, drawdown, rolling Sharpe vs SPY and equal-weight
- **Frontier** — efficient frontier with strategy scatter points
- **Deep Dive** — per-strategy weight heatmap, allocation bar chart, regime breakdown
- **Comparison** — full metrics matrix (Sharpe, Sortino, CVaR, Alpha, Beta, IR)
- **Regimes** — detected Bull/Bear/Crisis timeline, return matrix by regime × strategy

---

## Dependencies

```
cvxpy >= 1.4.0
numpy == 1.26.4
pandas >= 2.1
scikit-learn >= 1.3
scipy >= 1.11
yfinance >= 0.2.36
streamlit >= 1.32
plotly >= 5.20
statsmodels >= 0.14
```

---

## Stock Universe

20 stocks across 5 sectors: Technology (AAPL, MSFT, NVDA, GOOGL), Financials (JPM, GS, BAC, BRK-B), Healthcare (JNJ, UNH, PFE, ABBV), Consumer Discretionary (AMZN, TSLA, HD, NKE), Energy (XOM, CVX, COP, SLB).

---

*Built as a demonstration of convex optimization applied to quantitative finance. Not financial advice.*
