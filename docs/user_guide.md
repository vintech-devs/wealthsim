# WealthSim User Guide

## 1. Getting Started with Investor Profiles
Use the **Investor Profile Preset** selector in the sidebar to instantly populate realistic planning parameters:
- **Young Wealth Builder (SIP):** Long 25-year compounding horizon with 5% annual SIP step-up.
- **Mid-Career Retirement Planner:** 18 years of accumulation transitioning into 10 years of inflation-adjusted SWP withdrawals.
- **Near-Retirement Income (SWP):** Immediate retirement drawdown on a $1M corpus.
- **Education / House Down Payment:** Medium 10-year target emphasizing downside control.

## 2. Interpreting Key Visualizations
- **Fan Chart (Probability Bands):**
  - **Median (P50):** Half of simulated outcomes finish above this line and half below.
  - **P25–P75 (IQR):** Typical middle 50% range of outcomes.
  - **P10–P90:** 80% confidence range; **P10** highlights meaningful downside risk.
  - **P5–P95:** Wide 90% range including tail market events.
- **Real vs. Nominal Toggle:** Switch between *Real (Today's Dollars)* to judge actual purchasing power and *Nominal Dollars* to see future statement balances.
- **Wealth Bridge Waterfall:** Decomposes starting capital and contributions through Gross Market Growth, minus Fees, minus Taxes, minus Withdrawals, and minus Inflation Erosion to arrive at Net Real Median wealth.
- **Efficient Frontier:** Plots risk (volatility) on the x-axis and expected return on the y-axis, showing where Conservative, Balanced, Aggressive, and Custom sit relative to the optimal long-only frontier.

## 3. Choosing a Simulation Method
- **Parametric Monte Carlo:** Draws correlated monthly returns from a multivariate log-normal distribution. Best for testing forward-looking return assumptions.
- **Historical Block Bootstrap:** Resamples contiguous multi-month blocks (default: 6 months) from the 2005–2025 dataset to preserve real-world skewness, fat tails, and volatility clustering.
- **Deterministic:** Single steady-rate projection using expected returns (with fees, taxes, and inflation still applied). Useful for classroom baselines.

## 4. Refreshing Live Market Data
Run outside an offline environment:
```bash
python -m src.data_pipeline --live
```
Or click **Refresh Live Yahoo Finance Data** inside the sidebar's *Market Data Source* expander.
