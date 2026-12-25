# WealthSim — Assumptions & Methodology Sheet

## 1. Forward-Looking Asset-Class Assumptions (Default)

| Asset Class | Proxy Ticker | Expected Return (Arith.) | Volatility | Expense Ratio | Dividend/Interest Yield |
|---|---|---|---|---|---|
| Equities | `SPY` | 10.20% | 16.50% | 0.09% | 1.50% |
| Fixed Income | `AGG` | 4.80% | 5.80% | 0.04% | 4.20% |
| Gold | `GLD` | 6.40% | 15.50% | 0.40% | 0.00% |
| Cash & T-Bills | `SHV` | 3.60% | 1.20% | 0.15% | 3.60% |
| Alternatives (REITs) | `VNQ` | 8.40% | 19.50% | 0.12% | 3.80% |

*Users can toggle **Use Sample Historical Mean/Vol** in the sidebar to drive simulations directly from the 2005–2025 dataset statistics instead of these forward-looking defaults.*

## 2. Default Correlation Matrix
| | Equities | Fixed Income | Gold | Cash | Alternatives |
|---|---|---|---|---|---|
| **Equities** | 1.00 | 0.08 | 0.04 | -0.02 | 0.72 |
| **Fixed Income** | 0.08 | 1.00 | 0.22 | 0.18 | 0.24 |
| **Gold** | 0.04 | 0.22 | 1.00 | 0.06 | 0.11 |
| **Cash** | -0.02 | 0.18 | 0.06 | 1.00 | -0.03 |
| **Alternatives** | 0.72 | 0.24 | 0.11 | -0.03 | 1.00 |

## 3. Strategy Presets
| Strategy | Equities | Fixed Income | Gold | Cash | Alternatives |
|---|---|---|---|---|---|
| Conservative | 20% | 50% | 10% | 15% | 5% |
| Balanced | 50% | 30% | 8% | 5% | 7% |
| Aggressive | 75% | 10% | 5% | 0% | 10% |

## 4. Mathematical & Financial Formulas
1. **Parametric Monthly Return Generation (Log-Normal Cholesky):**
   - Monthly volatility $\sigma_m = \sigma_{\text{ann}} / \sqrt{12}$, covariance $\Sigma_m = (\sigma_m \sigma_m^T) \odot R$, Cholesky factor $L$ with $LL^T = \Sigma_m$.
   - Monthly log-drift $\mu_{\log} = \ln(1 + \mu_{\text{ann}})/12 - \frac{1}{2}\sigma_m^2$.
   - Simple monthly return $r_t = \exp(\mu_{\log} + L z_t) - 1$, where $z_t \sim \mathcal{N}(0, I)$.
2. **Real (Inflation-Adjusted) Value:**
   $$V^{\text{real}}_t = \frac{V^{\text{nom}}_t}{\prod_{k=1}^{t}(1 + \pi_k)}$$
3. **Fees:** Applied monthly as exact geometric drag $f_m = 1 - (1 - (\text{ER}_i + f_{\text{adv}}))^{1/12}$.
4. **Taxes:**
   - Annual dividend/interest yield tax applied monthly: $\tau_{\text{div}} \cdot (\text{yield}_i / 12) \cdot H_i$.
   - Average cost-basis capital gains tax on rebalancing sales, SWP withdrawals, and optional terminal liquidation: $\tau_{\text{cg}} \cdot \max(0, \text{Proceeds} - \text{Basis Sold})$.
5. **Rebalancing Rules:** None (Buy & Hold), Annual (every 12 mo), Quarterly (every 3 mo), or Threshold Band (±5% absolute drift trigger).
6. **Risk-Adjusted Ratios (Time-Weighted Returns):**
   - **Sharpe:** $\frac{\bar{r}_{\text{excess}} \cdot 12}{\sigma_{\text{ann}}}$
   - **Sortino:** $\frac{\bar{r}_{\text{excess}} \cdot 12}{\sigma_{\text{downside, ann}}}$
   - **Calmar:** $\frac{\text{CAGR}}{|\text{Max Drawdown}|}$
   - **VaR / CVaR (95%):** 5th percentile outcome and mean of outcomes at or below the 5th percentile.
7. **Common Random Numbers (CRN):** All strategies in a comparison share the exact same simulated market return draws, eliminating Monte Carlo sampling noise from relative rankings.

## 5. Limitations & Disclaimer
- Hypothetical simulations are for educational and planning purposes only and do not predict future returns or constitute investment, tax, or legal advice.
- Default dataset is a **curated historical-regime series (2005–2025)** anchored to actual macro episodes so the tool works offline. Run `python -m src.data_pipeline --live` for real Yahoo Finance adjusted close prices.
- Tax modeling uses simplified flat rates with average cost basis rather than specific-lot tax-loss harvesting or progressive brackets.
