# WealthSim: Investment Strategy Simulation Engine

An interactive, scenario-based portfolio simulation and analytics platform built with **Python, NumPy, Pandas, Plotly, Streamlit, OpenPyXL, and Yahoo Finance**.

Unlike static single-rate return calculators, **WealthSim** models market volatility, cross-asset correlations, drawdowns, inflation, expense ratios, advisory fees, dividend & capital gains taxes, SIP contributions (with step-ups), inflation-adjusted SWP withdrawals, and rebalancing rules across **5 asset classes** and **3 core strategies plus a custom portfolio**.

---

## Features & Deliverables

| Deliverable | Location |
|---|---|
| Clean Market Data Pipeline (Yahoo Finance + Offline Fallback) | [`src/data_pipeline.py`](src/data_pipeline.py) |
| Processed Monthly Datasets & Stats (2005–2025) | `data/processed/*.csv` |
| Multi-Sheet Market Data & Assumptions Excel Workbook | `data/wealthsim_market_data.xlsx` |
| Portfolio, Monte Carlo, Bootstrap & Stress Engine | [`src/simulation.py`](src/simulation.py), [`src/metrics.py`](src/metrics.py) |
| Historical & Crisis Episode Backtesting | [`src/backtest.py`](src/backtest.py) |
| Interactive Strategy Comparison Dashboard | [`app.py`](app.py), [`src/charts.py`](src/charts.py) |
| Exportable HTML, Excel, CSV & JSON Scenario Reports | [`src/reports.py`](src/reports.py) |
| User Guide, Assumptions Sheet & Deployment Docs | [`docs/`](docs/) |
| Automated Validation Test Suite | [`tests/test_engine.py`](tests/test_engine.py) |

### Supported Asset Universe
- **Equities** (`SPY` — Broad Large-Cap Equity Index)
- **Fixed Income** (`AGG` — Investment-Grade Aggregate Bonds)
- **Gold** (`GLD` — Physical Gold Bullion)
- **Cash & T-Bills** (`SHV` — Short-Duration Treasuries)
- **Alternatives / REITs** (`VNQ` — Optional Real Estate Diversifier)

---

## Quick Start

```bash
# 1. Install dependencies (if not already installed)
pip install -r requirements.txt

# 2. Build/refresh market dataset (add --live to pull from Yahoo Finance)
python -m src.data_pipeline

# 3. Run verification tests
python -m unittest discover -s tests -v

# 4. Launch the interactive Streamlit dashboard
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Dashboard Tabs
1. **Overview** — Headline KPIs, Goal Probability Gauge, Fan Chart (P5–P95 bands), Static vs. Monte Carlo insight box, and Median Wealth Bridge Waterfall (Gross → Fees → Taxes → Inflation).
2. **Strategy Comparison** — Conservative, Balanced, Aggressive, and Custom compared using common random numbers, overlaid trajectories, terminal wealth distributions, and Efficient Frontier.
3. **Risk, Paths & Stress Tests** — VaR/CVaR, sample paths, underwater drawdowns, macro stress matrix (Base, Bull, Stagflation, 2008 Crash, Lost Decade), and percentile tables.
4. **Historical Backtest** — 2005–2025 growth & drawdown curves, crisis replays (2008 GFC, 2011 Debt Crisis, 2020 COVID, 2022 Rate Shock), correlation heatmap, and rolling returns.
5. **Cashflows & SIP vs. Lump Sum** — Year-by-year ledger plus interactive Lump Sum vs. Phased SIP comparator.
6. **Reports & Export** — One-click HTML report, Excel summary workbook, CSV files, JSON assumptions snapshot, and full market-data Excel workbook.

---

## Documentation
- [User Guide](docs/user_guide.md)
- [Assumptions & Methodology Sheet](docs/assumptions_sheet.md)
- [Deployment & Power BI Integration Guide](docs/deployment.md)
