"""Historical backtesting: full-period equity curves, crisis replays & rolling windows."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config.assumptions import ASSET_KEYS, CRISIS_EPISODES
from src.metrics import compute_drawdown_series, compute_historical_series_metrics
from src.simulation import normalize_weights


def backtest_portfolio_returns(
    weights_dict: Dict[str, float],
    historical_returns: pd.DataFrame,
    rebalance_annual: bool = True,
    annual_fee: float = 0.0,
) -> pd.Series:
    """Compute monthly portfolio return series across historical data with optional annual rebalancing."""
    w_target = normalize_weights(weights_dict)
    asset_r = historical_returns[ASSET_KEYS].values
    dates = historical_returns.index
    n_months = len(dates)
    fee_m = 1.0 - (1.0 - max(annual_fee, 0.0)) ** (1.0 / 12.0)

    holdings = w_target.copy()
    port_rets = np.zeros(n_months, dtype=float)
    for t in range(n_months):
        start_val = holdings.sum()
        holdings = holdings * (1.0 + asset_r[t]) * (1.0 - fee_m)
        end_val = holdings.sum()
        port_rets[t] = (end_val / start_val - 1.0) if start_val > 0 else 0.0
        if rebalance_annual and (t + 1) % 12 == 0 and end_val > 0:
            holdings = end_val * w_target

    return pd.Series(port_rets, index=dates, name="portfolio_return")


def run_historical_backtest(
    strategies: Dict[str, Dict[str, float]],
    historical_returns: pd.DataFrame,
    initial_capital: float = 100_000.0,
    rebalance_annual: bool = True,
    annual_fee: float = 0.0025,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full-period historical backtest across multiple strategies.

    Returns:
        wealth_df: cumulative nominal growth curves starting at initial_capital
        drawdown_df: underwater drawdown curves (%)
        summary_df: performance metrics table
    """
    rf = historical_returns["risk_free"] if "risk_free" in historical_returns.columns else 0.0
    wealth_dict = {}
    dd_dict = {}
    summary_rows: List[Dict[str, object]] = []

    for name, w_dict in strategies.items():
        r = backtest_portfolio_returns(w_dict, historical_returns, rebalance_annual, annual_fee)
        wealth = initial_capital * (1.0 + r).cumprod()
        dd = pd.Series(compute_drawdown_series(wealth.values), index=wealth.index)
        wealth_dict[name] = wealth
        dd_dict[name] = dd

        m = compute_historical_series_metrics(r, rf)
        summary_rows.append(
            {
                "Strategy": name,
                "Ending Value": float(wealth.iloc[-1]),
                "Total Return": m["total_return"],
                "CAGR": m["cagr"],
                "Volatility": m["volatility"],
                "Sharpe": m["sharpe"],
                "Sortino": m["sortino"],
                "Max Drawdown": m["max_drawdown"],
                "Max DD (Mo)": int(m["max_dd_duration_months"]),
                "Best Month": m["best_month"],
                "Worst Month": m["worst_month"],
            }
        )

    return pd.DataFrame(wealth_dict), pd.DataFrame(dd_dict), pd.DataFrame(summary_rows)


def run_crisis_replays(
    strategies: Dict[str, Dict[str, float]],
    historical_returns: pd.DataFrame,
    annual_fee: float = 0.0025,
) -> pd.DataFrame:
    """Evaluate total return and max drawdown of each strategy across historical crisis episodes."""
    rows = []
    for episode, bounds in CRISIS_EPISODES.items():
        sub = historical_returns.loc[bounds["start"] : bounds["end"]]
        if len(sub) < 3:
            continue
        for name, w_dict in strategies.items():
            r = backtest_portfolio_returns(w_dict, sub, rebalance_annual=False, annual_fee=annual_fee)
            wealth = (1.0 + r).cumprod()
            max_dd = float(compute_drawdown_series(wealth.values).min())
            rows.append(
                {
                    "Episode": episode,
                    "Window": f"{sub.index[0].strftime('%Y-%m')} to {sub.index[-1].strftime('%Y-%m')}",
                    "Strategy": name,
                    "Total Return": float(wealth.iloc[-1] - 1.0),
                    "Max Drawdown": max_dd,
                }
            )
    return pd.DataFrame(rows)


def compute_rolling_window_stats(
    weights_dict: Dict[str, float],
    historical_returns: pd.DataFrame,
    window_years: int = 5,
    annual_fee: float = 0.0025,
) -> pd.DataFrame:
    """Compute rolling annualized CAGR across all historical windows of length window_years."""
    r = backtest_portfolio_returns(weights_dict, historical_returns, rebalance_annual=True, annual_fee=annual_fee)
    w = int(window_years * 12)
    if len(r) <= w:
        return pd.DataFrame(columns=["end_date", "rolling_cagr"])

    growth = (1.0 + r).rolling(w).apply(np.prod, raw=True)
    rolling_cagr = (growth ** (1.0 / window_years) - 1.0).dropna()
    return pd.DataFrame({"end_date": rolling_cagr.index, "rolling_cagr": rolling_cagr.values})
