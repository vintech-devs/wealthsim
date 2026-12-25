"""Financial risk, return, drawdown, and efficient frontier metrics."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def compute_drawdown_series(values: np.ndarray) -> np.ndarray:
    """Compute fractional drawdown series (<= 0) for 1D array or 2D (n_paths, n_steps)."""
    running_max = np.maximum.accumulate(values, axis=-1)
    safe_max = np.where(running_max > 0, running_max, 1.0)
    dd = np.where(running_max > 0, values / safe_max - 1.0, 0.0)
    return dd


def compute_max_drawdown(values: np.ndarray) -> np.ndarray:
    """Return max drawdown (negative fraction) along last axis."""
    return np.min(compute_drawdown_series(values), axis=-1)


def compute_max_drawdown_duration(values: np.ndarray) -> int:
    """Longest underwater duration (in months) for a 1D portfolio value series."""
    running_max = np.maximum.accumulate(values)
    underwater = values < running_max
    max_dur = 0
    curr = 0
    for flag in underwater:
        if flag:
            curr += 1
            if curr > max_dur:
                max_dur = curr
        else:
            curr = 0
    return max_dur


def compute_path_metrics(
    twr_returns: np.ndarray,
    values_nominal: np.ndarray,
    values_real: np.ndarray,
    risk_free_annual: float,
    goal_amount: float,
    goal_in_real_terms: bool = True,
    total_contributions: float = 0.0,
    total_withdrawals: float = 0.0,
    total_fees_median: float = 0.0,
    total_taxes_median: float = 0.0,
) -> Dict[str, float]:
    """Compute comprehensive portfolio risk, return, and goal-probability metrics.

    Args:
        twr_returns: shape (n_paths, n_months) monthly time-weighted returns (net of fees & yield tax).
        values_nominal: shape (n_paths, n_months + 1) nominal portfolio values.
        values_real: shape (n_paths, n_months + 1) real (inflation-adjusted) portfolio values.
    """
    n_paths, n_months = twr_returns.shape
    n_years = n_months / 12.0
    rf_monthly = (1.0 + risk_free_annual) ** (1.0 / 12.0) - 1.0

    # Time-weighted cumulative growth factors for accurate cashflow-independent CAGR
    twr_wealth = np.cumprod(1.0 + twr_returns, axis=1)
    cagr_nom = np.power(np.maximum(twr_wealth[:, -1], 1e-12), 1.0 / n_years) - 1.0
    # Real TWR approximated using terminal inflation factor inferred from values
    # Pass exact real inflation factor via twr_real when available; fallback to median ratio
    ann_vol = np.std(twr_returns, axis=1, ddof=1) * np.sqrt(12.0)
    excess = twr_returns - rf_monthly
    ann_excess = np.mean(excess, axis=1) * 12.0

    sharpe = np.divide(ann_excess, ann_vol, out=np.zeros_like(ann_excess), where=ann_vol > 1e-9)

    downside_diff = np.minimum(excess, 0.0)
    downside_dev = np.sqrt(np.mean(downside_diff ** 2, axis=1)) * np.sqrt(12.0)
    sortino = np.divide(ann_excess, downside_dev, out=np.zeros_like(ann_excess), where=downside_dev > 1e-9)

    # Drawdowns measured on time-weighted index (avoids treating withdrawals as losses)
    twr_index = np.concatenate([np.ones((n_paths, 1)), twr_wealth], axis=1)
    mdd_paths = compute_max_drawdown(twr_index)
    abs_mdd = np.abs(mdd_paths)
    calmar = np.divide(cagr_nom, abs_mdd, out=np.zeros_like(cagr_nom), where=abs_mdd > 1e-9)

    # Value-based metrics
    end_nom = values_nominal[:, -1]
    end_real = values_real[:, -1]
    var_95_real = float(np.percentile(end_real, 5))
    tail_real = end_real[end_real <= var_95_real]
    cvar_95_real = float(np.mean(tail_real)) if len(tail_real) > 0 else var_95_real

    var_95_nom = float(np.percentile(end_nom, 5))
    tail_nom = end_nom[end_nom <= var_95_nom]
    cvar_95_nom = float(np.mean(tail_nom)) if len(tail_nom) > 0 else var_95_nom

    # Monthly 95% VaR/CVaR on returns
    ret_var_95 = float(np.percentile(twr_returns, 5))
    ret_tail = twr_returns[twr_returns <= ret_var_95]
    ret_cvar_95 = float(np.mean(ret_tail)) if len(ret_tail) > 0 else ret_var_95

    goal_series = end_real if goal_in_real_terms else end_nom
    goal_prob = float(np.mean(goal_series >= goal_amount)) if goal_amount > 0 else 1.0
    survival_prob = float(np.mean(np.min(values_nominal[:, 1:], axis=1) > 1.0))

    # Median path underwater duration
    med_twr = np.median(twr_index, axis=0)
    max_dd_duration = compute_max_drawdown_duration(med_twr)

    return {
        "cagr_nominal_median": float(np.median(cagr_nom)),
        "cagr_nominal_p10": float(np.percentile(cagr_nom, 10)),
        "cagr_nominal_p90": float(np.percentile(cagr_nom, 90)),
        "ann_volatility_median": float(np.median(ann_vol)),
        "sharpe_median": float(np.median(sharpe)),
        "sortino_median": float(np.median(sortino)),
        "calmar_median": float(np.median(calmar)),
        "max_drawdown_median": float(np.median(mdd_paths)),
        "max_drawdown_p95_worst": float(np.percentile(mdd_paths, 5)),
        "max_dd_duration_months": float(max_dd_duration),
        "ending_nominal_p05": float(np.percentile(end_nom, 5)),
        "ending_nominal_p10": float(np.percentile(end_nom, 10)),
        "ending_nominal_p25": float(np.percentile(end_nom, 25)),
        "ending_nominal_median": float(np.percentile(end_nom, 50)),
        "ending_nominal_mean": float(np.mean(end_nom)),
        "ending_nominal_p75": float(np.percentile(end_nom, 75)),
        "ending_nominal_p90": float(np.percentile(end_nom, 90)),
        "ending_nominal_p95": float(np.percentile(end_nom, 95)),
        "ending_real_p05": float(np.percentile(end_real, 5)),
        "ending_real_p10": float(np.percentile(end_real, 10)),
        "ending_real_p25": float(np.percentile(end_real, 25)),
        "ending_real_median": float(np.percentile(end_real, 50)),
        "ending_real_mean": float(np.mean(end_real)),
        "ending_real_p75": float(np.percentile(end_real, 75)),
        "ending_real_p90": float(np.percentile(end_real, 90)),
        "ending_real_p95": float(np.percentile(end_real, 95)),
        "var_95_real": var_95_real,
        "cvar_95_real": cvar_95_real,
        "var_95_nominal": var_95_nom,
        "cvar_95_nominal": cvar_95_nom,
        "monthly_var_95": ret_var_95,
        "monthly_cvar_95": ret_cvar_95,
        "goal_probability": goal_prob,
        "survival_probability": survival_prob,
        "total_contributions": float(total_contributions),
        "total_withdrawals": float(total_withdrawals),
        "total_fees_median": float(total_fees_median),
        "total_taxes_median": float(total_taxes_median),
    }


def compute_portfolio_stats(
    weights: np.ndarray,
    mu_annual: np.ndarray,
    cov_annual: np.ndarray,
    risk_free_annual: float,
) -> Tuple[float, float, float]:
    """Return (expected_return, volatility, sharpe) for a weight vector."""
    w = np.asarray(weights, dtype=float)
    ret = float(w @ mu_annual)
    vol = float(np.sqrt(max(w @ cov_annual @ w, 0.0)))
    sharpe = (ret - risk_free_annual) / vol if vol > 1e-9 else 0.0
    return ret, vol, sharpe


def generate_efficient_frontier(
    mu_annual: np.ndarray,
    cov_annual: np.ndarray,
    risk_free_annual: float,
    n_samples: int = 3000,
    seed: int = 7,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Monte Carlo long-only portfolio cloud + upper-envelope efficient frontier."""
    rng = np.random.default_rng(seed)
    n_assets = len(mu_annual)
    weights = rng.dirichlet(np.ones(n_assets), size=n_samples)
    # Include pure asset corners for completeness
    corners = np.eye(n_assets)
    weights = np.vstack([weights, corners])

    rets = weights @ mu_annual
    vols = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", weights, cov_annual, weights), 0.0))
    sharpes = np.divide(rets - risk_free_annual, vols, out=np.zeros_like(rets), where=vols > 1e-9)

    cloud = pd.DataFrame({"expected_return": rets, "volatility": vols, "sharpe": sharpes})

    # Extract smooth upper frontier by binning volatility
    bins = np.linspace(cloud["volatility"].min(), cloud["volatility"].max(), 35)
    frontier_rows = []
    best_ret_so_far = -np.inf
    for i in range(len(bins) - 1):
        mask = (cloud["volatility"] >= bins[i]) & (cloud["volatility"] <= bins[i + 1])
        if mask.any():
            best_idx = cloud.loc[mask, "expected_return"].idxmax()
            row = cloud.loc[best_idx]
            if row["expected_return"] > best_ret_so_far:
                best_ret_so_far = row["expected_return"]
                frontier_rows.append(row.to_dict())

    frontier = pd.DataFrame(frontier_rows)
    return cloud, frontier


def compute_historical_series_metrics(
    returns: pd.Series,
    rf_monthly: pd.Series | float = 0.0,
) -> Dict[str, float]:
    """Metrics for a single historical monthly return series."""
    r = returns.dropna()
    n_years = len(r) / 12.0
    wealth = (1.0 + r).cumprod()
    cagr = float(wealth.iloc[-1] ** (1.0 / n_years) - 1.0) if n_years > 0 else 0.0
    vol = float(r.std(ddof=1) * np.sqrt(12.0)) if len(r) > 1 else 0.0
    if isinstance(rf_monthly, pd.Series):
        excess = r - rf_monthly.reindex(r.index).fillna(0.0)
    else:
        excess = r - float(rf_monthly)
    sharpe = float((excess.mean() * 12.0) / vol) if vol > 1e-9 else 0.0
    dd_series = compute_drawdown_series(wealth.values)
    max_dd = float(dd_series.min()) if len(dd_series) > 0 else 0.0
    downside = np.minimum(excess.values, 0.0)
    ddev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(12.0))
    sortino = float((excess.mean() * 12.0) / ddev) if ddev > 1e-9 else 0.0
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0
    return {
        "total_return": float(wealth.iloc[-1] - 1.0),
        "cagr": cagr,
        "volatility": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": max_dd,
        "max_dd_duration_months": float(compute_max_drawdown_duration(wealth.values)),
        "best_month": float(r.max()),
        "worst_month": float(r.min()),
    }
