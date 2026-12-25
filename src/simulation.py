"""Core WealthSim simulation engine: Deterministic, Parametric MC, Block Bootstrap & Stress Scenarios."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.assumptions import (
    ASSET_CLASSES,
    ASSET_KEYS,
    DEFAULT_CORRELATION_MATRIX,
    MACRO_SCENARIOS,
    MacroScenario,
)
from src.metrics import compute_path_metrics


@dataclass
class SimulationConfig:
    initial_capital: float = 100_000.0
    monthly_contribution: float = 1_500.0
    annual_step_up: float = 0.03
    horizon_years: int = 20
    contribution_years: int = 20
    monthly_withdrawal: float = 0.0        # In today's (real) dollars; inflation-adjusted during drawdown
    goal_amount: float = 1_000_000.0
    goal_in_real_terms: bool = True

    inflation_rate: float = 0.028
    risk_free_rate: float = 0.036
    advisory_fee: float = 0.0025
    dividend_tax_rate: float = 0.15
    capital_gains_tax_rate: float = 0.15
    liquidate_at_end: bool = False

    rebalance_mode: str = "Annual"         # "None", "Annual", "Quarterly", "Threshold (5%)"
    rebalance_threshold: float = 0.05

    method: str = "Parametric Monte Carlo" # "Deterministic", "Parametric Monte Carlo", "Historical Block Bootstrap"
    n_simulations: int = 1000
    random_seed: int = 42
    bootstrap_block_months: int = 6
    scenario_key: str = "base"
    use_historical_params: bool = False


@dataclass
class SimulationResult:
    strategy_name: str
    weights: Dict[str, float]
    months: int
    dates_years: np.ndarray                # shape (n_months + 1,) years from 0 to horizon
    values_nominal: np.ndarray             # shape (n_paths, n_months + 1)
    values_real: np.ndarray                # shape (n_paths, n_months + 1)
    twr_returns: np.ndarray                # shape (n_paths, n_months)
    inflation_paths: np.ndarray            # shape (n_paths, n_months)
    contributions_monthly: np.ndarray      # shape (n_months,) nominal contributions per month
    withdrawals_nominal: np.ndarray        # shape (n_paths, n_months) nominal withdrawals actually paid
    fees_cumulative: np.ndarray            # shape (n_paths,)
    taxes_cumulative: np.ndarray           # shape (n_paths,)
    rebalance_counts: np.ndarray           # shape (n_paths,)
    metrics: Dict[str, float]
    percentile_table_nominal: pd.DataFrame
    percentile_table_real: pd.DataFrame
    annual_ledger: pd.DataFrame
    wealth_waterfall: Dict[str, float]
    metadata: Dict[str, object] = field(default_factory=dict)


def normalize_weights(weights: Dict[str, float]) -> np.ndarray:
    """Convert asset weight dict into normalized numpy vector in ASSET_KEYS order."""
    arr = np.array([max(float(weights.get(k, 0.0)), 0.0) for k in ASSET_KEYS], dtype=float)
    total = arr.sum()
    if total <= 0:
        raise ValueError("Portfolio weights must sum to a positive value.")
    return arr / total


def build_return_parameters(
    config: SimulationConfig,
    historical_returns: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (mu_annual_arith, vol_annual, corr_matrix, inflation_annual) adjusted for active scenario."""
    scenario: MacroScenario = MACRO_SCENARIOS.get(config.scenario_key, MACRO_SCENARIOS["base"])

    if config.use_historical_params and historical_returns is not None:
        asset_rets = historical_returns[ASSET_KEYS]
        mu_base = asset_rets.mean().values * 12.0
        vol_base = asset_rets.std(ddof=1).values * np.sqrt(12.0)
        corr = asset_rets.corr().values.copy()
    else:
        mu_base = np.array([ASSET_CLASSES[k].expected_return for k in ASSET_KEYS], dtype=float)
        vol_base = np.array([ASSET_CLASSES[k].volatility for k in ASSET_KEYS], dtype=float)
        corr = np.array(DEFAULT_CORRELATION_MATRIX, dtype=float)

    # Apply macro scenario shifts
    mu_adj = np.array(
        [mu_base[i] + scenario.return_shifts.get(k, 0.0) for i, k in enumerate(ASSET_KEYS)],
        dtype=float,
    )
    vol_adj = np.array(
        [max(vol_base[i] * scenario.vol_multipliers.get(k, 1.0), 0.002) for i, k in enumerate(ASSET_KEYS)],
        dtype=float,
    )
    inflation_adj = max(config.inflation_rate + scenario.inflation_shift, -0.02)

    # Ensure PSD correlation matrix for numerical stability
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-6)
    corr_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(corr_psd))
    corr_psd = corr_psd / np.outer(d, d)

    return mu_adj, vol_adj, corr_psd, inflation_adj


def generate_market_draws(
    config: SimulationConfig,
    historical_returns: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate correlated monthly asset return draws and inflation draws.

    Using common random numbers across strategies ensures apples-to-apples comparisons.
    Returns:
        asset_returns: shape (n_paths, n_months, n_assets)
        inflation_draws: shape (n_paths, n_months)
    """
    n_months = int(config.horizon_years * 12)
    n_assets = len(ASSET_KEYS)
    scenario: MacroScenario = MACRO_SCENARIOS.get(config.scenario_key, MACRO_SCENARIOS["base"])
    mu_ann, vol_ann, corr, infl_ann = build_return_parameters(config, historical_returns)

    if config.method == "Deterministic":
        n_paths = 1
        mu_monthly = (1.0 + mu_ann) ** (1.0 / 12.0) - 1.0
        # Geometric expected drift aligns with volatility-dragged median: E[log(1+r)] = mu - 0.5*sigma^2
        # Deterministic uses expected arithmetic->compound monthly rate
        asset_returns = np.tile(mu_monthly, (n_paths, n_months, 1))
        infl_monthly = (1.0 + infl_ann) ** (1.0 / 12.0) - 1.0
        inflation_draws = np.full((n_paths, n_months), infl_monthly)
    elif config.method == "Historical Block Bootstrap":
        if historical_returns is None or len(historical_returns) < 12:
            raise ValueError("Historical returns DataFrame with >= 12 months is required for bootstrap.")
        n_paths = int(config.n_simulations)
        rng = np.random.default_rng(config.random_seed)
        hist_assets = historical_returns[ASSET_KEYS].values
        hist_infl = (
            historical_returns["inflation"].values
            if "inflation" in historical_returns.columns
            else np.full(len(hist_assets), (1.0 + infl_ann) ** (1.0 / 12.0) - 1.0)
        )
        # Apply scenario shifts on top of historical draws
        shift_m = np.array([scenario.return_shifts.get(k, 0.0) / 12.0 for k in ASSET_KEYS])
        infl_shift_m = scenario.inflation_shift / 12.0

        n_hist = len(hist_assets)
        block_len = max(1, min(int(config.bootstrap_block_months), n_hist))
        n_blocks = int(np.ceil(n_months / block_len))
        max_start = n_hist - block_len

        starts = rng.integers(0, max_start + 1, size=(n_paths, n_blocks))
        offsets = np.arange(block_len)[None, None, :]
        idx = (starts[:, :, None] + offsets).reshape(n_paths, -1)[:, :n_months]

        asset_returns = hist_assets[idx] + shift_m[None, None, :]
        inflation_draws = np.clip(hist_infl[idx] + infl_shift_m, -0.02, 0.04)
    else:
        # Parametric Multivariate Log-Normal Monte Carlo (guarantees gross return > -100%)
        n_paths = int(config.n_simulations)
        rng = np.random.default_rng(config.random_seed)
        # Convert annual arithmetic return & volatility to monthly log-normal parameters
        sigma_m = vol_ann / np.sqrt(12.0)
        cov_m = np.outer(sigma_m, sigma_m) * corr
        chol = np.linalg.cholesky(cov_m)

        # Log-return drift so E[exp(r_log)] = 1 + mu_annual/12 (exact moment match)
        mu_m_simple = np.log1p(mu_ann) / 12.0
        mu_log = mu_m_simple - 0.5 * (sigma_m ** 2)

        z = rng.standard_normal((n_paths, n_months, n_assets))
        log_rets = mu_log[None, None, :] + z @ chol.T
        asset_returns = np.expm1(log_rets)
        asset_returns = np.clip(asset_returns, -0.55, 0.65)

        # Slight stochastic inflation around mean
        infl_m = (1.0 + infl_ann) ** (1.0 / 12.0) - 1.0
        infl_sigma_m = 0.008 / np.sqrt(12.0)
        inflation_draws = np.clip(
            rng.normal(loc=infl_m, scale=infl_sigma_m, size=(n_paths, n_months)),
            -0.015,
            0.03,
        )

    # Apply Year-1 crisis shock override if specified by macro scenario
    if scenario.shock_first_year:
        shock_months = min(12, n_months)
        for i, k in enumerate(ASSET_KEYS):
            if k in scenario.shock_first_year:
                target_yr = scenario.shock_first_year[k]
                target_m = (1.0 + target_yr) ** (1.0 / 12.0) - 1.0
                base_mu_m = float(np.mean(asset_returns[:, :shock_months, i]))
                asset_returns[:, :shock_months, i] = asset_returns[:, :shock_months, i] - base_mu_m + target_m

    return asset_returns, inflation_draws


def _build_percentile_table(dates_years: np.ndarray, values: np.ndarray) -> pd.DataFrame:
    """Build annual percentile band DataFrame from (n_paths, n_months + 1) value array."""
    pcts = [5, 10, 25, 50, 75, 90, 95]
    # Sample at integer years (every 12 months)
    idx = np.arange(0, values.shape[1], 12)
    if idx[-1] != values.shape[1] - 1:
        idx = np.append(idx, values.shape[1] - 1)
    sampled = values[:, idx]
    data = {"year": dates_years[idx]}
    for p in pcts:
        data[f"P{p}"] = np.percentile(sampled, p, axis=0)
    data["Mean"] = np.mean(sampled, axis=0)
    return pd.DataFrame(data)


def simulate_portfolio(
    strategy_name: str,
    weights_dict: Dict[str, float],
    config: SimulationConfig,
    historical_returns: Optional[pd.DataFrame] = None,
    precomputed_draws: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> SimulationResult:
    """Run vectorized multi-asset simulation with fees, taxes, SIP, SWP, inflation & rebalancing."""
    w_target = normalize_weights(weights_dict)
    if precomputed_draws is None:
        asset_returns, infl_draws = generate_market_draws(config, historical_returns)
    else:
        asset_returns, infl_draws = precomputed_draws

    n_paths, n_months, n_assets = asset_returns.shape
    dates_years = np.arange(n_months + 1, dtype=float) / 12.0

    # Per-asset annual expense ratio + portfolio advisory fee -> exact monthly drag
    expense_ratios = np.array([ASSET_CLASSES[k].expense_ratio for k in ASSET_KEYS], dtype=float)
    annual_fee_per_asset = expense_ratios + float(config.advisory_fee)
    fee_rate_m = 1.0 - (1.0 - np.clip(annual_fee_per_asset, 0.0, 0.25)) ** (1.0 / 12.0)

    # Annual dividend/interest yield taxed at dividend_tax_rate
    div_yields = np.array([ASSET_CLASSES[k].dividend_yield for k in ASSET_KEYS], dtype=float)
    div_yield_m = div_yields / 12.0
    div_tax_rate = float(np.clip(config.dividend_tax_rate, 0.0, 0.60))
    cg_tax_rate = float(np.clip(config.capital_gains_tax_rate, 0.0, 0.60))

    # Track per-asset holdings and average cost basis across all paths (vectorized!)
    holdings = np.zeros((n_paths, n_assets), dtype=float)
    basis = np.zeros((n_paths, n_assets), dtype=float)
    holdings[:] = config.initial_capital * w_target[None, :]
    basis[:] = config.initial_capital * w_target[None, :]

    values_nom = np.zeros((n_paths, n_months + 1), dtype=float)
    values_nom[:, 0] = config.initial_capital
    cum_infl = np.ones((n_paths, n_months + 1), dtype=float)

    twr_returns = np.zeros((n_paths, n_months), dtype=float)
    contrib_schedule = np.zeros(n_months, dtype=float)
    withdrawals_nom = np.zeros((n_paths, n_months), dtype=float)

    fees_cum = np.zeros(n_paths, dtype=float)
    taxes_cum = np.zeros(n_paths, dtype=float)
    rebal_counts = np.zeros(n_paths, dtype=float)

    # Annual tracking accumulators for the cashflow ledger
    year_fees = np.zeros((n_paths, config.horizon_years), dtype=float)
    year_taxes = np.zeros((n_paths, config.horizon_years), dtype=float)
    year_contrib = np.zeros(config.horizon_years, dtype=float)
    year_withdraw = np.zeros((n_paths, config.horizon_years), dtype=float)

    contrib_months = int(min(config.contribution_years, config.horizon_years) * 12)
    rebal_mode = config.rebalance_mode
    threshold = float(config.rebalance_threshold)

    # Also track zero-friction gross value for wealth waterfall comparison (median path approximation)
    gross_holdings = holdings.copy()

    for t in range(n_months):
        yr_idx = t // 12
        r_t = asset_returns[:, t, :]
        cum_infl[:, t + 1] = cum_infl[:, t] * (1.0 + infl_draws[:, t])

        # --- Step 1: Monthly market return (pre-fee, pre-tax) ---
        start_total = holdings.sum(axis=1)
        holdings = holdings * (1.0 + r_t)
        gross_holdings = gross_holdings * (1.0 + r_t)

        # --- Step 2: Expense ratio & advisory fees ---
        fee_amt = holdings * fee_rate_m[None, :]
        holdings = np.maximum(holdings - fee_amt, 0.0)
        fees_month = fee_amt.sum(axis=1)
        fees_cum += fees_month
        year_fees[:, yr_idx] += fees_month

        # --- Step 3: Income / dividend tax drag ---
        # Dividend income is embedded in total return; tax takes dividend_tax_rate * yield * holding
        div_tax = holdings * div_yield_m[None, :] * div_tax_rate
        holdings = np.maximum(holdings - div_tax, 0.0)
        div_tax_month = div_tax.sum(axis=1)
        taxes_cum += div_tax_month
        year_taxes[:, yr_idx] += div_tax_month

        # Pure time-weighted return for this month (net of fees & yield tax, before cashflows)
        after_return_total = holdings.sum(axis=1)
        twr_returns[:, t] = np.where(
            start_total > 1e-6,
            after_return_total / np.maximum(start_total, 1e-6) - 1.0,
            0.0,
        )

        # --- Step 4: Contributions (SIP) or Withdrawals (SWP) ---
        if t < contrib_months and config.monthly_contribution > 0:
            c_amt = config.monthly_contribution * ((1.0 + config.annual_step_up) ** yr_idx)
            contrib_schedule[t] = c_amt
            year_contrib[yr_idx] += c_amt
            holdings += c_amt * w_target[None, :]
            basis += c_amt * w_target[None, :]
            gross_holdings += c_amt * w_target[None, :]
        elif t >= contrib_months and config.monthly_withdrawal > 0:
            # Inflation-adjusted withdrawal target in nominal dollars
            w_req = config.monthly_withdrawal * cum_infl[:, t + 1]
            gross_tot = gross_holdings.sum(axis=1)
            gross_scale = np.where(gross_tot > 1e-6, np.maximum(0.0, (gross_tot - w_req) / np.maximum(gross_tot, 1e-6)), 0.0)
            gross_holdings = gross_holdings * gross_scale[:, None]

            curr_tot = holdings.sum(axis=1)
            actual_w = np.minimum(w_req, curr_tot)
            withdrawals_nom[:, t] = actual_w
            year_withdraw[:, yr_idx] += actual_w

            # Proportional sale across assets with capital gains tax
            sell_frac = np.where(curr_tot > 1e-6, actual_w / np.maximum(curr_tot, 1e-6), 0.0)
            sold_val = holdings * sell_frac[:, None]
            sold_basis = basis * sell_frac[:, None]
            realized_gain = np.maximum(sold_val - sold_basis, 0.0)
            cg_tax = realized_gain * cg_tax_rate
            cg_tax_tot = cg_tax.sum(axis=1)

            holdings = np.maximum(holdings - sold_val - cg_tax, 0.0)
            basis = np.maximum(basis - sold_basis, 0.0)
            taxes_cum += cg_tax_tot
            year_taxes[:, yr_idx] += cg_tax_tot

        # --- Step 5: Rebalancing ---
        do_rebal_mask = np.zeros(n_paths, dtype=bool)
        if rebal_mode == "Annual" and (t + 1) % 12 == 0 and t < n_months - 1:
            do_rebal_mask[:] = True
        elif rebal_mode == "Quarterly" and (t + 1) % 3 == 0 and t < n_months - 1:
            do_rebal_mask[:] = True
        elif rebal_mode.startswith("Threshold") and t < n_months - 1:
            tot = holdings.sum(axis=1)
            valid = tot > 1e-6
            weights_curr = np.where(valid[:, None], holdings / np.maximum(tot[:, None], 1e-6), w_target[None, :])
            max_drift = np.max(np.abs(weights_curr - w_target[None, :]), axis=1)
            do_rebal_mask = valid & (max_drift >= threshold)

        if np.any(do_rebal_mask):
            idx_r = np.where(do_rebal_mask)[0]
            h_sub = holdings[idx_r]
            b_sub = basis[idx_r]
            tot_sub = h_sub.sum(axis=1, keepdims=True)
            target_val = tot_sub * w_target[None, :]
            delta = target_val - h_sub  # negative = sell, positive = buy

            sell_amt = np.maximum(-delta, 0.0)
            sell_ratio = np.where(h_sub > 1e-6, sell_amt / np.maximum(h_sub, 1e-6), 0.0)
            gain_ratio = np.where(h_sub > 1e-6, np.maximum(0.0, 1.0 - b_sub / np.maximum(h_sub, 1e-6)), 0.0)
            rebal_gain = sell_amt * gain_ratio
            rebal_tax = rebal_gain * cg_tax_rate
            rebal_tax_tot = rebal_tax.sum(axis=1)

            # Reduce basis on sold lots, increase basis on purchased lots, deduct tax proportionally
            new_tot = np.maximum(tot_sub.squeeze(1) - rebal_tax_tot, 0.0)
            holdings[idx_r] = new_tot[:, None] * w_target[None, :]
            # Update basis: remaining basis after selling + new cash reinvested into underweight assets
            remaining_basis = b_sub * (1.0 - sell_ratio)
            buy_amt = np.maximum(delta, 0.0)
            buy_total = np.maximum(buy_amt.sum(axis=1, keepdims=True), 1e-9)
            net_buy_scale = np.minimum(1.0, np.maximum(0.0, sell_amt.sum(axis=1, keepdims=True) - rebal_tax_tot[:, None]) / buy_total)
            basis[idx_r] = remaining_basis + buy_amt * net_buy_scale

            taxes_cum[idx_r] += rebal_tax_tot
            year_taxes[idx_r, yr_idx] += rebal_tax_tot
            rebal_counts[idx_r] += 1.0

        values_nom[:, t + 1] = holdings.sum(axis=1)

    # Optional terminal capital gains liquidation tax
    if config.liquidate_at_end and cg_tax_rate > 0:
        term_gain = np.maximum(holdings - basis, 0.0)
        term_tax = term_gain * cg_tax_rate
        term_tax_tot = term_tax.sum(axis=1)
        values_nom[:, -1] = np.maximum(values_nom[:, -1] - term_tax_tot, 0.0)
        taxes_cum += term_tax_tot
        year_taxes[:, -1] += term_tax_tot

    values_real = values_nom / cum_infl
    gross_end_nom = gross_holdings.sum(axis=1)

    total_contrib = float(contrib_schedule.sum())
    total_withdraw_med = float(np.median(withdrawals_nom.sum(axis=1)))
    fees_med = float(np.median(fees_cum))
    taxes_med = float(np.median(taxes_cum))

    metrics = compute_path_metrics(
        twr_returns=twr_returns,
        values_nominal=values_nom,
        values_real=values_real,
        risk_free_annual=config.risk_free_rate,
        goal_amount=config.goal_amount,
        goal_in_real_terms=config.goal_in_real_terms,
        total_contributions=total_contrib,
        total_withdrawals=total_withdraw_med,
        total_fees_median=fees_med,
        total_taxes_median=taxes_med,
    )

    pct_nom = _build_percentile_table(dates_years, values_nom)
    pct_real = _build_percentile_table(dates_years, values_real)

    # Year-by-year median/P10/P90 ledger
    ledger_rows = []
    for y in range(config.horizon_years):
        m_end = (y + 1) * 12
        ledger_rows.append(
            {
                "Year": y + 1,
                "Contributions": float(year_contrib[y]),
                "Withdrawals (Med)": float(np.median(year_withdraw[:, y])),
                "Fees (Med)": float(np.median(year_fees[:, y])),
                "Taxes (Med)": float(np.median(year_taxes[:, y])),
                "Nominal P10": float(np.percentile(values_nom[:, m_end], 10)),
                "Nominal Median": float(np.percentile(values_nom[:, m_end], 50)),
                "Nominal P90": float(np.percentile(values_nom[:, m_end], 90)),
                "Real Median": float(np.percentile(values_real[:, m_end], 50)),
                "Inflation Factor": float(np.median(cum_infl[:, m_end])),
            }
        )
    annual_ledger = pd.DataFrame(ledger_rows)

    # Median Wealth Waterfall (Initial + Contributions + Gross Market Growth - Fees - Taxes - Withdrawals - Inflation)
    med_end_nom = float(metrics["ending_nominal_median"])
    med_end_real = float(metrics["ending_real_median"])
    med_gross_end = float(np.median(gross_end_nom))
    gross_growth_med = max(med_gross_end - config.initial_capital - total_contrib + total_withdraw_med, 0.0)
    # Use residual-reconciled fee+tax drag visually while reporting exact medians
    wealth_waterfall = {
        "Initial Capital": float(config.initial_capital),
        "Total Contributions": total_contrib,
        "Gross Market Growth": gross_growth_med,
        "Fee Drag": -fees_med,
        "Tax Drag": -taxes_med,
        "Withdrawals": -total_withdraw_med,
        "Net Nominal Median": med_end_nom,
        "Inflation Erosion": -(med_end_nom - med_end_real),
        "Net Real Median": med_end_real,
    }

    return SimulationResult(
        strategy_name=strategy_name,
        weights={k: float(w_target[i]) for i, k in enumerate(ASSET_KEYS)},
        months=n_months,
        dates_years=dates_years,
        values_nominal=values_nom,
        values_real=values_real,
        twr_returns=twr_returns,
        inflation_paths=infl_draws,
        contributions_monthly=contrib_schedule,
        withdrawals_nominal=withdrawals_nom,
        fees_cumulative=fees_cum,
        taxes_cumulative=taxes_cum,
        rebalance_counts=rebal_counts,
        metrics=metrics,
        percentile_table_nominal=pct_nom,
        percentile_table_real=pct_real,
        annual_ledger=annual_ledger,
        wealth_waterfall=wealth_waterfall,
        metadata={
            "method": config.method,
            "scenario": config.scenario_key,
            "n_paths": n_paths,
            "rebalance_mode": config.rebalance_mode,
            "avg_rebalance_events": float(np.mean(rebal_counts)),
            "use_historical_params": config.use_historical_params,
        },
    )


def compare_strategies(
    strategies: Dict[str, Dict[str, float]],
    config: SimulationConfig,
    historical_returns: Optional[pd.DataFrame] = None,
) -> Tuple[Dict[str, SimulationResult], pd.DataFrame]:
    """Simulate multiple strategies using common random draws for fair comparison."""
    draws = generate_market_draws(config, historical_returns)
    results: Dict[str, SimulationResult] = {}
    rows: List[Dict[str, object]] = []

    for name, w_dict in strategies.items():
        res = simulate_portfolio(name, w_dict, config, historical_returns, precomputed_draws=draws)
        results[name] = res
        m = res.metrics
        rows.append(
            {
                "Strategy": name,
                "Eq / FI / Gold / Cash / Alt": " / ".join(f"{res.weights[k]*100:.0f}%" for k in ASSET_KEYS),
                "Median Real Value": m["ending_real_median"],
                "P10 Real (Downside)": m["ending_real_p10"],
                "P90 Real (Upside)": m["ending_real_p90"],
                "Median Nominal Value": m["ending_nominal_median"],
                "Nominal CAGR": m["cagr_nominal_median"],
                "Ann. Volatility": m["ann_volatility_median"],
                "Sharpe Ratio": m["sharpe_median"],
                "Sortino Ratio": m["sortino_median"],
                "Median Max DD": m["max_drawdown_median"],
                "Worst 5% Max DD": m["max_drawdown_p95_worst"],
                "CVaR 95% (Real)": m["cvar_95_real"],
                "Goal Prob.": m["goal_probability"],
                "Survival Prob.": m["survival_probability"],
                "Fees (Med)": m["total_fees_median"],
                "Taxes (Med)": m["total_taxes_median"],
            }
        )

    summary_df = pd.DataFrame(rows)
    return results, summary_df


def run_stress_scenarios(
    weights_dict: Dict[str, float],
    base_config: SimulationConfig,
    historical_returns: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Evaluate a portfolio across all predefined macro stress scenarios."""
    rows = []
    for key, scenario in MACRO_SCENARIOS.items():
        cfg = SimulationConfig(**{**base_config.__dict__, "scenario_key": key})
        # Keep stress matrix fast & memory-safe on shared cloud tiers
        cfg.n_simulations = min(cfg.n_simulations, 600)
        res = simulate_portfolio(scenario.name, weights_dict, cfg, historical_returns)
        m = res.metrics
        rows.append(
            {
                "Scenario": scenario.name,
                "Description": scenario.description,
                "Median Real Value": m["ending_real_median"],
                "P10 Real": m["ending_real_p10"],
                "P90 Real": m["ending_real_p90"],
                "Nominal CAGR": m["cagr_nominal_median"],
                "Ann. Volatility": m["ann_volatility_median"],
                "Sharpe": m["sharpe_median"],
                "Median Max DD": m["max_drawdown_median"],
                "Goal Prob.": m["goal_probability"],
            }
        )
    return pd.DataFrame(rows)


def compute_static_calculator_comparison(
    weights_dict: Dict[str, float],
    config: SimulationConfig,
    historical_returns: Optional[pd.DataFrame] = None,
) -> Dict[str, float]:
    """Compare naive static single-rate calculator (no vol, fees, taxes, or inflation) vs WealthSim."""
    w = normalize_weights(weights_dict)
    mu_ann, _, _, _ = build_return_parameters(config, historical_returns)
    static_rate = float(w @ mu_ann)
    r_m = (1.0 + static_rate) ** (1.0 / 12.0) - 1.0
    n_months = int(config.horizon_years * 12)
    contrib_months = int(min(config.contribution_years, config.horizon_years) * 12)

    val = float(config.initial_capital)
    for t in range(n_months):
        yr_idx = t // 12
        val = val * (1.0 + r_m)
        if t < contrib_months and config.monthly_contribution > 0:
            val += config.monthly_contribution * ((1.0 + config.annual_step_up) ** yr_idx)
        elif t >= contrib_months and config.monthly_withdrawal > 0:
            val = max(val - config.monthly_withdrawal, 0.0)

    return {
        "static_annual_rate": static_rate,
        "static_ending_value": val,
    }


def compare_sip_vs_lump_sum(
    weights_dict: Dict[str, float],
    total_capital: float,
    spread_months: int,
    config: SimulationConfig,
    historical_returns: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compare deploying total_capital immediately (Lump Sum) vs phasing via SIP over spread_months."""
    spread = max(1, min(int(spread_months), int(config.horizon_years * 12)))
    cfg_ls = SimulationConfig(
        **{
            **config.__dict__,
            "initial_capital": total_capital,
            "monthly_contribution": 0.0,
            "annual_step_up": 0.0,
            "contribution_years": 0,
            "monthly_withdrawal": 0.0,
        }
    )
    cfg_sip = SimulationConfig(
        **{
            **config.__dict__,
            "initial_capital": 0.0,
            "monthly_contribution": total_capital / spread,
            "annual_step_up": 0.0,
            "contribution_years": spread / 12.0,
            "monthly_withdrawal": 0.0,
        }
    )
    draws = generate_market_draws(cfg_ls, historical_returns)
    res_ls = simulate_portfolio("Lump Sum (Day 1)", weights_dict, cfg_ls, historical_returns, draws)
    res_sip = simulate_portfolio(f"Phased SIP ({spread} mo)", weights_dict, cfg_sip, historical_returns, draws)

    ls_real = res_ls.values_real[:, -1]
    sip_real = res_sip.values_real[:, -1]
    win_rate_ls = float(np.mean(ls_real > sip_real))

    return pd.DataFrame(
        [
            {
                "Deployment": "Lump Sum (Day 1)",
                "Median Real Value": res_ls.metrics["ending_real_median"],
                "P10 Real (Downside)": res_ls.metrics["ending_real_p10"],
                "P90 Real (Upside)": res_ls.metrics["ending_real_p90"],
                "Median Max DD": res_ls.metrics["max_drawdown_median"],
                "Win Rate vs Other": win_rate_ls,
            },
            {
                "Deployment": f"Phased SIP ({spread} mo)",
                "Median Real Value": res_sip.metrics["ending_real_median"],
                "P10 Real (Downside)": res_sip.metrics["ending_real_p10"],
                "P90 Real (Upside)": res_sip.metrics["ending_real_p90"],
                "Median Max DD": res_sip.metrics["max_drawdown_median"],
                "Win Rate vs Other": 1.0 - win_rate_ls,
            },
        ]
    )
