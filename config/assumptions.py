"""Asset universe, strategy presets, investor profiles, and macro scenario definitions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class AssetClass:
    key: str
    name: str
    ticker: str
    description: str
    expected_return: float      # Annualized nominal arithmetic return assumption
    volatility: float           # Annualized nominal standard deviation
    expense_ratio: float        # Annual fund expense ratio
    dividend_yield: float       # Annual cash/dividend/interest yield subject to income tax
    color: str
    optional: bool = False


ASSET_CLASSES: Dict[str, AssetClass] = {
    "equities": AssetClass(
        key="equities",
        name="Equities",
        ticker="SPY",
        description="Broad US/Global large-cap equity index (growth engine)",
        expected_return=0.102,
        volatility=0.165,
        expense_ratio=0.0009,
        dividend_yield=0.015,
        color="#2563EB",
    ),
    "fixed_income": AssetClass(
        key="fixed_income",
        name="Fixed Income",
        ticker="AGG",
        description="Investment-grade aggregate government & corporate bonds",
        expected_return=0.048,
        volatility=0.058,
        expense_ratio=0.0004,
        dividend_yield=0.042,
        color="#0D9488",
    ),
    "gold": AssetClass(
        key="gold",
        name="Gold",
        ticker="GLD",
        description="Physical gold bullion (inflation & crisis hedge)",
        expected_return=0.064,
        volatility=0.155,
        expense_ratio=0.0040,
        dividend_yield=0.000,
        color="#D97706",
    ),
    "cash": AssetClass(
        key="cash",
        name="Cash & T-Bills",
        ticker="SHV",
        description="Short-duration Treasury bills & money market liquidity",
        expected_return=0.036,
        volatility=0.012,
        expense_ratio=0.0015,
        dividend_yield=0.036,
        color="#64748B",
    ),
    "alternatives": AssetClass(
        key="alternatives",
        name="Alternatives (REITs)",
        ticker="VNQ",
        description="Real estate investment trusts & real-asset diversifier",
        expected_return=0.084,
        volatility=0.195,
        expense_ratio=0.0012,
        dividend_yield=0.038,
        color="#7C3AED",
        optional=True,
    ),
}

ASSET_KEYS: List[str] = list(ASSET_CLASSES.keys())
ASSET_NAMES: Dict[str, str] = {k: v.name for k, v in ASSET_CLASSES.items()}
ASSET_COLORS: Dict[str, str] = {k: v.color for k, v in ASSET_CLASSES.items()}

# Baseline forward-looking correlation matrix (5x5 matching ASSET_KEYS order)
DEFAULT_CORRELATION_MATRIX: List[List[float]] = [
    # Eq     FI     Gold   Cash   Alt
    [1.00,  0.08,  0.04, -0.02,  0.72],  # Equities
    [0.08,  1.00,  0.22,  0.18,  0.24],  # Fixed Income
    [0.04,  0.22,  1.00,  0.06,  0.11],  # Gold
    [-0.02, 0.18,  0.06,  1.00, -0.03],  # Cash
    [0.72,  0.24,  0.11, -0.03,  1.00],  # Alternatives (REITs)
]

# Reference strategy allocations (sum to 1.0)
STRATEGY_PRESETS: Dict[str, Dict[str, float]] = {
    "Conservative": {
        "equities": 0.20,
        "fixed_income": 0.50,
        "gold": 0.10,
        "cash": 0.15,
        "alternatives": 0.05,
    },
    "Balanced": {
        "equities": 0.50,
        "fixed_income": 0.30,
        "gold": 0.08,
        "cash": 0.05,
        "alternatives": 0.07,
    },
    "Aggressive": {
        "equities": 0.75,
        "fixed_income": 0.10,
        "gold": 0.05,
        "cash": 0.00,
        "alternatives": 0.10,
    },
}

STRATEGY_COLORS: Dict[str, str] = {
    "Conservative": "#0D9488",
    "Balanced": "#2563EB",
    "Aggressive": "#DC2626",
    "Custom": "#7C3AED",
}


@dataclass(frozen=True)
class InvestorProfile:
    name: str
    description: str
    initial_capital: float
    monthly_contribution: float
    annual_step_up: float
    horizon_years: int
    contribution_years: int
    monthly_withdrawal: float
    goal_amount: float
    goal_in_real_terms: bool
    default_strategy: str


INVESTOR_PROFILES: Dict[str, InvestorProfile] = {
    "Young Wealth Builder (SIP)": InvestorProfile(
        name="Young Wealth Builder (SIP)",
        description="Age 26, long horizon, aggressive SIP compounding toward financial independence.",
        initial_capital=25_000.0,
        monthly_contribution=1_200.0,
        annual_step_up=0.05,
        horizon_years=25,
        contribution_years=25,
        monthly_withdrawal=0.0,
        goal_amount=1_250_000.0,
        goal_in_real_terms=True,
        default_strategy="Aggressive",
    ),
    "Mid-Career Retirement Planner": InvestorProfile(
        name="Mid-Career Retirement Planner",
        description="Age 42, building retirement corpus for 18 years followed by 10 years of drawdown.",
        initial_capital=180_000.0,
        monthly_contribution=2_200.0,
        annual_step_up=0.03,
        horizon_years=28,
        contribution_years=18,
        monthly_withdrawal=4_500.0,
        goal_amount=1_500_000.0,
        goal_in_real_terms=True,
        default_strategy="Balanced",
    ),
    "Near-Retirement Income (SWP)": InvestorProfile(
        name="Near-Retirement Income (SWP)",
        description="Age 62, immediate inflation-adjusted retirement withdrawals over 25 years.",
        initial_capital=1_000_000.0,
        monthly_contribution=0.0,
        annual_step_up=0.0,
        horizon_years=25,
        contribution_years=0,
        monthly_withdrawal=3_600.0,
        goal_amount=500_000.0,
        goal_in_real_terms=True,
        default_strategy="Conservative",
    ),
    "Education / House Down Payment": InvestorProfile(
        name="Education / House Down Payment",
        description="Medium 10-year horizon balancing growth with downside protection.",
        initial_capital=50_000.0,
        monthly_contribution=1_500.0,
        annual_step_up=0.03,
        horizon_years=10,
        contribution_years=10,
        monthly_withdrawal=0.0,
        goal_amount=300_000.0,
        goal_in_real_terms=True,
        default_strategy="Balanced",
    ),
}


@dataclass(frozen=True)
class MacroScenario:
    key: str
    name: str
    description: str
    return_shifts: Dict[str, float]   # Annualized additive shift to asset expected return
    vol_multipliers: Dict[str, float] # Multiplicative shift to volatility
    inflation_shift: float            # Annualized additive shift to CPI inflation
    shock_first_year: Dict[str, float] = field(default_factory=dict)  # Optional Y1 shock return


MACRO_SCENARIOS: Dict[str, MacroScenario] = {
    "base": MacroScenario(
        key="base",
        name="Base Case",
        description="Long-run historical equilibrium returns, volatility, and inflation.",
        return_shifts={k: 0.0 for k in ASSET_KEYS},
        vol_multipliers={k: 1.0 for k in ASSET_KEYS},
        inflation_shift=0.0,
    ),
    "bull": MacroScenario(
        key="bull",
        name="Bull Market",
        description="Strong productivity growth, benign inflation, rising risk appetite.",
        return_shifts={"equities": 0.030, "fixed_income": 0.005, "gold": -0.005, "cash": -0.005, "alternatives": 0.025},
        vol_multipliers={"equities": 0.85, "fixed_income": 0.90, "gold": 0.95, "cash": 1.0, "alternatives": 0.90},
        inflation_shift=-0.005,
    ),
    "stagflation": MacroScenario(
        key="stagflation",
        name="Stagflation",
        description="Persistent high inflation, squeezed equity margins, weak bonds, resilient gold.",
        return_shifts={"equities": -0.035, "fixed_income": -0.020, "gold": 0.035, "cash": 0.015, "alternatives": -0.015},
        vol_multipliers={"equities": 1.25, "fixed_income": 1.35, "gold": 1.15, "cash": 1.1, "alternatives": 1.25},
        inflation_shift=0.030,
    ),
    "gfc_crash": MacroScenario(
        key="gfc_crash",
        name="2008-Style Crash",
        description="Severe Year-1 equity & real-estate drawdown followed by normal recovery.",
        return_shifts={"equities": 0.0, "fixed_income": 0.0, "gold": 0.0, "cash": 0.0, "alternatives": 0.0},
        vol_multipliers={"equities": 1.30, "fixed_income": 1.15, "gold": 1.15, "cash": 1.0, "alternatives": 1.35},
        inflation_shift=-0.005,
        shock_first_year={"equities": -0.37, "fixed_income": 0.05, "gold": 0.06, "cash": 0.02, "alternatives": -0.38},
    ),
    "lost_decade": MacroScenario(
        key="lost_decade",
        name="Lost Decade",
        description="Prolonged low equity returns and muted real growth across risk assets.",
        return_shifts={"equities": -0.050, "fixed_income": -0.005, "gold": 0.010, "cash": -0.005, "alternatives": -0.040},
        vol_multipliers={"equities": 1.15, "fixed_income": 1.05, "gold": 1.05, "cash": 1.0, "alternatives": 1.15},
        inflation_shift=0.005,
    ),
}

# Historical crisis episodes for named backtest replays
CRISIS_EPISODES: Dict[str, Dict[str, str]] = {
    "2008 Global Financial Crisis": {"start": "2007-10-01", "end": "2009-06-30"},
    "2011 Euro / US Downgrade": {"start": "2011-04-01", "end": "2012-03-31"},
    "2020 COVID-19 Shock": {"start": "2020-01-01", "end": "2020-12-31"},
    "2022 Inflation & Rate Hike Shock": {"start": "2022-01-01", "end": "2023-06-30"},
}

DEFAULT_ASSUMPTIONS = {
    "inflation_rate": 0.028,          # 2.8% annual baseline CPI inflation
    "risk_free_rate": 0.036,          # 3.6% annual risk-free rate (for Sharpe/Sortino)
    "advisory_fee": 0.0025,           # 0.25% annual platform/advisory fee
    "dividend_tax_rate": 0.15,        # 15% tax on annual yield/dividends
    "capital_gains_tax_rate": 0.15,   # 15% long-term capital gains tax on realized gains
    "liquidate_at_end": False,        # Whether to deduct terminal capital gains tax
    "rebalance_mode": "Annual",       # "None", "Annual", "Quarterly", "Threshold (5%)"
    "rebalance_threshold": 0.05,      # ±5% drift band for threshold rebalancing
    "n_simulations": 1000,
    "random_seed": 42,
    "bootstrap_block_months": 6,
    "use_historical_params": False,   # False = forward-looking assumptions; True = sample historical mean/cov
}
