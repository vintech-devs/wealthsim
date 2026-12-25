"""Currency formatting and plain-English coaching helpers for WealthSim."""
from __future__ import annotations

from typing import Dict

CURRENCIES: Dict[str, Dict[str, str]] = {
    "USD ($)": {"symbol": "$", "code": "USD", "indian_units": "0"},
    "INR (₹)": {"symbol": "₹", "code": "INR", "indian_units": "1"},
    "EUR (€)": {"symbol": "€", "code": "EUR", "indian_units": "0"},
    "GBP (£)": {"symbol": "£", "code": "GBP", "indian_units": "0"},
}


def format_money(value: float, symbol: str = "$", compact: bool = False, signed: bool = False) -> str:
    """Format a monetary value in full or compact notation (supports INR Cr/L when symbol == '₹')."""
    sign = ""
    if value < 0:
        sign = "-"
    elif signed and value > 0:
        sign = "+"
    abs_val = abs(float(value))

    if compact:
        if symbol == "₹":
            if abs_val >= 1e7:
                return f"{sign}{symbol}{abs_val / 1e7:.2f} Cr"
            if abs_val >= 1e5:
                return f"{sign}{symbol}{abs_val / 1e5:.2f} L"
            if abs_val >= 1e3:
                return f"{sign}{symbol}{abs_val / 1e3:.1f}K"
            return f"{sign}{symbol}{abs_val:,.0f}"
        if abs_val >= 1e9:
            return f"{sign}{symbol}{abs_val / 1e9:.2f}B"
        if abs_val >= 1e6:
            return f"{sign}{symbol}{abs_val / 1e6:.2f}M"
        if abs_val >= 1e3:
            return f"{sign}{symbol}{abs_val / 1e3:.1f}K"
        return f"{sign}{symbol}{abs_val:,.0f}"

    return f"{sign}{symbol}{abs_val:,.0f}"


def estimate_extra_monthly_sip(
    goal_gap: float,
    horizon_years: int,
    contribution_years: int,
    annual_real_return: float = 0.045,
) -> float:
    """Quick analytical estimate of additional monthly SIP needed to close a real goal shortfall."""
    if goal_gap <= 0 or contribution_years <= 0:
        return 0.0
    n_c = int(contribution_years * 12)
    extra_yrs = max(horizon_years - contribution_years, 0)
    r_m = (1.0 + max(annual_real_return, 0.001)) ** (1.0 / 12.0) - 1.0
    fv_per_dollar = ((1.0 + r_m) ** n_c - 1.0) / r_m
    fv_per_dollar *= (1.0 + r_m) ** (extra_yrs * 12)
    if fv_per_dollar <= 0:
        return 0.0
    return float(goal_gap / fv_per_dollar)


def describe_sharpe(sharpe: float) -> str:
    """Plain-English label for Sharpe ratio."""
    if sharpe >= 0.8:
        return "Strong risk-adjusted return"
    if sharpe >= 0.45:
        return "Solid risk-adjusted return"
    if sharpe >= 0.2:
        return "Modest reward for risk taken"
    return "Low reward relative to volatility"


def describe_goal_prob(prob: float) -> tuple[str, str]:
    """Return (label, status_color) for goal probability."""
    if prob >= 0.80:
        return "On Track", "#059669"
    if prob >= 0.60:
        return "Moderate Confidence", "#D97706"
    if prob >= 0.40:
        return "Needs Attention", "#EA580C"
    return "At Risk", "#DC2626"
