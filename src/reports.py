"""Exportable investment scenario reports: HTML, Excel workbook, CSV, and JSON assumptions."""
from __future__ import annotations

from datetime import datetime
from io import BytesIO
import json
from typing import Dict

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd

from config.assumptions import ASSET_KEYS, ASSET_NAMES
from src.simulation import SimulationConfig, SimulationResult


def build_assumptions_json(
    config: SimulationConfig,
    strategies: Dict[str, Dict[str, float]],
    source_note: str,
) -> str:
    """Serialize active simulation configuration and allocations to JSON for reproducibility."""
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "engine": "WealthSim v1.0",
        "data_source": source_note,
        "configuration": config.__dict__,
        "strategies": strategies,
    }
    return json.dumps(payload, indent=2)


def generate_html_report(
    focus_result: SimulationResult,
    comparison_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    config: SimulationConfig,
    source_note: str,
    currency_symbol: str = "$",
) -> str:
    """Generate a self-contained executive HTML Investment Scenario Report."""
    m = focus_result.metrics
    sym = currency_symbol
    goal_label = "Real (Today's Purchasing Power)" if config.goal_in_real_terms else "Nominal Future Value"
    alloc_rows = "".join(
        f"<tr><td>{ASSET_NAMES[k]}</td><td>{focus_result.weights[k]*100:.1f}%</td></tr>"
        for k in ASSET_KEYS
    )

    comp_cols = [
        ("Strategy", lambda v: str(v)),
        ("Median Real Value", lambda v: f"{sym}{v:,.0f}"),
        ("P10 Real (Downside)", lambda v: f"{sym}{v:,.0f}"),
        ("P90 Real (Upside)", lambda v: f"{sym}{v:,.0f}"),
        ("Nominal CAGR", lambda v: f"{v*100:.2f}%"),
        ("Ann. Volatility", lambda v: f"{v*100:.2f}%"),
        ("Sharpe Ratio", lambda v: f"{v:.2f}"),
        ("Median Max DD", lambda v: f"{v*100:.1f}%"),
        ("Goal Prob.", lambda v: f"{v*100:.1f}%"),
    ]
    comp_header = "".join(f"<th>{col}</th>" for col, _ in comp_cols)
    comp_body = "".join(
        "<tr>" + "".join(f"<td>{fmt(row[col])}</td>" for col, fmt in comp_cols) + "</tr>"
        for _, row in comparison_df.iterrows()
    )

    stress_cols = [
        ("Scenario", lambda v: str(v)),
        ("Median Real Value", lambda v: f"{sym}{v:,.0f}"),
        ("P10 Real", lambda v: f"{sym}{v:,.0f}"),
        ("Nominal CAGR", lambda v: f"{v*100:.2f}%"),
        ("Median Max DD", lambda v: f"{v*100:.1f}%"),
        ("Goal Prob.", lambda v: f"{v*100:.1f}%"),
    ]
    stress_header = "".join(f"<th>{col}</th>" for col, _ in stress_cols)
    stress_body = "".join(
        "<tr>" + "".join(f"<td>{fmt(row[col])}</td>" for col, fmt in stress_cols) + "</tr>"
        for _, row in stress_df.iterrows()
    )

    ledger_rows = "".join(
        f"<tr><td>{int(r['Year'])}</td><td>{sym}{r['Contributions']:,.0f}</td>"
        f"<td>{sym}{r['Withdrawals (Med)']:,.0f}</td><td>{sym}{r['Fees (Med)']:,.0f}</td>"
        f"<td>{sym}{r['Taxes (Med)']:,.0f}</td><td>{sym}{r['Nominal Median']:,.0f}</td>"
        f"<td>{sym}{r['Real Median']:,.0f}</td></tr>"
        for _, r in focus_result.annual_ledger.iterrows()
    )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>WealthSim Investment Scenario Report</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #0F172A; margin: 36px; background: #F8FAFC; line-height: 1.5; }}
  .container {{ max-width: 1080px; margin: auto; background: #FFFFFF; padding: 36px 42px; border-radius: 10px; box-shadow: 0 4px 20px rgba(15,23,42,0.08); }}
  h1 {{ color: #1E3A8A; margin-bottom: 4px; font-size: 26px; }}
  h2 {{ color: #1E293B; border-bottom: 2px solid #E2E8F0; padding-bottom: 6px; margin-top: 28px; font-size: 18px; }}
  .subtitle {{ color: #64748B; font-size: 13px; margin-bottom: 20px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 18px 0; }}
  .kpi {{ background: #F1F5F9; border-left: 4px solid #2563EB; padding: 12px 16px; border-radius: 6px; }}
  .kpi-label {{ font-size: 11px; color: #475569; text-transform: uppercase; letter-spacing: 0.4px; }}
  .kpi-value {{ font-size: 20px; font-weight: 700; color: #0F172A; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
  th {{ background: #1E3A8A; color: #FFFFFF; padding: 9px 10px; text-align: left; }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #E2E8F0; }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  .note {{ font-size: 12px; color: #475569; background: #EFF6FF; border-left: 3px solid #2563EB; padding: 10px 14px; margin-top: 16px; border-radius: 4px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
</style>
</head>
<body>
<div class="container">
  <h1>WealthSim — Investment Scenario Report</h1>
  <div class="subtitle">Generated: {timestamp} &nbsp;|&nbsp; Focus Strategy: <strong>{focus_result.strategy_name}</strong> &nbsp;|&nbsp; Engine: {config.method} ({focus_result.metadata['n_paths']} paths)</div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Median Real Value</div><div class="kpi-value">{sym}{m['ending_real_median']:,.0f}</div></div>
    <div class="kpi"><div class="kpi-label">Goal Probability ({goal_label})</div><div class="kpi-value">{m['goal_probability']*100:.1f}%</div></div>
    <div class="kpi"><div class="kpi-label">Nominal CAGR / Vol</div><div class="kpi-value">{m['cagr_nominal_median']*100:.2f}% / {m['ann_volatility_median']*100:.1f}%</div></div>
    <div class="kpi"><div class="kpi-label">Sharpe / Median Max DD</div><div class="kpi-value">{m['sharpe_median']:.2f} / {m['max_drawdown_median']*100:.1f}%</div></div>
  </div>

  <div class="two-col">
    <div>
      <h2>Key Assumptions</h2>
      <table>
        <tr><th>Parameter</th><th>Value</th></tr>
        <tr><td>Initial Capital</td><td>{sym}{config.initial_capital:,.0f}</td></tr>
        <tr><td>Monthly Contribution (SIP)</td><td>{sym}{config.monthly_contribution:,.0f} ({config.annual_step_up*100:.1f}%/yr step-up)</td></tr>
        <tr><td>Horizon / Contrib. Phase</td><td>{config.horizon_years} yrs / {config.contribution_years} yrs</td></tr>
        <tr><td>Monthly Withdrawal (SWP, Real)</td><td>{sym}{config.monthly_withdrawal:,.0f}</td></tr>
        <tr><td>Goal Target</td><td>{sym}{config.goal_amount:,.0f} ({goal_label})</td></tr>
        <tr><td>Inflation / Risk-Free Rate</td><td>{config.inflation_rate*100:.2f}% / {config.risk_free_rate*100:.2f}%</td></tr>
        <tr><td>Advisory Fee / Dividend Tax / CG Tax</td><td>{config.advisory_fee*100:.2f}% / {config.dividend_tax_rate*100:.1f}% / {config.capital_gains_tax_rate*100:.1f}%</td></tr>
        <tr><td>Rebalancing Rule</td><td>{config.rebalance_mode}</td></tr>
      </table>
    </div>
    <div>
      <h2>Focus Strategy Allocation ({focus_result.strategy_name})</h2>
      <table>
        <tr><th>Asset Class</th><th>Weight</th></tr>
        {alloc_rows}
      </table>
      <h2>Friction Drag Summary (Median Path)</h2>
      <table>
        <tr><th>Item</th><th>Amount</th></tr>
        <tr><td>Total Contributions</td><td>{sym}{m['total_contributions']:,.0f}</td></tr>
        <tr><td>Total Withdrawals</td><td>{sym}{m['total_withdrawals']:,.0f}</td></tr>
        <tr><td>Cumulative Fees</td><td>{sym}{m['total_fees_median']:,.0f}</td></tr>
        <tr><td>Cumulative Taxes</td><td>{sym}{m['total_taxes_median']:,.0f}</td></tr>
      </table>
    </div>
  </div>

  <h2>Comparative Strategy Summary</h2>
  <table><thead><tr>{comp_header}</tr></thead><tbody>{comp_body}</tbody></table>

  <h2>Macro Stress Scenario Matrix ({focus_result.strategy_name})</h2>
  <table><thead><tr>{stress_header}</tr></thead><tbody>{stress_body}</tbody></table>

  <h2>Annual Projection Schedule (Median Path — {focus_result.strategy_name})</h2>
  <table>
    <thead><tr><th>Year</th><th>Contributions</th><th>Withdrawals</th><th>Fees</th><th>Taxes</th><th>Nominal Median</th><th>Real Median</th></tr></thead>
    <tbody>{ledger_rows}</tbody>
  </table>

  <div class="note">
    <strong>Data Source & Disclaimer:</strong> {source_note}<br>
    Projections are hypothetical simulations for educational and financial planning illustration. They do not guarantee future performance or constitute individualized investment, legal, or tax advice.
  </div>
</div>
</body>
</html>
"""


def build_excel_report_bytes(
    focus_result: SimulationResult,
    comparison_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    config: SimulationConfig,
) -> bytes:
    """Create an in-memory multi-sheet Excel summary workbook for download."""
    wb = openpyxl.Workbook()
    header_fill = PatternFill("solid", fgColor="1E3A8A")
    header_font = Font(color="FFFFFF", bold=True)

    def _write_df(ws, df: pd.DataFrame, title: str):
        ws["A1"] = title
        ws["A1"].font = Font(bold=True, size=13, color="0F172A")
        for c_idx, col in enumerate(df.columns, start=1):
            cell = ws.cell(3, c_idx, col)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center")
        for r_idx, row in enumerate(df.itertuples(index=False), start=4):
            for c_idx, val in enumerate(row, start=1):
                ws.cell(r_idx, c_idx, val)
        for c_idx in range(1, ws.max_column + 1):
            col_letter = get_column_letter(c_idx)
            max_len = max(len(str(ws.cell(r, c_idx).value or "")) for r in range(1, min(ws.max_row + 1, 50)))
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 34)

    ws1 = wb.active
    ws1.title = "Strategy_Comparison"
    _write_df(ws1, comparison_df, "WealthSim — Strategy Comparison Summary")

    ws2 = wb.create_sheet("Annual_Ledger")
    _write_df(ws2, focus_result.annual_ledger, f"Annual Projection Ledger — {focus_result.strategy_name}")

    ws3 = wb.create_sheet("Percentiles_Real")
    _write_df(ws3, focus_result.percentile_table_real, f"Real Wealth Percentiles — {focus_result.strategy_name}")

    ws4 = wb.create_sheet("Stress_Scenarios")
    _write_df(ws4, stress_df, f"Macro Stress Matrix — {focus_result.strategy_name}")

    ws5 = wb.create_sheet("Assumptions")
    assump_df = pd.DataFrame([{"Parameter": k, "Value": str(v)} for k, v in config.__dict__.items()])
    _write_df(ws5, assump_df, "Active Simulation Assumptions")

    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()
