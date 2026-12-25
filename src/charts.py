"""Reusable Plotly visualization builders for the WealthSim dashboard."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config.assumptions import ASSET_COLORS, ASSET_KEYS, ASSET_NAMES, STRATEGY_COLORS
from src.metrics import compute_drawdown_series
from src.simulation import SimulationResult

TEMPLATE = "plotly_white"
FONT_FAMILY = "Inter, Segoe UI, sans-serif"


def _base_layout(fig: go.Figure, title: str, height: int = 410) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0F172A", family=FONT_FAMILY), x=0.01),
        template=TEMPLATE,
        height=height,
        font=dict(family=FONT_FAMILY, color="#334155", size=12),
        margin=dict(l=20, r=20, t=52, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x unified",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    fig.update_xaxes(gridcolor="#E2E8F0", zeroline=False)
    fig.update_yaxes(gridcolor="#E2E8F0", zeroline=False)
    return fig


def plot_fan_chart(
    result: SimulationResult,
    use_real: bool = True,
    goal_amount: Optional[float] = None,
    static_ending_value: Optional[float] = None,
    show_sample_paths: bool = False,
    currency_symbol: str = "$",
) -> go.Figure:
    """Plot Monte Carlo percentile fan bands (P5–P95, P10–P90, P25–P75, Median)."""
    pct_df = result.percentile_table_real if use_real else result.percentile_table_nominal
    values = result.values_real if use_real else result.values_nominal
    label = "Real (Today's Purchasing Power)" if use_real else "Nominal Future Value"
    years = pct_df["year"]
    base_color = STRATEGY_COLORS.get(result.strategy_name, "#2563EB")
    sym = currency_symbol

    fig = go.Figure()

    # Optional faint individual paths
    if show_sample_paths and values.shape[0] > 1:
        n_show = min(25, values.shape[0])
        rng = np.random.default_rng(123)
        idxs = rng.choice(values.shape[0], size=n_show, replace=False)
        for i in idxs:
            fig.add_trace(
                go.Scatter(
                    x=result.dates_years,
                    y=values[i],
                    mode="lines",
                    line=dict(color="rgba(100,116,139,0.18)", width=1),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    # Outer P5-P95 band
    fig.add_trace(go.Scatter(x=years, y=pct_df["P95"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=years, y=pct_df["P5"], mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(37,99,235,0.09)",
            name="P5–P95 (90% range)", hovertemplate=f"{sym}%{{y:,.0f}}",
        )
    )
    # P10-P90 band
    fig.add_trace(go.Scatter(x=years, y=pct_df["P90"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=years, y=pct_df["P10"], mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(37,99,235,0.16)",
            name="P10–P90 (80% range)", hovertemplate=f"{sym}%{{y:,.0f}}",
        )
    )
    # P25-P75 band
    fig.add_trace(go.Scatter(x=years, y=pct_df["P75"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=years, y=pct_df["P25"], mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(37,99,235,0.25)",
            name="P25–P75 (IQR)", hovertemplate=f"{sym}%{{y:,.0f}}",
        )
    )
    # Median line
    fig.add_trace(
        go.Scatter(
            x=years, y=pct_df["P50"], mode="lines+markers",
            line=dict(color=base_color, width=3),
            marker=dict(size=4),
            name="Median (P50)", hovertemplate=f"{sym}%{{y:,.0f}}",
        )
    )
    # P10 explicit downside trace for clarity
    fig.add_trace(
        go.Scatter(
            x=years, y=pct_df["P10"], mode="lines",
            line=dict(color="#DC2626", width=1.5, dash="dash"),
            name="Downside (P10)", hovertemplate=f"{sym}%{{y:,.0f}}",
        )
    )

    if goal_amount and goal_amount > 0:
        fig.add_hline(
            y=goal_amount,
            line_dash="dot",
            line_color="#059669",
            line_width=2,
            annotation_text=f"Goal: {sym}{goal_amount:,.0f}",
            annotation_position="top left",
            annotation_font=dict(color="#059669", size=11),
        )

    if static_ending_value is not None and not use_real:
        fig.add_trace(
            go.Scatter(
                x=[years.iloc[-1]], y=[static_ending_value],
                mode="markers+text",
                marker=dict(color="#F59E0B", size=11, symbol="diamond"),
                text=["Static Calc"], textposition="top center",
                name="Static Calculator (No Drag)",
                hovertemplate=f"Static Calc: {sym}%{{y:,.0f}}",
            )
        )

    fig.update_xaxes(title="Years")
    fig.update_yaxes(title=f"Portfolio Value ({sym})", tickprefix=sym, tickformat=",.0f")
    return _base_layout(fig, f"{result.strategy_name} — Projected Wealth Probability Bands ({label})", height=420)


def plot_wealth_waterfall(waterfall: Dict[str, float], strategy_name: str, currency_symbol: str = "$") -> go.Figure:
    """Waterfall decomposition from initial capital to net real median value."""
    sym = currency_symbol
    labels = [
        "Initial Capital",
        "Contributions",
        "Gross Growth",
        "Fee Drag",
        "Tax Drag",
        "Withdrawals",
        "Net Nominal",
        "Inflation",
        "Net Real",
    ]
    values = [
        waterfall["Initial Capital"],
        waterfall["Total Contributions"],
        waterfall["Gross Market Growth"],
        waterfall["Fee Drag"],
        waterfall["Tax Drag"],
        waterfall["Withdrawals"],
        waterfall["Net Nominal Median"],
        waterfall["Inflation Erosion"],
        waterfall["Net Real Median"],
    ]
    measures = ["absolute", "relative", "relative", "relative", "relative", "relative", "total", "relative", "total"]

    fig = go.Figure(
        go.Waterfall(
            name="Wealth Bridge",
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=[f"{sym}{v:,.0f}" if abs(v) >= 1 else "" for v in values],
            textposition="outside",
            connector=dict(line=dict(color="#CBD5E1", width=1)),
            increasing=dict(marker=dict(color="#0D9488")),
            decreasing=dict(marker=dict(color="#DC2626")),
            totals=dict(marker=dict(color="#1E3A8A")),
            hovertemplate=f"%{{x}}: {sym}%{{y:,.0f}}<extra></extra>",
        )
    )
    fig.update_yaxes(title=f"Value ({sym})", tickprefix=sym, tickformat=",.0f")
    return _base_layout(fig, f"{strategy_name} — Median Wealth Bridge (Gross → Fees → Taxes → Inflation)", height=380)


def plot_strategy_comparison_lines(
    results: Dict[str, SimulationResult],
    use_real: bool = True,
    currency_symbol: str = "$",
) -> go.Figure:
    """Overlay median trajectories with shaded P10-P90 indicators for all strategies."""
    fig = go.Figure()
    sym = currency_symbol
    label = "Real" if use_real else "Nominal"
    for name, res in results.items():
        pct = res.percentile_table_real if use_real else res.percentile_table_nominal
        color = STRATEGY_COLORS.get(name, "#475569")
        fig.add_trace(
            go.Scatter(
                x=pct["year"], y=pct["P50"], mode="lines+markers",
                line=dict(color=color, width=2.8), marker=dict(size=4),
                name=f"{name} (Median)", hovertemplate=f"{name}: {sym}%{{y:,.0f}}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=pct["year"], y=pct["P10"], mode="lines",
                line=dict(color=color, width=1.2, dash="dot"),
                showlegend=False,
                hovertemplate=f"{name} P10: {sym}%{{y:,.0f}}<extra></extra>",
            )
        )
    fig.update_xaxes(title="Years")
    fig.update_yaxes(title=f"Portfolio Value — {label} ({sym})", tickprefix=sym, tickformat=",.0f")
    return _base_layout(fig, f"Strategy Comparison — Median (solid) & P10 Downside (dotted) [{label}]", height=410)


def plot_terminal_distribution(
    results: Dict[str, SimulationResult],
    use_real: bool = True,
    goal_amount: Optional[float] = None,
    currency_symbol: str = "$",
) -> go.Figure:
    """Overlaid terminal wealth histograms comparing strategy return distributions."""
    fig = go.Figure()
    sym = currency_symbol
    for name, res in results.items():
        vals = res.values_real[:, -1] if use_real else res.values_nominal[:, -1]
        color = STRATEGY_COLORS.get(name, "#475569")
        fig.add_trace(
            go.Histogram(
                x=vals,
                name=name,
                opacity=0.45,
                nbinsx=40,
                marker_color=color,
                histnorm="percent",
                hovertemplate=f"{name}<br>{sym}%{{x:,.0f}}: %{{y:.1f}}%<extra></extra>",
            )
        )
    if goal_amount and goal_amount > 0:
        fig.add_vline(
            x=goal_amount, line_dash="dash", line_color="#059669", line_width=2,
            annotation_text=f"Goal {sym}{goal_amount:,.0f}", annotation_position="top",
        )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title=f"Ending Portfolio Value ({sym})", tickprefix=sym, tickformat=",.0f")
    fig.update_yaxes(title="Frequency (%)")
    label = "Real" if use_real else "Nominal"
    return _base_layout(fig, f"Distribution of Ending Wealth ({label})", height=380)


def plot_efficient_frontier(
    cloud: pd.DataFrame,
    frontier: pd.DataFrame,
    strategy_points: Dict[str, Dict[str, float]],
) -> go.Figure:
    """Plot risk-return cloud, efficient frontier, and strategy portfolios."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cloud["volatility"], y=cloud["expected_return"],
            mode="markers",
            marker=dict(
                color=cloud["sharpe"], colorscale="Viridis", size=4, opacity=0.45,
                colorbar=dict(title="Sharpe", thickness=14),
            ),
            name="Feasible Portfolios",
            hovertemplate="Vol: %{x:.1%}<br>Return: %{y:.1%}<extra></extra>",
        )
    )
    if not frontier.empty:
        fig.add_trace(
            go.Scatter(
                x=frontier["volatility"], y=frontier["expected_return"],
                mode="lines", line=dict(color="#0F172A", width=2.5, dash="dash"),
                name="Efficient Frontier",
                hovertemplate="Frontier<br>Vol: %{x:.1%}<br>Ret: %{y:.1%}<extra></extra>",
            )
        )
    for name, pt in strategy_points.items():
        color = STRATEGY_COLORS.get(name, "#DC2626")
        fig.add_trace(
            go.Scatter(
                x=[pt["volatility"]], y=[pt["return"]],
                mode="markers+text",
                marker=dict(color=color, size=14, line=dict(color="#FFFFFF", width=2)),
                text=[name], textposition="top center",
                name=name,
                hovertemplate=f"{name}<br>Vol: %{{x:.1%}}<br>Return: %{{y:.1%}}<br>Sharpe: {pt['sharpe']:.2f}<extra></extra>",
            )
        )
    fig.update_xaxes(title="Annualized Volatility", tickformat=".1%")
    fig.update_yaxes(title="Expected Annual Return", tickformat=".1%")
    return _base_layout(fig, "Portfolio Efficient Frontier & Strategy Positioning", height=420)


def plot_allocation_donut(weights: Dict[str, float], title: str) -> go.Figure:
    """Clean donut chart for asset allocation weights."""
    labels, values, colors = [], [], []
    for k in ASSET_KEYS:
        w = weights.get(k, 0.0)
        if w > 0.001:
            labels.append(ASSET_NAMES[k])
            values.append(w * 100.0)
            colors.append(ASSET_COLORS[k])
    fig = go.Figure(
        go.Pie(
            labels=labels, values=values, hole=0.55,
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
            textinfo="label+percent", textposition="outside",
            hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0F172A"), x=0.5),
        height=290, margin=dict(l=10, r=10, t=42, b=10), showlegend=False,
        paper_bgcolor="#FFFFFF",
    )
    return fig


def plot_sample_paths_and_drawdown(
    result: SimulationResult,
    n_paths: int = 18,
    currency_symbol: str = "$",
) -> tuple[go.Figure, go.Figure]:
    """Return (sample real wealth paths figure, underwater drawdown figure)."""
    sym = currency_symbol
    twr_idx = np.concatenate([np.ones((result.twr_returns.shape[0], 1)), np.cumprod(1.0 + result.twr_returns, axis=1)], axis=1)
    dd_all = compute_drawdown_series(twr_idx)

    # Pick representative paths (worst, median, best) plus random sample
    end_vals = result.values_nominal[:, -1]
    order = np.argsort(end_vals)
    idx_worst = order[0]
    idx_med = order[len(order) // 2]
    idx_best = order[-1]

    rng = np.random.default_rng(7)
    pool = rng.choice(result.values_nominal.shape[0], size=min(n_paths, result.values_nominal.shape[0]), replace=False)

    fig_paths = go.Figure()
    for i in pool:
        fig_paths.add_trace(
            go.Scatter(
                x=result.dates_years, y=result.values_real[i],
                mode="lines", line=dict(color="rgba(100,116,139,0.28)", width=1.1),
                showlegend=False, hoverinfo="skip",
            )
        )
    fig_paths.add_trace(go.Scatter(x=result.dates_years, y=result.values_real[idx_best], mode="lines", line=dict(color="#059669", width=2.2), name="Best Path", hovertemplate=f"{sym}%{{y:,.0f}}"))
    fig_paths.add_trace(go.Scatter(x=result.dates_years, y=result.values_real[idx_med], mode="lines", line=dict(color="#2563EB", width=2.6), name="Median Path", hovertemplate=f"{sym}%{{y:,.0f}}"))
    fig_paths.add_trace(go.Scatter(x=result.dates_years, y=result.values_real[idx_worst], mode="lines", line=dict(color="#DC2626", width=2.2), name="Worst Path", hovertemplate=f"{sym}%{{y:,.0f}}"))
    fig_paths.update_xaxes(title="Years")
    fig_paths.update_yaxes(title=f"Real Portfolio Value ({sym})", tickprefix=sym, tickformat=",.0f")
    fig_paths = _base_layout(fig_paths, f"{result.strategy_name} — Simulated Real Paths (Worst / Median / Best)", height=360)

    # Drawdown percentile envelope
    dd_p50 = np.percentile(dd_all, 50, axis=0)
    dd_p10 = np.percentile(dd_all, 10, axis=0)
    dd_p05 = np.percentile(dd_all, 5, axis=0)
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=result.dates_years, y=dd_p05, mode="lines", line=dict(color="#DC2626", width=1.6, dash="dash"), name="Worst 5% Path Drawdown"))
    fig_dd.add_trace(go.Scatter(x=result.dates_years, y=dd_p10, mode="lines", line=dict(color="#F97316", width=1.8), fill="tozeroy", fillcolor="rgba(249,115,22,0.12)", name="P10 Drawdown"))
    fig_dd.add_trace(go.Scatter(x=result.dates_years, y=dd_p50, mode="lines", line=dict(color="#2563EB", width=2.2), fill="tozeroy", fillcolor="rgba(37,99,235,0.16)", name="Median Drawdown"))
    fig_dd.update_xaxes(title="Years")
    fig_dd.update_yaxes(title="Drawdown from Peak", tickformat=".0%")
    fig_dd = _base_layout(fig_dd, f"{result.strategy_name} — Underwater Drawdown Envelope", height=330)

    return fig_paths, fig_dd


def plot_goal_probability_bars(summary_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar comparison of goal achievement probability across strategies."""
    colors = [STRATEGY_COLORS.get(s, "#64748B") for s in summary_df["Strategy"]]
    fig = go.Figure(
        go.Bar(
            x=summary_df["Goal Prob."] * 100.0,
            y=summary_df["Strategy"],
            orientation="h",
            marker_color=colors,
            text=[f"{v*100:.1f}%" for v in summary_df["Goal Prob."]],
            textposition="auto",
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_xaxes(title="Goal Achievement Probability (%)", range=[0, 105])
    return _base_layout(fig, "Goal Achievement Probability by Strategy", height=290)


def plot_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Cross-asset monthly return correlation heatmap."""
    labels = [ASSET_NAMES.get(k, k) for k in corr_df.columns]
    z = corr_df.values
    fig = go.Figure(
        go.Heatmap(
            z=z, x=labels, y=labels,
            colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
            text=[[f"{val:.2f}" for val in row] for row in z],
            texttemplate="%{text}",
            textfont=dict(size=12, color="#0F172A"),
            colorbar=dict(title="Corr", thickness=14),
            hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
        )
    )
    return _base_layout(fig, "Cross-Asset Historical Return Correlation Matrix", height=370)


def plot_backtest_curves(
    wealth_df: pd.DataFrame,
    dd_df: pd.DataFrame,
    currency_symbol: str = "$",
) -> tuple[go.Figure, go.Figure]:
    """Historical backtest cumulative growth and drawdown charts."""
    sym = currency_symbol
    fig_w = go.Figure()
    fig_d = go.Figure()
    for col in wealth_df.columns:
        color = STRATEGY_COLORS.get(col, "#475569")
        fig_w.add_trace(
            go.Scatter(
                x=wealth_df.index, y=wealth_df[col], mode="lines",
                line=dict(color=color, width=2.2), name=col,
                hovertemplate=f"{col}: {sym}%{{y:,.0f}}<extra></extra>",
            )
        )
        fig_d.add_trace(
            go.Scatter(
                x=dd_df.index, y=dd_df[col], mode="lines",
                line=dict(color=color, width=1.8), name=col,
                hovertemplate=f"{col}: %{{y:.1%}}<extra></extra>",
            )
        )
    fig_w.update_yaxes(title=f"Portfolio Value ({sym})", tickprefix=sym, tickformat=",.0f")
    fig_d.update_yaxes(title="Drawdown", tickformat=".0%")
    return (
        _base_layout(fig_w, "Historical Backtest — Cumulative Portfolio Growth (2005–2025)", height=390),
        _base_layout(fig_d, "Historical Backtest — Drawdowns from Peak", height=330),
    )


def plot_crisis_comparison(crisis_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing strategy total returns across historical crisis windows."""
    fig = go.Figure()
    for strat in crisis_df["Strategy"].unique():
        sub = crisis_df[crisis_df["Strategy"] == strat]
        fig.add_trace(
            go.Bar(
                x=sub["Episode"], y=sub["Total Return"] * 100.0,
                name=strat, marker_color=STRATEGY_COLORS.get(strat, "#64748B"),
                text=[f"{v*100:.1f}%" for v in sub["Total Return"]],
                textposition="outside",
                hovertemplate=f"{strat}: %{{y:.1f}}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Total Return During Window (%)")
    return _base_layout(fig, "Crisis Episode Stress Replay — Strategy Total Returns", height=380)


def plot_rolling_cagr(rolling_df: pd.DataFrame, strategy_name: str, window_years: int) -> go.Figure:
    """Rolling N-year annualized return time series."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rolling_df["end_date"], y=rolling_df["rolling_cagr"],
            mode="lines", line=dict(color=STRATEGY_COLORS.get(strategy_name, "#2563EB"), width=2.2),
            fill="tozeroy", fillcolor="rgba(37,99,235,0.12)",
            name=f"{window_years}-Yr Rolling CAGR",
            hovertemplate="%{x|%Y-%m}: %{y:.1%}<extra></extra>",
        )
    )
    fig.add_hline(y=0.0, line_color="#DC2626", line_dash="dash", line_width=1.2)
    fig.update_yaxes(title="Annualized Return", tickformat=".1%")
    return _base_layout(fig, f"{strategy_name} — Rolling {window_years}-Year Annualized Returns", height=340)


def plot_goal_gauge(goal_prob: float, strategy_name: str) -> go.Figure:
    """KPI gauge displaying goal-achievement probability."""
    pct = goal_prob * 100.0
    bar_color = "#059669" if pct >= 75 else ("#D97706" if pct >= 50 else "#DC2626")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number=dict(suffix="%", font=dict(size=32, color="#0F172A")),
            title=dict(text=f"Goal Probability<br><span style='font-size:12px;color:#64748B'>{strategy_name}</span>", font=dict(size=14)),
            gauge=dict(
                axis=dict(range=[0, 100], ticksuffix="%"),
                bar=dict(color=bar_color, thickness=0.35),
                steps=[
                    dict(range=[0, 50], color="#FEE2E2"),
                    dict(range=[50, 75], color="#FEF3C7"),
                    dict(range=[75, 100], color="#D1FAE5"),
                ],
                threshold=dict(line=dict(color="#0F172A", width=3), thickness=0.8, value=75),
            ),
        )
    )
    fig.update_layout(height=250, margin=dict(l=24, r=24, t=42, b=10), paper_bgcolor="#FFFFFF")
    return fig
