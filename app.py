"""WealthSim: Investment Strategy Simulation Engine — Cloud-Optimized & User-Friendly Streamlit Dashboard."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from config.assumptions import (
    ASSET_KEYS,
    DEFAULT_ASSUMPTIONS,
    INVESTOR_PROFILES,
    MACRO_SCENARIOS,
    STRATEGY_PRESETS,
)
from src import __version__
from src.backtest import (
    compute_rolling_window_stats,
    run_crisis_replays,
    run_historical_backtest,
)
from src.charts import (
    plot_allocation_donut,
    plot_backtest_curves,
    plot_correlation_heatmap,
    plot_crisis_comparison,
    plot_efficient_frontier,
    plot_fan_chart,
    plot_goal_gauge,
    plot_goal_probability_bars,
    plot_rolling_cagr,
    plot_sample_paths_and_drawdown,
    plot_strategy_comparison_lines,
    plot_terminal_distribution,
    plot_wealth_waterfall,
)
from src.data_pipeline import EXCEL_WORKBOOK_PATH, load_market_data, run_data_pipeline
from src.formatting import (
    CURRENCIES,
    describe_goal_prob,
    describe_sharpe,
    estimate_extra_monthly_sip,
    format_money,
)
from src.metrics import compute_portfolio_stats, generate_efficient_frontier
from src.reports import (
    build_assumptions_json,
    build_excel_report_bytes,
    generate_html_report,
)
from src.simulation import (
    SimulationConfig,
    build_return_parameters,
    compare_sip_vs_lump_sum,
    compare_strategies,
    compute_static_calculator_comparison,
    normalize_weights,
    run_stress_scenarios,
)

# ---------------------------------------------------------------------------
# Page Setup & Responsive Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="WealthSim — Investment Strategy Simulator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1420px; }
      .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 62%, #2563EB 100%);
        color: #FFFFFF; padding: 1.15rem 1.65rem; border-radius: 12px;
        margin-bottom: 0.9rem; box-shadow: 0 4px 16px rgba(15, 23, 42, 0.12);
      }
      .hero-banner h1 { margin: 0; font-size: 1.6rem; font-weight: 700; letter-spacing: -0.3px; }
      .hero-banner p { margin: 0.28rem 0 0 0; font-size: 0.92rem; color: #DBEAFE; }
      div[data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 0.78rem 0.95rem; box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
      }
      div[data-testid="stMetricLabel"] { font-size: 0.78rem; color: #475569; font-weight: 600; }
      div[data-testid="stMetricValue"] { font-size: 1.35rem; color: #0F172A; font-weight: 700; }
      .summary-card {
        background: #FFFFFF; border: 1px solid #CBD5E1; border-left: 5px solid #2563EB;
        padding: 0.95rem 1.2rem; border-radius: 8px; font-size: 0.95rem; color: #1E293B;
        margin: 0.55rem 0 0.85rem 0; line-height: 1.55;
      }
      .coach-card {
        background: #FFFBEB; border: 1px solid #FDE68A; border-left: 5px solid #D97706;
        padding: 0.85rem 1.15rem; border-radius: 8px; font-size: 0.9rem; color: #78350F;
        margin: 0.45rem 0 0.9rem 0; line-height: 1.5;
      }
      .insight-box {
        background: #EFF6FF; border-left: 4px solid #2563EB;
        padding: 0.8rem 1.1rem; border-radius: 6px; font-size: 0.89rem; color: #1E293B;
        margin: 0.55rem 0 0.9rem 0;
      }
      .badge-ok { color: #065F46; background: #D1FAE5; padding: 3px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
      .badge-warn { color: #92400E; background: #FEF3C7; padding: 3px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
      .footer {
        margin-top: 2rem; padding-top: 0.9rem; border-top: 1px solid #E2E8F0;
        color: #64748B; font-size: 0.78rem; text-align: center;
      }
      @media (max-width: 768px) {
        .hero-banner h1 { font-size: 1.28rem; }
        div[data-testid="stMetricValue"] { font-size: 1.12rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Compute Layer (Bounded for Streamlit Community Cloud RAM)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=2)
def load_disk_market_data():
    return load_market_data()


def get_active_market_data():
    if "live_market_data" in st.session_state:
        return st.session_state["live_market_data"], st.session_state.get("data_version", "live")
    return load_disk_market_data(), "disk"


def _weights_tuple(w: dict[str, float]) -> tuple[tuple[str, float], ...]:
    return tuple((k, round(float(w.get(k, 0.0)), 6)) for k in ASSET_KEYS)


def _cfg_tuple(cfg: SimulationConfig) -> tuple[tuple[str, object], ...]:
    return tuple(sorted(cfg.__dict__.items()))


@st.cache_data(show_spinner=False, max_entries=8, ttl=1800)
def cached_compare_strategies(
    cfg_items: tuple[tuple[str, object], ...],
    custom_items: tuple[tuple[str, float], ...],
    data_version: str,
    _hist_returns: pd.DataFrame,
):
    cfg = SimulationConfig(**dict(cfg_items))
    strats = dict(STRATEGY_PRESETS)
    strats["Custom"] = dict(custom_items)
    return compare_strategies(strats, cfg, _hist_returns)


@st.cache_data(show_spinner=False, max_entries=8, ttl=1800)
def cached_stress_and_static(
    cfg_items: tuple[tuple[str, object], ...],
    focus_items: tuple[tuple[str, float], ...],
    data_version: str,
    _hist_returns: pd.DataFrame,
):
    cfg = SimulationConfig(**dict(cfg_items))
    w_dict = dict(focus_items)
    stress_df = run_stress_scenarios(w_dict, cfg, _hist_returns)
    static_comp = compute_static_calculator_comparison(w_dict, cfg, _hist_returns)
    return stress_df, static_comp


@st.cache_data(show_spinner=False, max_entries=8, ttl=1800)
def cached_efficient_frontier(
    cfg_items: tuple[tuple[str, object], ...],
    data_version: str,
    _hist_returns: pd.DataFrame,
):
    cfg = SimulationConfig(**dict(cfg_items))
    mu_ann, vol_ann, corr_psd, _ = build_return_parameters(cfg, _hist_returns)
    cov_ann = (vol_ann[:, None] * vol_ann[None, :]) * corr_psd
    cloud, frontier = generate_efficient_frontier(mu_ann, cov_ann, cfg.risk_free_rate, n_samples=2000)
    return mu_ann, cov_ann, cloud, frontier


@st.cache_data(show_spinner=False, max_entries=6, ttl=1800)
def cached_backtest_bundle(
    custom_items: tuple[tuple[str, float], ...],
    bt_capital: float,
    bt_rebal: bool,
    advisory_fee: float,
    data_version: str,
    _hist_returns: pd.DataFrame,
):
    strats = dict(STRATEGY_PRESETS)
    strats["Custom"] = dict(custom_items)
    wealth_df, dd_df, bt_sum = run_historical_backtest(strats, _hist_returns, bt_capital, bt_rebal, advisory_fee)
    crisis_df = run_crisis_replays(strats, _hist_returns, advisory_fee)
    return wealth_df, dd_df, bt_sum, crisis_df


@st.cache_data(show_spinner=False, max_entries=10, ttl=1800)
def cached_rolling_cagr(
    focus_items: tuple[tuple[str, float], ...],
    roll_win: int,
    advisory_fee: float,
    data_version: str,
    _hist_returns: pd.DataFrame,
):
    return compute_rolling_window_stats(dict(focus_items), _hist_returns, roll_win, advisory_fee)


@st.cache_data(show_spinner=False, max_entries=8, ttl=1800)
def cached_sip_vs_lump(
    focus_items: tuple[tuple[str, float], ...],
    deploy_amt: float,
    spread_mo: int,
    cfg_items: tuple[tuple[str, object], ...],
    data_version: str,
    _hist_returns: pd.DataFrame,
):
    cfg = SimulationConfig(**dict(cfg_items))
    return compare_sip_vs_lump_sum(dict(focus_items), deploy_amt, spread_mo, cfg, _hist_returns)


# ---------------------------------------------------------------------------
# Session State Initialization & Profile Preset Callback
# ---------------------------------------------------------------------------
DEFAULT_PROFILE_NAME = "Mid-Career Retirement Planner"


def _apply_profile_to_state(profile_name: str) -> None:
    prof = INVESTOR_PROFILES[profile_name]
    st.session_state["initial_capital"] = float(prof.initial_capital)
    st.session_state["monthly_contrib"] = float(prof.monthly_contribution)
    st.session_state["annual_step_up_pct"] = float(prof.annual_step_up * 100.0)
    st.session_state["horizon_years"] = int(prof.horizon_years)
    st.session_state["contrib_years"] = int(min(prof.contribution_years, prof.horizon_years))
    st.session_state["monthly_withdrawal"] = float(prof.monthly_withdrawal)
    st.session_state["goal_amount"] = float(prof.goal_amount)
    st.session_state["goal_in_real"] = bool(prof.goal_in_real_terms)
    st.session_state["focus_strategy"] = prof.default_strategy


def _reset_custom_allocation() -> None:
    st.session_state["w_eq"] = 50
    st.session_state["w_fi"] = 30
    st.session_state["w_gd"] = 8
    st.session_state["w_ca"] = 5
    st.session_state["w_al"] = 7


if "profile_choice" not in st.session_state:
    st.session_state["profile_choice"] = DEFAULT_PROFILE_NAME
    _apply_profile_to_state(DEFAULT_PROFILE_NAME)
if "w_eq" not in st.session_state:
    _reset_custom_allocation()
if "currency_label" not in st.session_state:
    st.session_state["currency_label"] = "USD ($)"

market_data, data_version = get_active_market_data()
hist_returns: pd.DataFrame = market_data["returns"]
market_summary: pd.DataFrame = market_data["summary"]
corr_matrix: pd.DataFrame = market_data["corr"]
source_note: str = market_data["source_note"]

# ---------------------------------------------------------------------------
# Sidebar — Simple Mode by Default, Advanced Controls On Demand
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎯 Plan Your Portfolio")

    advanced_mode = st.toggle(
        "Show Advanced Controls",
        value=False,
        help="Switch on to customize taxes, fees, rebalancing, Monte Carlo settings, custom weights & scenarios.",
    )

    currency_label = st.selectbox(
        "Display Currency",
        list(CURRENCIES.keys()),
        key="currency_label",
        help="Changes the currency symbol and compact formatting (e.g. $1.2M or ₹1.2 Cr).",
    )
    sym = CURRENCIES[currency_label]["symbol"]

    profile_choice = st.selectbox(
        "Start From an Investor Profile",
        list(INVESTOR_PROFILES.keys()),
        key="profile_choice",
        on_change=lambda: _apply_profile_to_state(st.session_state["profile_choice"]),
        help="Loads realistic example numbers instantly. Edit any field freely below.",
    )
    prof = INVESTOR_PROFILES[profile_choice]
    st.caption(prof.description)

    with st.expander("💰 Your Money & Goal", expanded=True):
        initial_capital = st.number_input(
            f"Starting Amount ({sym})",
            min_value=0.0, max_value=500_000_000.0, step=5_000.0,
            key="initial_capital",
            help="Amount you already have invested today.",
        )
        monthly_contrib = st.number_input(
            f"Monthly Investment / SIP ({sym})",
            min_value=0.0, max_value=5_000_000.0, step=100.0,
            key="monthly_contrib",
            help="Recurring monthly amount you plan to invest.",
        )
        horizon_years = st.slider(
            "Time Horizon (Years)",
            min_value=3, max_value=45, key="horizon_years",
            help="Total number of years to simulate.",
        )
        # Keep contribution phase bounded when horizon shrinks
        if st.session_state["contrib_years"] > horizon_years:
            st.session_state["contrib_years"] = horizon_years

        goal_amount = st.number_input(
            f"Target Financial Goal ({sym})",
            min_value=0.0, max_value=1_000_000_000.0, step=25_000.0,
            key="goal_amount",
            help="Set to 0 to focus purely on wealth growth without a target.",
        )
        if advanced_mode:
            annual_step_up = st.slider(
                "Annual SIP Step-Up (%)",
                min_value=0.0, max_value=15.0, step=0.5, key="annual_step_up_pct",
                help="Increase monthly contributions automatically every year (e.g. matching salary raises).",
            ) / 100.0
            contrib_years = st.slider(
                "Contribution Phase (Years)",
                min_value=0, max_value=horizon_years, key="contrib_years",
                help="After this year, monthly contributions stop and withdrawals begin.",
            )
            monthly_withdrawal = st.number_input(
                f"Monthly Withdrawal / SWP ({sym}, Today's Value)",
                min_value=0.0, max_value=5_000_000.0, step=100.0, key="monthly_withdrawal",
                help="Automatically adjusted upward for inflation each year.",
            )
            goal_in_real = st.toggle(
                "Goal Measured in Today's Purchasing Power",
                key="goal_in_real",
                help="Recommended: ensures inflation doesn't erode what your target can actually buy.",
            )
        else:
            annual_step_up = float(st.session_state["annual_step_up_pct"]) / 100.0
            contrib_years = int(st.session_state["contrib_years"])
            monthly_withdrawal = float(st.session_state["monthly_withdrawal"])
            goal_in_real = bool(st.session_state["goal_in_real"])

    # Defaults for non-advanced mode
    include_alts = True
    sim_method = "Parametric Monte Carlo"
    scenario_key = "base"
    use_hist_params = False
    n_sims = 800
    bootstrap_block = DEFAULT_ASSUMPTIONS["bootstrap_block_months"]
    random_seed = 42
    inflation_rate = DEFAULT_ASSUMPTIONS["inflation_rate"]
    risk_free_rate = DEFAULT_ASSUMPTIONS["risk_free_rate"]
    advisory_fee = DEFAULT_ASSUMPTIONS["advisory_fee"]
    div_tax = DEFAULT_ASSUMPTIONS["dividend_tax_rate"]
    cg_tax = DEFAULT_ASSUMPTIONS["capital_gains_tax_rate"]
    liquidate_end = False
    rebal_mode = DEFAULT_ASSUMPTIONS["rebalance_mode"]

    if advanced_mode:
        with st.expander("🧩 Custom Asset Allocation", expanded=False):
            include_alts = st.toggle("Include Alternatives (REITs)", value=True)
            w_eq = st.slider("Equities (SPY) %", 0, 100, step=5, key="w_eq")
            w_fi = st.slider("Fixed Income (AGG) %", 0, 100, step=5, key="w_fi")
            w_gd = st.slider("Gold (GLD) %", 0, 100, step=5, key="w_gd")
            w_ca = st.slider("Cash & T-Bills (SHV) %", 0, 100, step=5, key="w_ca")
            w_al = st.slider("Alternatives (VNQ) %", 0, 100, step=5, key="w_al") if include_alts else 0
            raw_total = w_eq + w_fi + w_gd + w_ca + w_al
            if raw_total == 100:
                st.markdown("<span class='badge-ok'>Total: 100% — Ready</span>", unsafe_allow_html=True)
            elif raw_total == 0:
                st.error("Choose at least one asset class above 0%.")
            else:
                st.markdown(
                    f"<span class='badge-warn'>Total: {raw_total}% — Auto-scaled to 100%</span>",
                    unsafe_allow_html=True,
                )
            st.button("Reset Custom Mix to Balanced", on_click=_reset_custom_allocation, width="stretch")

        with st.expander("🎲 Simulation Engine & Scenarios", expanded=False):
            sim_method = st.selectbox(
                "Simulation Method",
                ["Parametric Monte Carlo", "Historical Block Bootstrap", "Deterministic"],
                index=0,
                help="Monte Carlo uses forward-looking assumptions; Block Bootstrap resamples historical 2005–2025 blocks.",
            )
            scenario_options = {s.name: k for k, s in MACRO_SCENARIOS.items()}
            scenario_label = st.selectbox("Market Regime / Stress Scenario", list(scenario_options.keys()), index=0)
            scenario_key = scenario_options[scenario_label]
            use_hist_params = st.toggle(
                "Use 2005–2025 Sample Returns & Volatility",
                value=False,
                help="Off = forward-looking assumptions; On = historical averages from the dataset.",
            )
            n_sims = st.slider(
                "Simulation Paths", 200, 2400, 800, 200,
                help="Higher values smooth percentile estimates (800–1,200 is fast and accurate).",
            )
            bootstrap_block = st.slider("Bootstrap Block Length (Months)", 1, 24, DEFAULT_ASSUMPTIONS["bootstrap_block_months"])
            random_seed = st.number_input("Random Seed", min_value=0, max_value=999_999, value=42, step=1)

        with st.expander("🏦 Inflation, Fees, Taxes & Rebalancing", expanded=False):
            inflation_rate = st.slider("Expected Inflation (%/yr)", 0.0, 10.0, 2.8, 0.1) / 100.0
            risk_free_rate = st.slider("Risk-Free Rate (%/yr)", 0.0, 8.0, 3.6, 0.1) / 100.0
            advisory_fee = st.slider("Advisory / Platform Fee (%/yr)", 0.0, 2.5, 0.25, 0.05) / 100.0
            div_tax = st.slider("Dividend / Interest Tax (%)", 0.0, 40.0, 15.0, 1.0) / 100.0
            cg_tax = st.slider("Capital Gains Tax (%)", 0.0, 40.0, 15.0, 1.0) / 100.0
            liquidate_end = st.toggle("Deduct Terminal Liquidation Tax", value=False)
            rebal_mode = st.selectbox("Rebalancing Rule", ["Annual", "Quarterly", "Threshold (5%)", "None"], index=0)

        with st.expander("🔄 Market Data Source", expanded=False):
            st.caption(source_note)
            if st.button("Refresh Live Yahoo Finance Data", width="stretch"):
                with st.spinner("Fetching live prices from Yahoo Finance..."):
                    refreshed = run_data_pipeline(live=True, persist=False)
                    st.session_state["live_market_data"] = refreshed
                    st.session_state["data_version"] = f"live-{pd.Timestamp.now().value}"
                st.success("Market data refreshed for this session.")
                st.rerun()
    else:
        w_eq = int(st.session_state["w_eq"])
        w_fi = int(st.session_state["w_fi"])
        w_gd = int(st.session_state["w_gd"])
        w_ca = int(st.session_state["w_ca"])
        w_al = int(st.session_state["w_al"])
        raw_total = w_eq + w_fi + w_gd + w_ca + w_al
        st.info("Using smart defaults: **Annual rebalancing**, **2.8% inflation**, **0.25% advisory fee**, **800 simulations**. Toggle *Advanced Controls* above to customize.")

if raw_total == 0:
    custom_raw = dict(STRATEGY_PRESETS["Balanced"])
else:
    custom_raw = {
        "equities": w_eq / raw_total,
        "fixed_income": w_fi / raw_total,
        "gold": w_gd / raw_total,
        "cash": w_ca / raw_total,
        "alternatives": w_al / raw_total,
    }

# ---------------------------------------------------------------------------
# Assemble Config & Header
# ---------------------------------------------------------------------------
strategies = dict(STRATEGY_PRESETS)
strategies["Custom"] = custom_raw

config = SimulationConfig(
    initial_capital=initial_capital,
    monthly_contribution=monthly_contrib,
    annual_step_up=annual_step_up,
    horizon_years=horizon_years,
    contribution_years=contrib_years,
    monthly_withdrawal=monthly_withdrawal,
    goal_amount=goal_amount,
    goal_in_real_terms=goal_in_real,
    inflation_rate=inflation_rate,
    risk_free_rate=risk_free_rate,
    advisory_fee=advisory_fee,
    dividend_tax_rate=div_tax,
    capital_gains_tax_rate=cg_tax,
    liquidate_at_end=liquidate_end,
    rebalance_mode=rebal_mode,
    method=sim_method,
    n_simulations=n_sims,
    random_seed=int(random_seed),
    bootstrap_block_months=bootstrap_block,
    scenario_key=scenario_key,
    use_historical_params=use_hist_params,
)

st.markdown(
    """
    <div class="hero-banner">
      <h1>WealthSim: Investment Strategy Simulator</h1>
      <p>Explore realistic portfolio outcomes with volatility, inflation, fees, taxes, rebalancing, and goal-success probabilities.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("👋 New to WealthSim? Quick 3-Step Guide", expanded=False):
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown("**1. Pick a starting point**\nChoose an *Investor Profile* in the sidebar, then adjust your starting amount, monthly SIP, horizon, and target goal.")
    with g2:
        st.markdown("**2. Compare risk levels**\nSwitch between **Conservative**, **Balanced**, **Aggressive**, or **Custom** below to see how upsides and downturns shift.")
    with g3:
        st.markdown("**3. Export or stress-test**\nCheck *Stress Tests* and *Historical Backtest*, then download an executive HTML report or Excel workbook in *Reports & Export*.")

# Guard empty funding edge case cleanly
if initial_capital <= 0 and monthly_contrib <= 0:
    st.warning("Enter a **Starting Amount** or **Monthly Investment (SIP)** greater than 0 in the sidebar to run your simulation.")
    st.stop()

# Toolbar
tcol1, tcol2, tcol3 = st.columns([2.2, 1.4, 2.4])
with tcol1:
    focus_options = list(strategies.keys())
    if st.session_state.get("focus_strategy") not in focus_options:
        st.session_state["focus_strategy"] = prof.default_strategy
    focus_strategy = st.selectbox(
        "Portfolio Strategy to Inspect",
        focus_options,
        key="focus_strategy",
        help="Conservative = lower risk/bonds, Balanced = 50/30 mix, Aggressive = growth/equities, Custom = your sliders.",
    )
with tcol2:
    display_real = st.radio(
        "Show Values In",
        ["Today's Money (Real)", "Future Money (Nominal)"],
        horizontal=True,
        help="Real removes inflation so values reflect what money can actually buy today.",
    ) == "Today's Money (Real)"
with tcol3:
    active_scenario = MACRO_SCENARIOS[scenario_key]
    st.caption(f"**Scenario:** {active_scenario.name} — {active_scenario.description}")

# Cached simulations (switching Focus Strategy or Real/Nominal is near-instant!)
cfg_key = _cfg_tuple(config)
custom_key = _weights_tuple(custom_raw)
focus_key = _weights_tuple(strategies[focus_strategy])

with st.spinner("Simulating portfolio outcomes..."):
    results_map, comp_df = cached_compare_strategies(cfg_key, custom_key, data_version, hist_returns)
    stress_df, static_comp = cached_stress_and_static(cfg_key, focus_key, data_version, hist_returns)

focus_res = results_map[focus_strategy]
m = focus_res.metrics

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_compare, tab_risk, tab_backtest, tab_ledger, tab_export = st.tabs(
    [
        "📊 Overview",
        "⚖️ Compare Strategies",
        "🌪️ Risk & Stress Tests",
        "🕰️ Historical Backtest",
        "📅 Cashflows & SIP Tool",
        "📥 Reports & Export",
    ]
)

# === TAB 1: EXECUTIVE OVERVIEW ===
with tab_overview:
    headline_val = m["ending_real_median"] if display_real else m["ending_nominal_median"]
    p10_val = m["ending_real_p10"] if display_real else m["ending_nominal_p10"]
    p90_val = m["ending_real_p90"] if display_real else m["ending_nominal_p90"]
    basis_tag = "Real" if display_real else "Nominal"
    status_label, status_color = describe_goal_prob(m["goal_probability"])

    # Plain-English Executive Summary Card
    if goal_amount > 0:
        goal_basis_words = "in today's purchasing power" if goal_in_real else "in future dollars"
        st.markdown(
            f"""
            <div class="summary-card" style="border-left-color: {status_color};">
              <strong>Bottom Line ({status_label}):</strong> With the <strong>{focus_strategy}</strong> portfolio over
              <strong>{horizon_years} years</strong>, you have a <strong>{m['goal_probability']*100:.1f}% chance</strong>
              of reaching your <strong>{format_money(goal_amount, sym, compact=True)}</strong> target ({goal_basis_words}).
              In a <em>typical</em> market you finish around <strong>{format_money(headline_val, sym, compact=True)}</strong>
              ({basis_tag}); in a <em>weak</em> (bottom 10%) market, <strong>{format_money(p10_val, sym, compact=True)}</strong>;
              in a <em>strong</em> (top 10%) market, <strong>{format_money(p90_val, sym, compact=True)}</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="summary-card">
              <strong>Capital Growth View:</strong> With the <strong>{focus_strategy}</strong> portfolio over
              <strong>{horizon_years} years</strong>, your typical ending balance is
              <strong>{format_money(headline_val, sym, compact=True)}</strong> ({basis_tag}), ranging from
              <strong>{format_money(p10_val, sym, compact=True)}</strong> (P10 downside) to
              <strong>{format_money(p90_val, sym, compact=True)}</strong> (P90 upside).
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Actionable Goal Coach if odds < 75%
    if goal_amount > 0 and m["goal_probability"] < 0.75:
        target_end = m["ending_real_median"] if goal_in_real else m["ending_nominal_median"]
        gap = max(goal_amount - target_end, 0.0)
        tips = []
        if gap > 0 and contrib_years > 0:
            extra_sip = estimate_extra_monthly_sip(gap, horizon_years, contrib_years)
            if extra_sip > 0:
                tips.append(f"increase your monthly SIP by roughly **+{format_money(extra_sip, sym, compact=True)}/month**")
        # Check if another preset gives higher goal probability
        best_alt = comp_df.sort_values("Goal Prob.", ascending=False).iloc[0]
        if best_alt["Strategy"] != focus_strategy and best_alt["Goal Prob."] > m["goal_probability"] + 0.05:
            tips.append(
                f"compare **{best_alt['Strategy']}** (raises goal probability to **{best_alt['Goal Prob.']*100:.0f}%**, with higher swings)"
            )
        tips.append("extend your time horizon by 2–4 years or review your target goal amount")
        st.warning("💡 **Ways to improve your odds:** " + " · ".join(t[0].upper() + t[1:] for t in tips) + ".")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        f"Typical Ending ({basis_tag})",
        format_money(headline_val, sym, compact=True),
        f"Downside P10: {format_money(p10_val, sym, compact=True)}",
        help="Median (50th percentile) ending wealth. Half of simulated futures end higher, half lower.",
    )
    k2.metric(
        "Goal Success Odds" if goal_amount > 0 else "Capital Survival",
        f"{m['goal_probability']*100:.1f}%" if goal_amount > 0 else f"{m['survival_probability']*100:.1f}%",
        status_label if goal_amount > 0 else "No depletion",
        help="Percentage of simulated market scenarios that meet or exceed your financial goal.",
    )
    k3.metric(
        "Annual Return (CAGR)",
        f"{m['cagr_nominal_median']*100:.2f}%",
        f"Swings: ±{m['ann_volatility_median']*100:.1f}%/yr",
        help="Time-weighted median annual growth rate (nominal, net of fees & yield taxes).",
    )
    k4.metric(
        "Sharpe Ratio",
        f"{m['sharpe_median']:.2f}",
        describe_sharpe(m["sharpe_median"]),
        help="Return earned per unit of risk above cash. Higher is better (>0.5 is solid).",
    )
    k5.metric(
        "Typical Max Drop",
        f"{m['max_drawdown_median']*100:.1f}%",
        f"Worst 5%: {m['max_drawdown_p95_worst']*100:.1f}%",
        help="Worst peak-to-trough decline along the median simulated path.",
    )

    c_main, c_side = st.columns([2.35, 1.0])
    with c_main:
        show_paths = st.checkbox("Show 25 individual sample market paths", value=False)
        goal_for_chart = goal_amount if (goal_amount > 0 and display_real == goal_in_real) else None
        st.plotly_chart(
            plot_fan_chart(
                focus_res,
                use_real=display_real,
                goal_amount=goal_for_chart,
                static_ending_value=static_comp["static_ending_value"] if not display_real else None,
                show_sample_paths=show_paths,
                currency_symbol=sym,
            ),
            width="stretch",
        )
        if goal_amount > 0 and display_real != goal_in_real:
            st.caption("ℹ️ Goal target line is hidden because *Show Values In* (Real/Nominal) differs from your goal setting.")
    with c_side:
        if goal_amount > 0:
            st.plotly_chart(plot_goal_gauge(m["goal_probability"], focus_strategy), width="stretch")
        st.plotly_chart(plot_allocation_donut(focus_res.weights, f"{focus_strategy} Mix"), width="stretch")

    static_end = static_comp["static_ending_value"]
    gap_nom = static_end - m["ending_nominal_median"]
    st.markdown(
        f"""
        <div class="insight-box">
          <strong>Why Static Calculators Mislead:</strong> A basic calculator assuming a flat
          <strong>{static_comp['static_annual_rate']*100:.2f}%/yr</strong> with zero volatility, fees, or taxes predicts
          <strong>{format_money(static_end, sym, compact=True)}</strong>. After volatility drag,
          fees (<strong>{format_money(m['total_fees_median'], sym, compact=True)}</strong>), and taxes
          (<strong>{format_money(m['total_taxes_median'], sym, compact=True)}</strong>), WealthSim's median nominal result is
          <strong>{format_money(m['ending_nominal_median'], sym, compact=True)}</strong>
          ({format_money(-gap_nom, sym, compact=True, signed=True)} vs. static) — and
          <strong>{format_money(m['ending_real_median'], sym, compact=True)}</strong> in today's purchasing power.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.plotly_chart(plot_wealth_waterfall(focus_res.wealth_waterfall, focus_strategy, currency_symbol=sym), width="stretch")

# === TAB 2: STRATEGY COMPARISON ===
with tab_compare:
    st.subheader("Side-by-Side Strategy Comparison")
    st.caption("Every portfolio is tested on the **exact same simulated market paths** for a fair apples-to-apples comparison.")

    fmt_map = {
        "Median Real Value": f"{sym}{{value:,.0f}}",
        "P10 Real (Downside)": f"{sym}{{value:,.0f}}",
        "P90 Real (Upside)": f"{sym}{{value:,.0f}}",
        "Median Nominal Value": f"{sym}{{value:,.0f}}",
        "Nominal CAGR": "{:.2%}",
        "Ann. Volatility": "{:.2%}",
        "Sharpe Ratio": "{:.2f}",
        "Sortino Ratio": "{:.2f}",
        "Median Max DD": "{:.1%}",
        "Worst 5% Max DD": "{:.1%}",
        "CVaR 95% (Real)": f"{sym}{{value:,.0f}}",
        "Goal Prob.": "{:.1%}",
        "Survival Prob.": "{:.1%}",
        "Fees (Med)": f"{sym}{{value:,.0f}}",
        "Taxes (Med)": f"{sym}{{value:,.0f}}",
    }
    # Build safe string formatters
    safe_fmt = {
        k: ((lambda v, s=sym: f"{s}{v:,.0f}") if "{value" in fmt else fmt)
        for k, fmt in fmt_map.items()
    }
    st.dataframe(comp_df.style.format(safe_fmt), width="stretch", hide_index=True)

    col_a, col_b = st.columns([1.45, 1.0])
    with col_a:
        st.plotly_chart(
            plot_strategy_comparison_lines(results_map, use_real=display_real, currency_symbol=sym),
            width="stretch",
        )
    with col_b:
        st.plotly_chart(plot_goal_probability_bars(comp_df), width="stretch")

    col_c, col_d = st.columns([1.2, 1.2])
    with col_c:
        goal_line = goal_amount if (goal_amount > 0 and display_real == goal_in_real) else None
        st.plotly_chart(
            plot_terminal_distribution(results_map, use_real=display_real, goal_amount=goal_line, currency_symbol=sym),
            width="stretch",
        )
    with col_d:
        mu_ann, cov_ann, cloud, frontier = cached_efficient_frontier(cfg_key, data_version, hist_returns)
        strat_pts = {}
        for sname, sres in results_map.items():
            w_vec = normalize_weights(sres.weights)
            r_pt, v_pt, sh_pt = compute_portfolio_stats(w_vec, mu_ann, cov_ann, risk_free_rate)
            strat_pts[sname] = {"return": r_pt, "volatility": v_pt, "sharpe": sh_pt}
        st.plotly_chart(plot_efficient_frontier(cloud, frontier, strat_pts), width="stretch")
        st.caption("Points closer to the dashed **Efficient Frontier** earn more expected return per unit of risk.")

    st.markdown("#### Target Asset Mixes")
    dcols = st.columns(4)
    for idx, (sname, sres) in enumerate(results_map.items()):
        with dcols[idx]:
            st.plotly_chart(plot_allocation_donut(sres.weights, sname), width="stretch")

# === TAB 3: RISK, PATHS & STRESS TESTS ===
with tab_risk:
    st.subheader(f"Risk, Drawdowns & Stress Tests — {focus_strategy}")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Bad-Case Ending (VaR 95%)", format_money(m["var_95_real"], sym, compact=True), "Bottom 5% threshold", help="Only 1 in 20 outcomes finish below this real value.")
    r2.metric("Severe Tail Avg (CVaR 95%)", format_money(m["cvar_95_real"], sym, compact=True), "Avg. of worst 5%", help="Average real ending balance across the worst 5% of scenarios.")
    r3.metric("Monthly VaR / CVaR", f"{m['monthly_var_95']*100:.2f}%", f"Tail avg: {m['monthly_cvar_95']*100:.2f}%")
    r4.metric("Median Recovery Time", f"{int(m['max_dd_duration_months'])} mo", f"Survival: {m['survival_probability']*100:.1f}%", help="Longest time spent below a previous peak on the median path.")

    fig_paths, fig_dd = plot_sample_paths_and_drawdown(focus_res, n_paths=18, currency_symbol=sym)
    st.plotly_chart(fig_paths, width="stretch")
    st.plotly_chart(fig_dd, width="stretch")

    st.markdown(f"#### Macro Stress Scenarios ({focus_strategy})")
    st.caption("See how your portfolio holds up under bull markets, stagflation, a 2008-style crash, or a lost decade.")
    stress_fmt = {
        "Median Real Value": lambda v, s=sym: f"{s}{v:,.0f}",
        "P10 Real": lambda v, s=sym: f"{s}{v:,.0f}",
        "P90 Real": lambda v, s=sym: f"{s}{v:,.0f}",
        "Nominal CAGR": "{:.2%}",
        "Ann. Volatility": "{:.2%}",
        "Sharpe": "{:.2f}",
        "Median Max DD": "{:.1%}",
        "Goal Prob.": "{:.1%}",
    }
    st.dataframe(stress_df.style.format(stress_fmt), width="stretch", hide_index=True)

    with st.expander("View Full Year-by-Year Percentile Table"):
        pct_tbl = focus_res.percentile_table_real if display_real else focus_res.percentile_table_nominal
        pct_fmt = {c: (lambda v, s=sym: f"{s}{v:,.0f}") for c in pct_tbl.columns if c != "year"}
        pct_fmt["year"] = "{:.0f}"
        st.dataframe(pct_tbl.style.format(pct_fmt), width="stretch", hide_index=True)

# === TAB 4: HISTORICAL BACKTEST ===
with tab_backtest:
    st.subheader("Historical Market Backtest (2005–2025)")
    st.caption(source_note)

    b1, b2 = st.columns([1.4, 1.0])
    with b1:
        bt_capital = st.number_input(
            f"Starting Backtest Amount ({sym})",
            min_value=1_000.0, max_value=100_000_000.0, value=100_000.0, step=10_000.0,
        )
    with b2:
        bt_rebal = st.toggle("Rebalance Annually", value=True)

    wealth_df, dd_df, bt_sum, crisis_df = cached_backtest_bundle(
        custom_key, bt_capital, bt_rebal, advisory_fee, data_version, hist_returns
    )
    fig_bt_w, fig_bt_d = plot_backtest_curves(wealth_df, dd_df, currency_symbol=sym)

    st.plotly_chart(fig_bt_w, width="stretch")
    st.plotly_chart(fig_bt_d, width="stretch")

    bt_fmt = {
        "Ending Value": lambda v, s=sym: f"{s}{v:,.0f}",
        "Total Return": "{:.1%}",
        "CAGR": "{:.2%}",
        "Volatility": "{:.2%}",
        "Sharpe": "{:.2f}",
        "Sortino": "{:.2f}",
        "Max Drawdown": "{:.1%}",
        "Best Month": "{:.1%}",
        "Worst Month": "{:.1%}",
    }
    st.dataframe(bt_sum.style.format(bt_fmt), width="stretch", hide_index=True)

    st.plotly_chart(plot_crisis_comparison(crisis_df), width="stretch")

    bcol1, bcol2 = st.columns([1.1, 1.0])
    with bcol1:
        st.plotly_chart(plot_correlation_heatmap(corr_matrix), width="stretch")
        st.caption("Values near **0 or negative** mean assets move independently — the engine of diversification.")
    with bcol2:
        roll_win = st.slider("Rolling Return Window (Years)", 1, 10, 5)
        roll_df = cached_rolling_cagr(focus_key, roll_win, advisory_fee, data_version, hist_returns)
        st.plotly_chart(plot_rolling_cagr(roll_df, focus_strategy, roll_win), width="stretch")

    with st.expander("View Underlying Asset Class Statistics (2005–2025)"):
        sum_fmt = {
            "cagr": "{:.2%}", "ann_mean_return": "{:.2%}", "ann_volatility": "{:.2%}",
            "max_drawdown": "{:.1%}", "best_month": "{:.1%}", "worst_month": "{:.1%}",
            "expense_ratio": "{:.2%}", "dividend_yield": "{:.2%}",
        }
        st.dataframe(market_summary.style.format(sum_fmt), width="stretch", hide_index=True)

# === TAB 5: CASHFLOWS & SIP VS LUMP SUM ===
with tab_ledger:
    st.subheader(f"Annual Cashflow Schedule — {focus_strategy}")
    st.caption(
        f"Average rebalance events per simulated path: **{focus_res.metadata['avg_rebalance_events']:.1f}** ({rebal_mode}). "
        "All figures show the median outcome across simulated paths."
    )
    ledger_fmt = {
        "Contributions": lambda v, s=sym: f"{s}{v:,.0f}",
        "Withdrawals (Med)": lambda v, s=sym: f"{s}{v:,.0f}",
        "Fees (Med)": lambda v, s=sym: f"{s}{v:,.0f}",
        "Taxes (Med)": lambda v, s=sym: f"{s}{v:,.0f}",
        "Nominal P10": lambda v, s=sym: f"{s}{v:,.0f}",
        "Nominal Median": lambda v, s=sym: f"{s}{v:,.0f}",
        "Nominal P90": lambda v, s=sym: f"{s}{v:,.0f}",
        "Real Median": lambda v, s=sym: f"{s}{v:,.0f}",
        "Inflation Factor": "{:.3f}",
    }
    st.dataframe(focus_res.annual_ledger.style.format(ledger_fmt), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Educational Comparator: Lump Sum vs. Phased SIP")
    lcol1, lcol2 = st.columns(2)
    with lcol1:
        deploy_amt = st.number_input(
            f"Amount to Invest ({sym})",
            min_value=5_000.0, max_value=50_000_000.0, value=100_000.0, step=5_000.0,
        )
    with lcol2:
        spread_mo = st.slider("Spread SIP Over (Months)", 3, 60, 12, 3)

    ls_df = cached_sip_vs_lump(focus_key, deploy_amt, spread_mo, cfg_key, data_version, hist_returns)
    ls_fmt = {
        "Median Real Value": lambda v, s=sym: f"{s}{v:,.0f}",
        "P10 Real (Downside)": lambda v, s=sym: f"{s}{v:,.0f}",
        "P90 Real (Upside)": lambda v, s=sym: f"{s}{v:,.0f}",
        "Median Max DD": "{:.1%}",
        "Win Rate vs Other": "{:.1%}",
    }
    st.dataframe(ls_df.style.format(ls_fmt), width="stretch", hide_index=True)
    st.caption("Tip: Investing all at once (Lump Sum) historically wins in rising markets, while Phased SIP can reduce anxiety right before a downturn.")

# === TAB 6: REPORTS & EXPORT ===
with tab_export:
    st.subheader("Download Reports, Workbooks & Assumptions")
    st.write("Ready to share with clients, instructors, Excel, or Power BI.")

    html_report = generate_html_report(focus_res, comp_df, stress_df, config, source_note, currency_symbol=sym)
    excel_bytes = build_excel_report_bytes(focus_res, comp_df, stress_df, config)
    assumptions_json = build_assumptions_json(config, strategies, source_note)
    ledger_csv = focus_res.annual_ledger.to_csv(index=False).encode("utf-8")
    comp_csv = comp_df.to_csv(index=False).encode("utf-8")

    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            "📄 HTML Scenario Report",
            data=html_report.encode("utf-8"),
            file_name=f"wealthsim_report_{focus_strategy.lower()}.html",
            mime="text/html",
            width="stretch",
        )
        st.download_button(
            "📊 Strategy Comparison (CSV)",
            data=comp_csv,
            file_name="wealthsim_strategy_comparison.csv",
            mime="text/csv",
            width="stretch",
        )
    with e2:
        st.download_button(
            "📗 Simulation Workbook (Excel)",
            data=excel_bytes,
            file_name=f"wealthsim_results_{focus_strategy.lower()}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
        st.download_button(
            "📅 Annual Ledger (CSV)",
            data=ledger_csv,
            file_name=f"wealthsim_ledger_{focus_strategy.lower()}.csv",
            mime="text/csv",
            width="stretch",
        )
    with e3:
        st.download_button(
            "🔧 Assumptions Snapshot (JSON)",
            data=assumptions_json.encode("utf-8"),
            file_name="wealthsim_assumptions.json",
            mime="application/json",
            width="stretch",
        )
        if EXCEL_WORKBOOK_PATH.exists():
            st.download_button(
                "🗂️ Market Data Workbook (Excel)",
                data=EXCEL_WORKBOOK_PATH.read_bytes(),
                file_name="wealthsim_market_data.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )

    with st.expander("Preview Assumptions JSON"):
        st.code(assumptions_json, language="json")

# Footer
st.markdown(
    f"""
    <div class="footer">
      <strong>WealthSim v{__version__}</strong> · Educational &amp; planning simulation tool — not individualized financial, tax, or legal advice.<br>
      Data mode: {"Live Yahoo Finance (session)" if data_version.startswith("live") else "Curated Historical-Regime Dataset (2005–2025, offline-ready)"}
    </div>
    """,
    unsafe_allow_html=True,
)
