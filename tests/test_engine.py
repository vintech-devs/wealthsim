"""Automated verification suite for WealthSim financial accuracy, stability & exports."""
from __future__ import annotations

import json
import unittest

import numpy as np

from config.assumptions import ASSET_KEYS, STRATEGY_PRESETS
from src.backtest import compute_rolling_window_stats, run_crisis_replays, run_historical_backtest
from src.data_pipeline import load_market_data
from src.metrics import compute_drawdown_series, compute_max_drawdown, generate_efficient_frontier
from src.reports import build_assumptions_json, build_excel_report_bytes, generate_html_report
from src.simulation import (
    SimulationConfig,
    build_return_parameters,
    compare_sip_vs_lump_sum,
    compare_strategies,
    run_stress_scenarios,
    simulate_portfolio,
)


class TestWealthSimEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_market_data()
        cls.returns_df = cls.data["returns"]

    def test_market_data_integrity(self):
        self.assertGreaterEqual(len(self.returns_df), 240)
        for col in ASSET_KEYS + ["inflation", "risk_free"]:
            self.assertIn(col, self.returns_df.columns)
        self.assertFalse(self.returns_df[ASSET_KEYS].isna().any().any())
        self.assertTrue(self.data["excel_path"].exists())

    def test_seed_reproducibility(self):
        cfg = SimulationConfig(horizon_years=10, n_simulations=300, random_seed=1234)
        r1 = simulate_portfolio("Balanced", STRATEGY_PRESETS["Balanced"], cfg, self.returns_df)
        r2 = simulate_portfolio("Balanced", STRATEGY_PRESETS["Balanced"], cfg, self.returns_df)
        np.testing.assert_allclose(r1.values_nominal, r2.values_nominal)
        self.assertAlmostEqual(r1.metrics["ending_real_median"], r2.metrics["ending_real_median"], places=8)

    def test_deterministic_compound_growth_no_friction(self):
        cfg = SimulationConfig(
            initial_capital=100_000.0,
            monthly_contribution=0.0,
            horizon_years=10,
            contribution_years=0,
            monthly_withdrawal=0.0,
            inflation_rate=0.03,
            advisory_fee=0.0,
            dividend_tax_rate=0.0,
            capital_gains_tax_rate=0.0,
            rebalance_mode="None",
            method="Deterministic",
            scenario_key="base",
        )
        # Force pure 100% equities with ER temporarily subtracted manually in check
        res = simulate_portfolio("EquitiesOnly", {"equities": 1.0}, cfg, self.returns_df)
        # Compare against exact (1 + mu_eq - er)^10 approximation
        net_ann = (1.0 + 0.102) * (1.0 - 0.0009) - 1.0
        expected_nom = 100_000.0 * (1.0 + net_ann) ** 10
        self.assertAlmostEqual(res.metrics["ending_nominal_median"] / expected_nom, 1.0, places=3)
        expected_real = expected_nom / ((1.03) ** 10)
        self.assertAlmostEqual(res.metrics["ending_real_median"] / expected_real, 1.0, places=3)

    def test_fee_and_tax_reduce_ending_wealth(self):
        base = dict(horizon_years=15, n_simulations=400, random_seed=77)
        no_drag = simulate_portfolio(
            "Balanced", STRATEGY_PRESETS["Balanced"],
            SimulationConfig(**base, advisory_fee=0.0, dividend_tax_rate=0.0, capital_gains_tax_rate=0.0),
            self.returns_df,
        )
        high_drag = simulate_portfolio(
            "Balanced", STRATEGY_PRESETS["Balanced"],
            SimulationConfig(**base, advisory_fee=0.015, dividend_tax_rate=0.25, capital_gains_tax_rate=0.20, liquidate_at_end=True),
            self.returns_df,
        )
        self.assertLess(high_drag.metrics["ending_nominal_median"], no_drag.metrics["ending_nominal_median"])
        self.assertGreater(high_drag.metrics["total_fees_median"], 0.0)
        self.assertGreater(high_drag.metrics["total_taxes_median"], 0.0)

    def test_risk_return_ordering_across_strategies(self):
        cfg = SimulationConfig(
            initial_capital=100_000.0, monthly_contribution=0.0,
            horizon_years=20, contribution_years=0, n_simulations=1000, random_seed=42,
        )
        _, comp = compare_strategies(STRATEGY_PRESETS, cfg, self.returns_df)
        by_name = comp.set_index("Strategy")
        self.assertLess(by_name.loc["Conservative", "Ann. Volatility"], by_name.loc["Balanced", "Ann. Volatility"])
        self.assertLess(by_name.loc["Balanced", "Ann. Volatility"], by_name.loc["Aggressive", "Ann. Volatility"])
        self.assertLess(by_name.loc["Conservative", "Median Real Value"], by_name.loc["Aggressive", "Median Real Value"])
        # Max drawdown is negative, so aggressive should be deeper (more negative)
        self.assertGreater(by_name.loc["Conservative", "Median Max DD"], by_name.loc["Aggressive", "Median Max DD"])

    def test_bootstrap_engine_and_rebalancing_modes(self):
        for mode in ["None", "Annual", "Quarterly", "Threshold (5%)"]:
            cfg = SimulationConfig(
                horizon_years=10, n_simulations=250, method="Historical Block Bootstrap",
                rebalance_mode=mode, random_seed=9,
            )
            res = simulate_portfolio("Balanced", STRATEGY_PRESETS["Balanced"], cfg, self.returns_df)
            self.assertEqual(res.values_nominal.shape, (250, 121))
            self.assertTrue(np.isfinite(res.metrics["ending_real_median"]))
            if mode == "Annual":
                self.assertAlmostEqual(res.metadata["avg_rebalance_events"], 9.0, places=3)
            elif mode == "None":
                self.assertEqual(res.metadata["avg_rebalance_events"], 0.0)

    def test_withdrawal_depletion_safety(self):
        cfg = SimulationConfig(
            initial_capital=100_000.0, monthly_contribution=0.0,
            contribution_years=0, monthly_withdrawal=10_000.0,
            horizon_years=5, n_simulations=100, random_seed=5,
        )
        res = simulate_portfolio("Conservative", STRATEGY_PRESETS["Conservative"], cfg, self.returns_df)
        self.assertTrue(np.all(res.values_nominal >= 0.0))
        self.assertLess(res.metrics["survival_probability"], 0.05)

    def test_drawdown_math(self):
        vals = np.array([100.0, 120.0, 90.0, 110.0, 130.0])
        dd = compute_drawdown_series(vals)
        self.assertAlmostEqual(dd[2], -0.25, places=6)
        self.assertAlmostEqual(float(compute_max_drawdown(vals)), -0.25, places=6)

    def test_backtest_stress_sip_frontier_and_reports(self):
        cfg = SimulationConfig(horizon_years=10, n_simulations=250, random_seed=42)
        results_map, comp_df = compare_strategies(STRATEGY_PRESETS, cfg, self.returns_df)
        focus_res = results_map["Balanced"]

        stress_df = run_stress_scenarios(STRATEGY_PRESETS["Balanced"], cfg, self.returns_df)
        self.assertEqual(len(stress_df), 5)

        ls_df = compare_sip_vs_lump_sum(STRATEGY_PRESETS["Balanced"], 120_000.0, 12, cfg, self.returns_df)
        self.assertEqual(len(ls_df), 2)

        mu, vol, corr, _ = build_return_parameters(cfg, self.returns_df)
        cov = (vol[:, None] * vol[None, :]) * corr
        cloud, frontier = generate_efficient_frontier(mu, cov, 0.036, n_samples=500)
        self.assertGreater(len(cloud), 500)
        self.assertGreater(len(frontier), 2)

        wealth_df, dd_df, bt_sum = run_historical_backtest(STRATEGY_PRESETS, self.returns_df)
        self.assertEqual(len(bt_sum), 3)
        crisis_df = run_crisis_replays(STRATEGY_PRESETS, self.returns_df)
        self.assertGreaterEqual(len(crisis_df), 9)
        roll_df = compute_rolling_window_stats(STRATEGY_PRESETS["Balanced"], self.returns_df, 5)
        self.assertGreater(len(roll_df), 100)

        html = generate_html_report(focus_res, comp_df, stress_df, cfg, self.data["source_note"])
        self.assertIn("WealthSim — Investment Scenario Report", html)
        xlsx = build_excel_report_bytes(focus_res, comp_df, stress_df, cfg)
        self.assertGreater(len(xlsx), 5000)
        js = build_assumptions_json(cfg, STRATEGY_PRESETS, self.data["source_note"])
        parsed = json.loads(js)
        self.assertEqual(parsed["engine"], "WealthSim v1.0")

    def test_currency_formatting_and_goal_coach(self):
        from src.formatting import describe_goal_prob, estimate_extra_monthly_sip, format_money

        self.assertEqual(format_money(1_250_000, "$", compact=True), "$1.25M")
        self.assertEqual(format_money(15_000_000, "₹", compact=True), "₹1.50 Cr")
        self.assertEqual(format_money(450_000, "₹", compact=True), "₹4.50 L")
        extra = estimate_extra_monthly_sip(120_000, horizon_years=10, contribution_years=10)
        self.assertGreater(extra, 500)
        self.assertLess(extra, 1200)
        label, _ = describe_goal_prob(0.85)
        self.assertEqual(label, "On Track")


if __name__ == "__main__":
    unittest.main()
