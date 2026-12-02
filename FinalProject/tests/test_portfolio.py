"""Independent arithmetic and temporal checks for B and the shared account."""

import unittest

import numpy as np
import pandas as pd

from FinalProject.analytics.backtest import run_backtest
from FinalProject.analytics.portfolio import (
    PortfolioModel,
    analyze_portfolio_risk,
    generate_allocation_targets,
    optimize_portfolio,
)
from FinalProject.contracts import ResearchError, preset


class BacktestTests(unittest.TestCase):
    """Check fee accounting and next-close execution against hand calculations."""

    def setUp(self) -> None:
        self.dates = pd.date_range("2025-01-01", periods=5, freq="D")
        self.prices = pd.DataFrame({"asset": [1.0, 2.0, 3.0, 4.0, 2.0]}, index=self.dates)
        self.request = {
            "frequency": "daily",
            "start": "2025-01-02",
            "end": "2025-01-05",
            "parameters": {"cost_bps_per_side": 100, "risk_free_rate_annual": 0},
        }

    def test_entry_and_exit_costs_execute_on_following_close(self) -> None:
        targets = pd.DataFrame({"asset": [1.0, 0.0]}, index=self.dates[[0, 2]])
        metrics, tables = run_backtest(
            self.prices,
            targets,
            self.request,
            "manual",
        )
        entry_value = 1 / 1.01
        units = entry_value / 2
        final = 4 * units * 0.99
        np.testing.assert_allclose(tables["nav"]["nav"], [entry_value, units * 3, final, final])
        np.testing.assert_allclose(tables["trades"]["fee"], [entry_value * 0.01, units * 4 * 0.01])
        self.assertEqual(tables["trades"]["executed_at"].tolist(), list(self.dates[[1, 3]]))
        self.assertAlmostEqual(metrics["total_fees"], tables["trades"]["fee"].sum())
        self.assertAlmostEqual(metrics["cum_return"], final - 1)
        self.assertAlmostEqual(metrics["max_drawdown"], entry_value - 1)
        per_date = tables["positions"].groupby("date").sum(numeric_only=True)
        np.testing.assert_allclose(per_date["market_value"], tables["nav"]["nav"])
        np.testing.assert_allclose(per_date["actual_weight"], 1)

    def test_zero_cash_return_omits_undefined_ratios(self) -> None:
        targets = pd.DataFrame({"asset": [0.0]}, index=self.dates[:1])
        metrics, tables = run_backtest(
            self.prices,
            targets,
            self.request,
            "cash",
        )
        self.assertEqual(metrics["cum_return"], 0)
        self.assertNotIn("sharpe", metrics)
        self.assertNotIn("calmar", metrics)
        self.assertTrue(tables["trades"].empty)

    def test_excessive_leverage_raises(self) -> None:
        targets = pd.DataFrame({"asset": [1.2]}, index=self.dates[:1])
        with self.assertRaises(ResearchError):
            run_backtest(
                self.prices,
                targets,
                self.request,
                "invalid",
            )


class PortfolioTests(unittest.TestCase):
    """Check portfolio algorithms against independent analytical identities."""

    def setUp(self) -> None:
        self.request = preset("portfolio_comparison")
        self.request["instruments"] = ["asset_1", "asset_2"]
        self.request["parameters"].update({"lookback_bars": 20, "max_weight": 1.0})
        self.dates = pd.date_range("2020-01-05", periods=80, freq="W-SUN")
        sample = np.random.default_rng(109).normal(0.002, 0.03, (80, 2))
        self.prices = pd.DataFrame(
            100 * (1 + sample).cumprod(axis=0),
            columns=self.request["instruments"],
            index=self.dates,
        )

    def test_tangency_and_minimum_variance_against_closed_form(self) -> None:
        model = PortfolioModel(
            mean=np.array([0.1, 0.2]),
            covariance=np.diag([0.04, 0.09]),
            cap=1.0,
            annual_rf=0.02,
        )
        tangency = np.linalg.solve(model.covariance, model.mean - model.annual_rf)
        np.testing.assert_allclose(model.max_sharpe(), tangency / tangency.sum(), atol=1e-6)
        minimum, frontier = model.efficient_frontier()
        np.testing.assert_allclose(minimum, [0.09 / 0.13, 0.04 / 0.13], atol=1e-6)
        self.assertTrue(frontier["expected_return"].is_monotonic_increasing)
        self.assertTrue(frontier["volatility"].is_monotonic_increasing)

    def test_capm_and_euler_reconciliation(self) -> None:
        panel = self.prices.tail(21)
        model = PortfolioModel.fit(panel.pct_change().iloc[1:], self.request)
        result, contributions, capm = analyze_portfolio_risk(
            panel,
            panel.iloc[:, 0],
            np.array([1.0, 0.0]),
            model,
            self.request,
        )
        self.assertAlmostEqual(result["metrics"]["beta"], 1)
        self.assertAlmostEqual(result["metrics"]["alpha_annual"], 0)
        self.assertAlmostEqual(result["metrics"]["r_squared"], 1)
        self.assertAlmostEqual(contributions["risk_share"].sum(), 1)
        self.assertEqual(capm.iloc[-1]["observations"], 20)

    def test_future_prices_cannot_change_old_targets_or_as_of_solution(self) -> None:
        modified = self.prices.copy()
        modified.loc[self.dates[45] :, "asset_1"] *= 3
        signals = self.dates[30:45:3]
        before = generate_allocation_targets(self.prices, signals, self.request)
        after = generate_allocation_targets(modified, signals, self.request)
        pd.testing.assert_frame_equal(before, after)
        request = {**self.request, "end": str(signals[-1].date())}
        original, _ = optimize_portfolio(self.prices.pct_change().iloc[1:], request)
        changed, _ = optimize_portfolio(modified.pct_change().iloc[1:], request)
        self.assertEqual(original, changed)

    def test_full_mean_shrinkage_and_binding_cap(self) -> None:
        self.request["parameters"].update({"mean_shrinkage": 1.0, "max_weight": 0.5})
        model = PortfolioModel.fit(self.prices.pct_change().iloc[1:], self.request)
        self.assertAlmostEqual(model.mean[0], model.mean[1])
        np.testing.assert_allclose(model.max_sharpe(), [0.5, 0.5])
        minimum, frontier = model.efficient_frontier()
        np.testing.assert_allclose(minimum, [0.5, 0.5])
        self.assertEqual(len(frontier), 1)

    def test_large_universe_rejected_before_vertex_enumeration(self) -> None:
        model = PortfolioModel(
            mean=np.full(50, 0.10),
            covariance=np.eye(50),
            cap=0.10,
            annual_rf=0.02,
        )
        with self.assertRaisesRegex(ResearchError, "候选顶点"):
            model.max_sharpe()
