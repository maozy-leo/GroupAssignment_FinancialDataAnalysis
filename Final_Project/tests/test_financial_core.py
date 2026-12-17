"""Deterministic reference examples for the independent L1 research library."""

import unittest

import numpy as np
import pandas as pd

from financial_core import BacktestConfig, PortfolioWeights, run_backtest
from financial_core.data import asof_join, market_panel, return_matrix
from financial_core.econometrics import estimate_did, linear_regression, propensity_match
from financial_core.features import factor_analysis, neutralize, rank, returns, rolling_std
from financial_core.machine_learning import purged_folds
from financial_core.metrics import evaluate
from financial_core.portfolio import optimize_portfolio
from financial_core.risk import analyze_risk, limit_exposure, risk_attribution
from financial_core.statistics import bootstrap_mean, mean_test
from financial_core.visualization import plot_series


def _quotes() -> pd.DataFrame:
    wide = pd.DataFrame(
        {"A": [10, 11, 12, 9, 11, 14], "B": [20, 19, 18, 21, 19, 17]},
        index=pd.bdate_range("2024-01-01", periods=6, name="date"),
    )
    close = wide.rename_axis(columns="symbol").stack().rename("adj_close")
    return close.reset_index().assign(tradable=True)


class DataTests(unittest.TestCase):
    """Information-set and market calendar boundaries."""


    def test_announcement_after_report_date(self) -> None:
        decisions = pd.DataFrame(
            {
                "symbol": ["A", "A", "B", "A"],
                "decision_at": [
                    "2024-04-20 09:30", "2024-04-19 15:00",
                    "2024-04-20 09:30", "2024-04-19 18:00",
                ],
            },
            index=[7, 2, 5, 4],
        )
        releases = pd.DataFrame(
            {
                "symbol": ["A"],
                "date": ["2024-03-31"],
                "available_at": ["2024-04-19 18:00"],
                "ep": [0.05],
            }
        )
        result = asof_join(decisions, releases)
        np.testing.assert_allclose(result["ep"], [0.05, np.nan, np.nan, 0.05])
        self.assertEqual(result.index.tolist(), [7, 2, 5, 4])
        with self.assertRaisesRegex(ValueError, "available_at"):
            asof_join(decisions, releases.assign(available_at=pd.NaT))


    def test_halts_are_flat_without_backfilling(self) -> None:
        quotes = _quotes()
        quotes.loc[[0, 4], "tradable"] = False
        market = market_panel(quotes)
        self.assertTrue(pd.isna(market.close["A"].iloc[0]))
        self.assertEqual(market.returns["A"].iloc[2], 0)
        self.assertAlmostEqual(market.returns["A"].iloc[3], 9 / 11 - 1)
        with self.assertRaisesRegex(ValueError, "重复"):
            market_panel(pd.concat([quotes, quotes]))


    def test_end_of_listing_cannot_generate_zero_returns(self) -> None:
        """A missing terminal quote invalidates the affected return and IC date."""
        quotes = _quotes().drop(index=10)
        quotes["tradable"] = quotes["tradable"].astype("boolean")
        market = market_panel(quotes)
        self.assertFalse(market.tradable["A"].iloc[-1])
        self.assertTrue(pd.isna(market.returns["A"].iloc[-1]))
        with self.assertRaisesRegex(ValueError, "缺少行情"):
            run_backtest(
                quotes,
                "2024-01-02",
                "2024-01-08",
                BacktestConfig(strategy="buy_and_hold"),
            )

        result = factor_analysis(
            quotes,
            "2024-01-02",
            "2024-01-08",
            lookback=1,
            groups=2,
        )
        self.assertEqual(result["factor_daily"]["date"].max(), pd.Timestamp("2024-01-04"))


class PortfolioTests(unittest.TestCase):
    """Verify multi-asset accounting separately from evidence formatting."""


    def test_first_trade_and_decision_clock(self) -> None:
        quotes = _quotes()
        result = run_backtest(
            quotes,
            "2024-01-03",
            "2024-01-08",
            BacktestConfig(strategy="momentum", lookback=1),
        )
        self.assertTrue((result.positions["signal_date"] < result.positions["date"]).all())
        self.assertAlmostEqual(result.equity["equity"].iloc[0], 12 / 11 - 0.0005)
        self.assertAlmostEqual(result.equity["cost"].iloc[2], 0.002)
        self.assertAlmostEqual(result.metrics["cost_total"].iloc[0], result.trades["cost"].sum())
        np.testing.assert_allclose(
            result.equity["equity"],
            (1 + result.equity["strategy_return"]).cumprod(),
        )
        self.assertEqual(len(result.segments), 2)


    def test_drift_and_buy_hold(self) -> None:
        result = run_backtest(
            _quotes(),
            "2024-01-02",
            "2024-01-08",
            BacktestConfig(
                strategy="buy_and_hold",
                commission_bps=0,
                slippage_bps=0,
                sell_tax_bps=0,
            ),
        )
        expected = 0.5 * (14 / 10 + 17 / 20)
        self.assertAlmostEqual(result.equity["equity"].iloc[-1], expected)
        self.assertEqual(len(result.trades), 2)
        self.assertAlmostEqual(result.equity["benchmark_equity"].iloc[-1], expected)
        self.assertEqual(result.metrics["excess_return"].iloc[0], 0)


    def test_buy_hold_reserves_capital_for_halted_entry(self) -> None:
        """A late first fill uses reserved capital after another asset declines."""
        quotes = _quotes().iloc[:8].copy()
        quotes["adj_close"] = [100, 100, 50, 100, 50, 100, 50, 110]
        quotes.loc[3, "tradable"] = False
        result = run_backtest(
            quotes,
            "2024-01-02",
            "2024-01-04",
            BacktestConfig(strategy="buy_and_hold", commission_bps=0, slippage_bps=0),
        )
        # Initial halves are now worth 0.25 in A and 0.5 in cash at B's entry.
        self.assertAlmostEqual(result.trades.iloc[1]["delta"], 0.5 / 0.75)
        self.assertAlmostEqual(result.equity.iloc[-1]["cash_weight"], 0)
        self.assertAlmostEqual(result.equity.iloc[-1]["equity"], 0.25 + 0.55)
        self.assertAlmostEqual(result.equity.iloc[-1]["benchmark_equity"], 0.25 + 0.55)


    def test_cap_halt_and_rebalance(self) -> None:
        quotes = _quotes()
        quotes.loc[4, "tradable"] = False
        signal = quotes[["symbol", "date"]].copy()
        signal["value"] = [1, 0] + [0, 1] * 5
        result = run_backtest(
            quotes,
            "2024-01-02",
            "2024-01-08",
            BacktestConfig(max_weight=0.8),
            signal,
        )
        self.assertAlmostEqual(result.positions["position"].iloc[0], 0.8)
        self.assertEqual(result.positions["delta"].iloc[2], 0)
        self.assertTrue(result.equity["cash_weight"].ge(-1e-10).all())
        monthly = run_backtest(
            quotes,
            "2024-01-02",
            "2024-01-08",
            BacktestConfig(rebalance="monthly"),
            signal,
        )
        self.assertEqual(len(monthly.trades), 1)


    def test_industry_limits_and_risk_conservation(self) -> None:
        weights = PortfolioWeights(pd.DataFrame([[0.4, 0.4, 0.2]]))
        limited = limit_exposure(
            weights,
            0.5,
            industries=pd.DataFrame([["bank", "bank", "tech"]]),
            max_industry=0.5,
        )
        np.testing.assert_allclose(limited.values.iloc[0], [0.25, 0.25, 0.2])
        daily = return_matrix(_quotes()).dropna()
        optimal = optimize_portfolio(daily, 0.6)
        self.assertAlmostEqual(optimal.sum(), 1)
        self.assertLessEqual(optimal.max(), 0.6 + 1e-10)
        parts = risk_attribution(daily, optimal)
        volatility = analyze_risk(daily @ optimal)["annual_volatility"]
        self.assertAlmostEqual(parts["risk_contribution"].sum(), volatility)
        self.assertAlmostEqual(parts["risk_share"].sum(), 1)


class AnalysisTests(unittest.TestCase):
    """Reference calculations for factors, statistical analysis and validation."""


    def test_expected_shortfall_handles_ties_and_fractional_tail(self) -> None:
        """Zero-return days at the threshold must fill only the remaining tail."""
        tied = analyze_risk(pd.Series([-0.1] + [0.0] * 99))
        self.assertAlmostEqual(tied["var_95"], 0.0)
        self.assertAlmostEqual(tied["cvar_95"], 0.02)
        fractional = analyze_risk(pd.Series([-0.1, -0.04] + [0.0] * 28))
        self.assertAlmostEqual(fractional["cvar_95"], (0.1 + 0.5 * 0.04) / 1.5)


    def test_nullable_values_must_not_bypass_finiteness_checks(self) -> None:
        """Nullable pandas dtypes should reject missing observations like float64."""
        observations = pd.Series([1, 2, None, 4, 1, 2, 3, 6], dtype="Float64")
        with self.assertRaisesRegex(ValueError, "有限"):
            evaluate(observations / 100)
        with self.assertRaisesRegex(ValueError, "有限"):
            mean_test(observations)
        panel = pd.DataFrame(
            {
                "outcome": observations,
                "treated": [0] * 4 + [1] * 4,
                "post": [0, 0, 1, 1] * 2,
            }
        )
        with self.assertRaisesRegex(ValueError, "有限"):
            estimate_did(panel)


    def test_factor_dates_and_composition(self) -> None:
        quotes = _quotes()
        output = factor_analysis(
            quotes,
            "2024-01-02",
            "2024-01-05",
            lookback=1,
            groups=2,
        )
        self.assertEqual(output["factor"]["date"].max(), pd.Timestamp("2024-01-04"))
        self.assertAlmostEqual(output["factor_daily"]["rank_ic"].iloc[0], 1)
        close = market_panel(quotes).close
        alpha = rank(returns(close, 1)) - 0.5 * rank(rolling_std(returns(close, 1), 2))
        self.assertEqual(alpha.shape, close.shape)
        sectors = pd.DataFrame([["X", "X", "Y", "Y"]])
        residuals = neutralize(pd.DataFrame([[2, 4, 1, 7]]), sectors)
        np.testing.assert_allclose(residuals.iloc[0], [-1, 1, -3, 3])


    def test_did_and_matching(self) -> None:
        panel = pd.DataFrame(
            {
                "outcome": [1, 2, 2, 3, 2, 3, 6, 7],
                "treated": [0] * 4 + [1] * 4,
                "post": [0, 0, 1, 1] * 2,
            }
        )
        estimate = estimate_did(panel)
        self.assertAlmostEqual(estimate["did"].iloc[0], 3)
        with self.assertRaises(ValueError):
            estimate_did(panel.iloc[:5])
        regressors = panel[["treated", "post"]]
        fitted = linear_regression(
            panel["outcome"],
            regressors,
            fixed_effects=pd.DataFrame({"region": ["E", "W"] * 4}),
            clusters=pd.Series([0, 0, 1, 1, 2, 2, 3, 3]),
        )
        self.assertEqual(len(fitted), 4)
        pairs = propensity_match(panel[["post"]], panel["treated"])
        self.assertEqual(len(pairs), 4)
        self.assertTrue(pairs["distance"].eq(0).all())


    def test_bootstrap_and_temporal_purge(self) -> None:
        sample = pd.Series([-1, 1, -2, 2])
        self.assertAlmostEqual(mean_test(sample).p_value, 1.0)
        self.assertEqual(bootstrap_mean(sample, 2), bootstrap_mean(sample, 2))
        dates = pd.bdate_range("2024-01-01", periods=15)
        labels = pd.Series(dates[3:], index=dates[:-3])
        splits = purged_folds(
            labels,
            "2024-01-01",
            min_train=3,
            min_test=2,
        )
        for train, test in splits:
            self.assertLess(labels.loc[train].max(), test.min())


    def test_png_signature(self) -> None:
        frame = _quotes().query("symbol == 'A'")
        image = plot_series(frame, ["adj_close"], "Price")
        self.assertTrue(image.startswith(b"\x89PNG\r\n\x1a\n"))
