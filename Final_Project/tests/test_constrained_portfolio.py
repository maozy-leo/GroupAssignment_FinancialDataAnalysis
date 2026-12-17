"""Numerical and timing checks for registered portfolio research tools."""

import unittest

import numpy as np
import pandas as pd

from financial_core.constrained_portfolio import MeanVariance, WeightLimits
from notebooks.offline import Study


SYMBOLS = ["600036.SH", "601318.SH", "600519.SH"]


def _prices() -> pd.DataFrame:
    """Make an aligned test panel with one pre-sample observation.

    Returns:
        Synthetic adjusted prices [48 sessions × 3 stocks, fields] without halts.
    """
    dates = pd.bdate_range("2024-01-01", periods=48, name="date")
    daily = np.random.default_rng(14).normal(0, 0.01, (len(dates), len(SYMBOLS)))
    prices = pd.DataFrame(
        (1 + daily).cumprod(axis=0) * 100,
        index=dates,
        columns=pd.Index(SYMBOLS, name="symbol"),
    )
    panel = prices.stack().rename("adj_close").reset_index()
    return panel.assign(tradable=True, is_evaluation=panel["date"].gt(dates[0]))


class OptimizationTests(unittest.TestCase):
    """Check constrained solutions against analytic and independently computed values."""

    def test_two_asset_solution(self) -> None:
        """Independent assets with variance ratio 1:4 imply weights 80:20."""
        returns = pd.DataFrame({
            "low": [0.01, -0.01, 0.01, -0.01],
            "high": [0.021, 0.021, -0.019, -0.019],
        })
        model = MeanVariance(returns, WeightLimits())
        np.testing.assert_allclose(model.solve(), [0.8, 0.2])
        np.testing.assert_allclose(model.solve(0.126), [0.5, 0.5])
        np.testing.assert_allclose(model.solve(-1), [0.8, 0.2])
        with self.assertRaisesRegex(ValueError, "target_return"):
            model.solve(0.26)


    def test_overlapping_groups_and_risk_contributions(self) -> None:
        """Each named basket must satisfy its cap, regardless of symbol order."""
        lab = Study(_prices())
        params = {
            "dataset_id": "prices",
            "min_weight": 0.05,
            "max_weight": 0.60,
            "group_caps": [
                {"symbols": SYMBOLS[1:], "cap": 0.70},
                {"symbols": SYMBOLS[:2], "cap": 0.50},
            ],
        }
        result = lab.run("optimize_mean_variance", **params, risk_aversion=5.0)
        parts = lab.table(result, "weights").set_index("symbol")
        self.assertAlmostEqual(parts.weight.sum(), 1.0)
        self.assertTrue(parts.weight.between(0.05 - 1e-8, 0.6 + 1e-8).all())
        self.assertLessEqual(parts.loc[SYMBOLS[1:], "weight"].sum(), 0.70 + 1e-8)
        self.assertLessEqual(parts.loc[SYMBOLS[:2], "weight"].sum(), 0.50 + 1e-8)
        self.assertAlmostEqual(parts.risk_share.sum(), 1.0)
        self.assertAlmostEqual(parts.risk_contribution.sum(), result.metrics["ann_vol"])

        frontier = lab.run("efficient_frontier", **params, points=7)
        points = lab.table(frontier, "frontier")
        weights = lab.table(frontier, "weights").pivot(
            index="point",
            columns="symbol",
            values="weight",
        )
        prices = _prices().pivot(index="date", columns="symbol", values="adj_close")
        daily = prices.pct_change().iloc[1:] @ weights.T
        np.testing.assert_allclose(daily.mean() * 252, points.expected_return)
        np.testing.assert_allclose(daily.std() * np.sqrt(252), points.ann_vol)
        self.assertEqual(len(points), 7)
        self.assertTrue(points.expected_return.is_monotonic_increasing)
        self.assertTrue(points.ann_vol.is_monotonic_increasing)


    def test_degenerate_frontier(self) -> None:
        """Singleton portfolios have exactly one point on the efficient branch."""
        lab = Study(_prices())
        result = lab.run("efficient_frontier", dataset_id="prices", max_weight=1 / 3)
        self.assertEqual(result.metrics["n_points"], 1)
        np.testing.assert_allclose(lab.table(result, "weights").weight, 1 / 3)


    def test_invalid_and_infeasible_caps(self) -> None:
        """Reject missing symbols, duplicate members and infeasible joint budgets."""
        lab = Study(_prices())
        for group in [
            {"symbols": ["000001.SZ"], "cap": 0.5},
            {"symbols": SYMBOLS * 2, "cap": 0.5},
            {"symbols": SYMBOLS, "cap": 0.9},
        ]:
            with self.subTest(group=group), self.assertRaisesRegex(ValueError, "group_caps"):
                lab.run("efficient_frontier", dataset_id="prices", group_caps=[group])
        with self.assertRaisesRegex(ValueError, "满仓"):
            lab.run("optimize_mean_variance", dataset_id="prices", max_weight=0.30)


class RollingTests(unittest.TestCase):
    """Verify decision lags, drifting positions and fee accounting from raw prices."""

    def setUp(self) -> None:
        self.prices = _prices()
        self.dates = self.prices.date.drop_duplicates().tolist()
        self.params = {
            "dataset_id": "prices",
            "oos_start": self.dates[24].date().isoformat(),
            "lookback": 20,
            "rebalance_days": 5,
            "cost_bps": 20.0,
            "max_weight": 0.6,
        }


    def test_oos_accounting(self) -> None:
        """Rebuild each holding period from adjusted closes and transaction values."""
        lab = Study(self.prices)
        result = lab.run("rolling_allocation", **self.params)
        self.assertEqual(result.metrics["oos_days"], 24)
        weights = lab.table(result, "weights")
        ledger = lab.table(result, "daily_returns")
        close = self.prices.pivot(index="date", columns="symbol", values="adj_close")
        for variant, targets in weights.groupby("variant"):
            previous = pd.Series(0.0, index=close.columns)
            records = ledger.loc[ledger.variant.eq(variant)].set_index("date")
            self.assertAlmostEqual(records.turnover.iat[0], 1 / 1.002)
            for date, rows in targets.groupby("trade_date"):
                ordered = rows.set_index("symbol").loc[close.columns]
                np.testing.assert_allclose(ordered.pre_trade_weight, previous)
                self.assertTrue((rows.train_end < date).all())
                segment = records.loc[rows.first_return.iat[0]:].iloc[:5]
                fee = segment.cost.iat[0]
                purchased = ordered.weight * (1 - fee) - previous
                self.assertAlmostEqual(purchased.abs().sum(), segment.turnover.sum())
                self.assertAlmostEqual(segment.cost.sum(), purchased.abs().sum() * 0.002)
                holdings = close.loc[segment.index] / close.loc[date] * ordered.weight
                np.testing.assert_allclose(
                    (1 + segment.net_return).cumprod(),
                    holdings.sum(axis=1) * (1 - fee),
                )
                previous = holdings.iloc[-1] / holdings.iloc[-1].sum()


    def test_execution_day_cannot_change_targets(self) -> None:
        """Perturb prices at and after execution and re-check the first targets."""
        changed = self.prices.copy()
        mask = changed.date.ge(self.dates[23]) & changed.symbol.eq(SYMBOLS[0])
        changed.loc[mask, "adj_close"] *= 1.50
        weights: list[pd.DataFrame] = []
        for panel in [self.prices, changed]:
            lab = Study(panel)
            result = lab.run("rolling_allocation", **self.params)
            targets = lab.table(result, "weights")
            weights.append(targets.loc[targets.trade_date.eq(self.dates[23])])
        self.assertEqual(len(weights[0]), 9)
        pd.testing.assert_frame_equal(*weights)


    def test_invalid_timing_and_coverage(self) -> None:
        """Missing quotes cannot be silently dropped and halts cannot be traded."""
        self.prices.loc[self.prices.date.eq(self.dates[23]), "tradable"] = False
        with self.assertRaisesRegex(ValueError, "不可交易"):
            Study(self.prices).run("rolling_allocation", **self.params)
        with self.assertRaisesRegex(ValueError, "连续完整"):
            Study(self.prices.drop(index=100)).run("rolling_allocation", **self.params)
        self.params["lookback"] = 23
        with self.assertRaisesRegex(ValueError, "训练和执行交易日"):
            Study(self.prices).run("rolling_allocation", **self.params)
