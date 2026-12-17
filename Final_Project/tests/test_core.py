"""Check timing, fees and model validation on short, deterministic in-memory panels."""

import unittest

import numpy as np
import pandas as pd

from financial_core import BacktestConfig, baseline, predict, run_backtest, trend_signal


def _prices(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=len(values)),
            "symbol": "600519.SH",
            "adj_close": values,
            "volume": 1000 + np.arange(len(values)),
            "tradable": True,
        }
    )


class BacktestTests(unittest.TestCase):
    """Validate the boundaries of the daily signal and scoring clocks."""

    def test_shift_first_buy_and_sell_tax(self) -> None:
        """Reconcile initial costs, directional taxes and the rebased holdout return."""
        prices = _prices([1, 2, 3, 1, 1, 2, 2])
        result = run_backtest(
            prices,
            "2024-01-04",
            "2024-01-09",
            BacktestConfig(fast=2, slow=3, oos_start="2024-01-08"),
        )
        ledger = result.equity
        self.assertEqual(result.positions["position"].tolist(), [1, 0, 0, 1])
        self.assertEqual(ledger["segment"].tolist(), ["IS", "IS", "OOS", "OOS"])
        self.assertTrue(ledger["signal_date"].lt(ledger["date"]).all())
        costs = [0.0005, 0.0015, 0, 0.0005]
        np.testing.assert_allclose(ledger["cost"], costs)
        self.assertAlmostEqual(ledger["equity"].iloc[0], 1 / 3 - 0.0005)
        self.assertAlmostEqual(ledger["drawdown"].iloc[0], 1 / 3 - 0.0005 - 1)
        segments = result.segments.set_index("period")
        self.assertEqual(len(result.trades), 3)
        self.assertAlmostEqual(segments.loc["OOS", "total_return"], -0.0005)
        self.assertAlmostEqual(result.metrics["cost_total"].iat[0], sum(costs))


    def test_same_scoring_dates_different_warmup(self) -> None:
        """Compare fully invested strategies and their gross and net benchmarks."""
        prices = _prices([1, 2, 3, 4, 5, 6, 7, 8])
        benchmark = baseline(prices, "2024-01-05", "2024-01-10")
        for slow in (3, 4):
            result = run_backtest(
                prices,
                "2024-01-05",
                "2024-01-10",
                BacktestConfig(fast=2, slow=slow),
            )
            ledger = result.equity
            self.assertEqual(ledger["date"].tolist(), prices["date"].tolist()[4:])
            self.assertEqual(result.trades["date"].tolist(), [pd.Timestamp("2024-01-05")])
            np.testing.assert_allclose(ledger["equity"], ledger["benchmark_equity"])
            gross = (1 + result.positions["asset_return"]).cumprod()
            np.testing.assert_allclose(gross, benchmark["equity"]["equity"])


    def test_custom_signal_and_halts(self) -> None:
        """Align dated targets, defer orders during halts and reject missing decisions."""
        prices = _prices([10, 11, 11, 10, 10])
        prices.loc[2, "tradable"] = False
        signal = prices.loc[:3, ["symbol", "date"]].copy()
        signal["value"] = [1, 0, 0, 0]
        result = run_backtest(
            prices,
            "2024-01-02",
            "2024-01-05",
            BacktestConfig(),
            signal.iloc[::-1],
        )
        self.assertEqual(result.positions["position"].tolist(), [1, 1, 0, 0])
        self.assertEqual(result.equity["cost"].iloc[1], 0)
        with self.assertRaisesRegex(ValueError, "signal.value"):
            run_backtest(
                prices,
                "2024-01-02",
                "2024-01-05",
                BacktestConfig(),
                signal.iloc[1:],
            )


    def test_empty_holdings_have_no_sharpe(self) -> None:
        """An all-cash history earns zero with undefined risk-adjusted performance."""
        result = run_backtest(
            _prices([8, 7, 6, 5, 4, 3, 2]),
            "2024-01-04",
            "2024-01-09",
            BacktestConfig(fast=2, slow=3),
        )
        self.assertTrue(result.trades.empty)
        self.assertIsNone(result.metrics["sharpe"].iloc[0])
        self.assertEqual(result.metrics["total_return"].iloc[0], 0)


    def test_unusable_input(self) -> None:
        """Fail early on missing history, invalid costs, windows or dates."""
        prices = _prices([10, 11, 10, 12])
        with self.assertRaisesRegex(ValueError, "预热"):
            run_backtest(
                prices,
                "2024-01-02",
                "2024-01-04",
                BacktestConfig(),
            )
        with self.assertRaisesRegex(ValueError, "fast"):
            BacktestConfig(fast=3, slow=3)
        with self.assertRaisesRegex(ValueError, "slippage_bps"):
            BacktestConfig(slippage_bps=float("nan"))
        with self.assertRaisesRegex(ValueError, "start"):
            baseline(prices, "2024-01-31", "2024-01-01")
        with self.assertRaisesRegex(ValueError, "递增"):
            baseline(prices.iloc[::-1], "2024-01-01", "2024-01-04")


    def test_no_lookahead(self) -> None:
        """Appending prices cannot change an earlier signal."""
        series = pd.Series([1, 3, 4, 2, 5, 6, 1, 7], dtype=float)
        pd.testing.assert_series_equal(
            trend_signal(series, 2, 3).iloc[:5],
            trend_signal(series.iloc[:5], 2, 3),
        )


class PredictionTests(unittest.TestCase):
    """Check that labels are strictly available at each fold's training cutoff."""

    def test_training_purge_and_majority_control(self) -> None:
        """All training labels must mature before their out-of-sample test dates."""
        values = (12 + np.sin(np.arange(320) / 3)).tolist()
        prices = _prices(values)
        prices.loc[92:120, "tradable"] = False
        result = predict(prices, "2024-06-03", "2025-01-31")
        folds = result["folds"]
        rows = result["predictions"]
        self.assertEqual(len(folds), 5)
        self.assertTrue(folds["train_label_end"].lt(folds["test_start_date"]).all())
        self.assertTrue(rows["label_date"].le("2025-01-31").all())
        self.assertTrue(rows["date"].ge("2024-06-03").all())
        self.assertTrue(rows["proba_up"].between(0, 1).all())
        control = rows["y_true"].eq(rows["baseline_pred"]).mean()
        self.assertAlmostEqual(result["metrics"]["baseline_accuracy"].iloc[0], control)
        self.assertEqual(folds["n_test"].sum(), len(rows))


    def test_single_class_and_insufficient_history(self) -> None:
        """Handle undefined AUC and refuse insufficient observations."""
        prices = _prices(list(range(1, 160)))
        metrics = predict(prices, "2024-01-01", "2024-08-01")["metrics"]
        self.assertIsNone(metrics["auc"].iloc[0])
        self.assertEqual(metrics["baseline_accuracy"].iloc[0], 1)
        with self.assertRaisesRegex(ValueError, "样本"):
            predict(prices, "2024-01-01", "2024-02-01")
