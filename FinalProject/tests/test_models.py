"""Numerical and point-in-time checks for strategy and time-series tools."""

import unittest

import numpy as np
import pandas as pd

from FinalProject.analytics.strategies import run_strategy, walk_forward_predictions
from FinalProject.analytics.timeseries import (
    GarchFit,
    _project_variance,
    evaluate_forecast,
    garch_risk_forecasts,
    run_volatility,
)
from FinalProject.contracts import ResearchError, preset, validate_result


class ModelTests(unittest.TestCase):
    """Exercise the research tools on a reproducible stochastic price path."""

    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(301)
        dates = pd.bdate_range("2020-01-02", periods=320)
        cls.prices = pd.Series(
            np.exp(rng.normal(0.0001, 0.014, size=len(dates)).cumsum()) * 100,
            index=dates,
            name="510050.SH",
        )

    def test_labels_and_training_cutoff(self) -> None:
        close = self.prices
        signal_dates = close.index[170:214]
        forecasts = walk_forward_predictions(
            close,
            signal_dates,
            horizon=5,
            train_window=90,
        )
        self.assertTrue(forecasts.index.equals(signal_dates))
        self.assertTrue((forecasts.train_label_end <= forecasts.index).all())
        self.assertEqual(forecasts.target_start.iloc[0], close.index[171])
        self.assertEqual(forecasts.target_end.iloc[0], close.index[176])
        self.assertAlmostEqual(
            forecasts.forward_return.iloc[0], close.iloc[176] / close.iloc[171] - 1
        )

        changed = close.copy()
        changed.iloc[196:] *= np.linspace(0.8, 1.4, len(close) - 196)
        alternate = walk_forward_predictions(
            changed,
            signal_dates,
            horizon=5,
            train_window=90,
        )
        np.testing.assert_allclose(
            forecasts.loc[: close.index[195], "probability"],
            alternate.loc[: close.index[195], "probability"],
        )

    def test_tree_matches_causal_folds_and_is_reproducible(self) -> None:
        dates = self.prices.index[160:225]
        settings = {"horizon": 3, "train_window": 90}
        tree = walk_forward_predictions(
            self.prices,
            dates,
            classifier="decision_tree",
            **settings,
        )
        repeat = walk_forward_predictions(
            self.prices,
            dates,
            classifier="decision_tree",
            **settings,
        )
        pd.testing.assert_frame_equal(tree, repeat)
        linear = walk_forward_predictions(self.prices, dates, **settings)
        fold_fields = ["fold", "train_label_end", "target_start", "target_end", "actual"]
        pd.testing.assert_frame_equal(tree[fold_fields], linear[fold_fields])
        self.assertFalse(tree.probability.equals(linear.probability))

        changed = self.prices.copy()
        changed.iloc[190:] *= 1.25
        alternative = walk_forward_predictions(
            changed,
            dates,
            classifier="decision_tree",
            **settings,
        )
        cutoff = self.prices.index[189]
        pd.testing.assert_series_equal(
            tree.probability.loc[:cutoff], alternative.probability.loc[:cutoff]
        )

        request = preset("strategy_backtest")
        request.update(start=str(dates[0].date()), end=str(dates[-1].date()))
        request["parameters"]["classifier"] = "decision_tree"
        results, tables = run_strategy(self.prices.to_frame(), None, request)
        for result in results:
            validate_result(result)
        self.assertEqual(
            set(tables["comparison"]["strategy_id"]), {"buy_hold", "dual_ma", "decision_tree"}
        )
        self.assertEqual(set(tables["predictions"]["classifier"]), {"decision_tree"})

    def test_garch_holding_period_recurrence(self) -> None:
        returns = np.array([0.01, -0.03, 0.04])
        fit = GarchFit(
            omega=0.0001,
            alpha=0.1,
            beta=0.7,
            aic=0,
        )
        variance = float(np.mean(returns**2))
        for observed in returns:
            variance = fit.omega + fit.alpha * observed**2 + fit.beta * variance
        second = fit.omega + (fit.alpha + fit.beta) * variance
        third = fit.omega + (fit.alpha + fit.beta) * second

        actual = _project_variance(
            returns,
            fit,
            horizon=2,
            skipped_bars=1,
        )
        self.assertAlmostEqual(actual, second + third)

    def test_risk_forecasts_do_not_see_future_prices(self) -> None:
        origins = self.prices.index[145:176:5]
        first = garch_risk_forecasts(
            self.prices,
            origins,
            horizon=5,
            lookback=50,
        )
        later = self.prices.copy()
        later.iloc[156:] *= 1.3
        second = garch_risk_forecasts(
            later,
            origins,
            horizon=5,
            lookback=50,
        )
        np.testing.assert_allclose(first.iloc[:3], second.iloc[:3])

    def test_known_interval_coverage(self) -> None:
        rows = pd.DataFrame(
            {
                "model": ["rolling"] * 4,
                "actual": [0.1, -0.1, 0.3, np.nan],
                "lower": [-0.1] * 4,
                "upper": [0.1] * 4,
                "point_forecast": [0.0] * 4,
            }
        )
        scores = evaluate_forecast(rows).iloc[0]
        self.assertAlmostEqual(scores.coverage, 2 / 3)
        self.assertAlmostEqual(scores.mean_width, 0.2)
        self.assertEqual(scores.breaches, 1)
        self.assertEqual(scores.observations, 3)

    def test_strategy_uses_common_sample_and_delayed_execution(self) -> None:
        request = preset("strategy_backtest")
        request.update(
            start=str(self.prices.index[180].date()), end=str(self.prices.index[250].date())
        )
        results, tables = run_strategy(self.prices.to_frame(), None, request)
        for result in results:
            validate_result(result)
        self.assertEqual(tables["comparison"].shape[0], 3)
        trades = tables["trades"]
        self.assertTrue((trades["executed_at"] > trades["signal_at"]).all())
        self.assertEqual(tables["nav"].groupby("strategy_id").size().nunique(), 1)
        self.assertEqual(len(tables["validation"]), 4)

        request["start"] = str(self.prices.index[10].date())
        with self.assertRaises(ResearchError):
            run_strategy(self.prices.to_frame(), None, request)

    def test_diagnostic_and_forecast_outputs(self) -> None:
        request = preset("volatility_forecast")
        request.update(
            {
                "instruments": [self.prices.name],
                "start": str(self.prices.index[170].date()),
                "end": str(self.prices.index[250].date()),
            }
        )
        request["parameters"]["forecast_horizon"] = 3
        results, tables = run_volatility(self.prices.to_frame(), None, request)
        for result in results:
            validate_result(result)
        forecasts = tables["forecasts"]
        self.assertTrue((forecasts["as_of"] < forecasts["date"]).all())
        self.assertTrue((forecasts.lower < forecasts.upper).all())
        counts = forecasts.groupby("model").size()
        self.assertTrue((counts == 81).all())
        latest = tables["latest_forecast"]
        self.assertTrue(latest["actual"].isna().all())
        self.assertEqual(set(latest["model"]), {"garch", "rolling"})


if __name__ == "__main__":
    unittest.main()
