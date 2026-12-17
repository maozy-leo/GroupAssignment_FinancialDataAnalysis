"""Frozen-sample and information-timing tests for the L2 time-series tools."""

import unittest

import numpy as np
import pandas as pd
from scipy.stats import binom, chi2

from financial_core.volatility import compare_variances
from notebooks.offline import Study


def _synthetic_pair() -> pd.DataFrame:
    """Generate two log prices with a shared trend and stationary residual.

    Returns:
        Daily quotes [2 × 400 observations, fields] with five warmup sessions.
    """
    random = np.random.default_rng(240101)
    dates = pd.bdate_range("2020-01-01", periods=400)
    common = random.normal(0.0, 0.01, len(dates)).cumsum()
    residual = random.normal(0.0, 0.003, len(dates))
    levels = {"601398.SH": 1.2 + 0.7 * common + residual, "601288.SH": 1 + common}
    frames = [
        pd.DataFrame({
            "date": dates,
            "symbol": symbol,
            "adj_close": np.exp(values),
            "tradable": True,
            "is_evaluation": dates >= dates[5],
        })
        for symbol, values in levels.items()
    ]
    return pd.concat(frames, ignore_index=True)


class TimeSeriesTests(unittest.TestCase):
    """Use only synthetic in-memory data without database access or network."""

    def setUp(self) -> None:
        """Prepare a common holdout and a single-symbol view."""
        self.prices = _synthetic_pair()
        self.single = self.prices.loc[self.prices.symbol.eq("601398.SH")].copy()
        self.split = 300
        self.settings = {
            "dataset_id": "prices",
            "oos_start": self.single.date.iloc[self.split].date().isoformat(),
        }


    def test_diagnosis_uses_training_period_only(self) -> None:
        """Future observations and warmup rows must never enter diagnostic tests."""
        lab = Study(self.prices)
        result = lab.run("diagnose_time_series", **self.settings)
        self.assertEqual(result.metrics["train_days"], self.split - 5)
        rows = lab.table(result, "diagnostics")
        self.assertTrue(rows["return_days"].eq(self.split - 5).all())
        self.assertEqual(set(rows["symbol"]), set(self.prices["symbol"]))
        self.assertEqual(result.provenance["train_end"], str(self.single.date.iloc[299].date()))

        altered = self.prices.copy()
        altered.loc[altered.date.ge(self.settings["oos_start"]), "adj_close"] *= 2
        comparison = Study(altered).run("diagnose_time_series", **self.settings)
        self.assertEqual(result.metrics, comparison.metrics)


    def test_rolling_ar_uses_strict_prior_window(self) -> None:
        """Recover the first AR(1) fit directly and verify all test dates."""
        lab = Study(self.single)
        result = lab.run(
            "forecast_ar",
            **self.settings,
            window=150,
            lags=1,
        )
        rows = lab.table(result, "ar_forecasts")
        self.assertTrue(rows.train_end.lt(rows.date).all())
        self.assertEqual(rows.train_start.iloc[0], self.single.date.iloc[150])
        returns = np.log(self.single.adj_close).diff()
        training = returns.iloc[150:300].to_numpy()
        slope, intercept = np.polyfit(training[:-1], training[1:], 1)
        expected = intercept + slope * training[-1]
        self.assertAlmostEqual(rows.predicted.iloc[0], expected)
        np.testing.assert_allclose(rows.actual, returns.iloc[300:])
        squared_error = rows.actual.sub(rows.predicted).pow(2)
        relative_score = 1 - squared_error.sum() / rows.actual.pow(2).sum()
        self.assertAlmostEqual(relative_score, result.metrics["ar_oos_r2"])


    def test_no_forecast_uses_the_target_in_its_own_fit(self) -> None:
        """A shock on date t may only affect forecasts starting at t+1."""
        altered = self.single.copy()
        altered.loc[321:, "adj_close"] *= 1.2
        for tool, table, columns in (
            ("forecast_ar", "ar_forecasts", ["predicted"]),
            ("forecast_volatility", "variance_forecasts", ["historical", "ewma", "garch"]),
        ):
            with self.subTest(tool=tool):
                outputs: list[pd.DataFrame] = []
                for prices in (self.single, altered):
                    lab = Study(prices)
                    result = lab.run(tool, **self.settings, window=200)
                    outputs.append(lab.table(result, table)[columns])
                original, shocked = outputs
                np.testing.assert_allclose(original.iloc[:22], shocked.iloc[:22])
                self.assertFalse(np.allclose(original.iloc[22], shocked.iloc[22]))


    def test_variance_recursions_and_coverage(self) -> None:
        """Check block boundaries, variance units, QLIKE and the Kupiec likelihood."""
        lab = Study(self.single)
        result = lab.run(
            "forecast_volatility",
            **self.settings,
            window=200,
            refit_every=20,
        )
        rows = lab.table(result, "variance_forecasts")
        fits = lab.table(result, "garch_fits")
        self.assertEqual(len(fits), 5)
        self.assertTrue(fits.train_end.lt(fits.first_forecast).all())
        self.assertTrue(rows.as_of.lt(rows.date).all())
        training = np.log(self.single.adj_close).diff().iloc[100:300]
        self.assertAlmostEqual(rows.historical.iloc[0], training.pow(2).mean())
        self.assertAlmostEqual(rows.ewma.iloc[0], rows.historical.iloc[0])
        squared = rows.actual.pow(2)
        updated = 0.94 * rows.ewma + 0.06 * squared
        np.testing.assert_allclose(rows.ewma.iloc[1:], updated.iloc[:-1])
        for index, fit in fits.iterrows():
            block = rows.iloc[index * 20:(index + 1) * 20]
            self.assertEqual(block.date.iloc[0], fit.first_forecast)
            self.assertAlmostEqual(block.garch.iloc[0], fit.first_variance)
            path = fit.omega + fit.alpha * block.actual.pow(2) + fit.beta * block.garch
            np.testing.assert_allclose(block.garch.iloc[1:], path.iloc[:-1])

        for name in ("historical", "ewma", "garch"):
            losses = np.log(rows[name]) + squared / rows[name]
            self.assertAlmostEqual(losses.mean(), result.metrics[f"{name}_qlike"])
            n_days = len(rows)
            hits = int((-rows.actual > rows[f"{name}_var"]).sum())
            alternative = binom.logpmf(hits, n_days, hits / n_days)
            null = binom.logpmf(hits, n_days, 0.05)
            p_value = chi2.sf(2 * (alternative - null), 1)
            self.assertAlmostEqual(p_value, result.metrics[f"{name}_kupiec_p"])


    def test_zero_breaches_are_valid(self) -> None:
        """A quiet test period admits a finite likelihood even with no exceptions."""
        returns = np.log(self.single.set_index("date").adj_close).diff().dropna()
        returns.loc[self.settings["oos_start"]:] = 0.001
        tables = compare_variances(
            returns,
            self.settings["oos_start"],
            window=200,
            refit_every=100,
        )
        scores = tables["volatility_scores"]
        self.assertTrue(scores.breaches.eq(0).all())
        self.assertTrue(scores.kupiec_p.between(0, 1).all())


    def test_pair_orientation_and_frozen_scale(self) -> None:
        """Verify spread standardization, ECM timing and invariant fit after a break."""
        options = {**self.settings, "dependent": "601398.SH"}
        lab = Study(self.prices)
        result = lab.run("test_cointegration", **options)
        spread = lab.table(result, "spread")
        training = spread.loc[~spread.is_oos, "z_score"]
        self.assertAlmostEqual(training.mean(), 0)
        self.assertAlmostEqual(training.std(), 1)
        self.assertLess(result.metrics["eg_p"], 0.05)
        self.assertAlmostEqual(result.metrics["hedge_beta"], 0.7, delta=0.03)
        self.assertEqual(result.metrics["regressor"], "601288.SH")
        predictions = lab.table(result, "ecm_forecasts")
        self.assertTrue(predictions.as_of.lt(predictions.date).all())

        changed = self.prices.copy()
        changed.loc[300:399, "adj_close"] *= 1.5
        changed_lab = Study(changed)
        broken = changed_lab.run("test_cointegration", **options)
        for field in ("eg_stat", "hedge_beta", "train_spread_sd", "ecm_adjustment"):
            self.assertEqual(result.metrics[field], broken.metrics[field])
        altered = changed_lab.table(broken, "ecm_forecasts")
        self.assertAlmostEqual(altered.predicted.iloc[0], predictions.predicted.iloc[0])
        self.assertGreater(broken.metrics["oos_mean_z"], 20)


    def test_invalid_samples(self) -> None:
        """Fail on incomplete data, inadmissible parameters and rank deficiencies."""
        lab = Study(self.single)
        with self.assertRaisesRegex(ValueError, "INSUFFICIENT_DATA"):
            lab.run("forecast_ar", **self.settings)
        with self.assertRaisesRegex(ValueError, "INVALID_INPUT"):
            lab.run("forecast_volatility", **self.settings, decay=1.0)
        with self.assertRaisesRegex(ValueError, "两只股票"):
            lab.run("test_cointegration", **self.settings, dependent="601398.SH")
        with self.assertRaisesRegex(ValueError, "常数"):
            Study(self.single.assign(adj_close=1.0)).run("diagnose_time_series", **self.settings)

        missing = Study(self.prices.drop(index=20))
        with self.assertRaisesRegex(ValueError, "缺失报价"):
            missing.run("test_cointegration", **self.settings, dependent="601398.SH")
        duplicate = self.prices.copy()
        duplicate["adj_close"] = np.tile(self.single.adj_close, 2)
        with self.assertRaisesRegex(ValueError, "共线"):
            Study(duplicate).run("test_cointegration", **self.settings, dependent="601398.SH")
