"""Numerical invariants of custom factor formulas."""

import unittest

import numpy as np
import pandas as pd

from StockResearch.expressions import evaluate_formula, validate_formula


class FormulaTests(unittest.TestCase):
    """Check causal windows, defined population and the formula grammar."""

    def test_observed_values_and_missing_history(self) -> None:
        dates = pd.date_range("2024-01-01", periods=5)
        prices = pd.DataFrame(
            {"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [8.0, 8.0, 8.0, 8.0, 8.0]}, index=dates
        )
        ranks = evaluate_formula("rank(ret(close,2))", prices)
        self.assertTrue(ranks.iloc[:2].isna().all().all())
        self.assertEqual(ranks.iloc[2].to_dict(), {"a": 1.0, "b": 0.5})
        signal = evaluate_formula("where(ret(close,2)>0,1,-1)", prices)
        self.assertTrue(signal.iloc[:2].isna().all().all())
        self.assertEqual(signal.iloc[-1].to_dict(), {"a": 1.0, "b": -1.0})

    def test_future_changes_leave_earlier_formulas_intact(self) -> None:
        dates = pd.date_range("2022-01-01", periods=100)
        prices = pd.DataFrame(
            {"a": 10 + np.arange(100) ** 1.2, "b": 50 + np.sin(np.arange(100))}, index=dates
        )
        perturbed = prices.copy()
        perturbed.iloc[80:, 0] *= 9
        formula = "rank(mean(ret(close,1),12)) - rank(std(ret(close,1),20))"
        pd.testing.assert_frame_equal(
            evaluate_formula(formula, prices).iloc[:80],
            evaluate_formula(formula, perturbed).iloc[:80],
        )

    def test_invalid_or_forward_operators_are_rejected(self) -> None:
        for formula in (
            "lag(close,-1)",
            "ret(close,0)",
            "close.shift(-3)",
            "close[4:]",
            "corr(close,volume,1)",
            "abs(volume, 2)",
            "clip(close,9,1)",
            "3+2",
        ):
            with self.subTest(formula=formula), self.assertRaises(ValueError):
                validate_formula(formula)

    def test_turnover_feature_from_observed_volume(self) -> None:
        dates = pd.date_range("2024-01-01", periods=3)
        prices = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=dates)
        bars = pd.DataFrame({"date": dates, "symbol": ["a"] * 3, "volume": [100, 200, 300]})
        result = evaluate_formula("volume/mean(volume,2)", prices, bars)
        self.assertAlmostEqual(result.iloc[2, 0], 300 / 250)
