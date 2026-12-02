"""Factor weight solver, warmup, missing cross-sections and point-in-time checks."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from StockResearch.factor_optimizer import _ic_weights, fit_factor_blend


class FactorAllocationTests(unittest.TestCase):
    """Verify the numerical optimization and time convention with hand-built fixtures."""

    def test_known_bounded_solution(self) -> None:
        history = pd.DataFrame({"strong": [1.0] * 12, "opposing": [-1.0] * 12})
        params = {"risk_aversion": 2.0, "shrinkage": 0.2, "max_weight": 0.7}
        np.testing.assert_allclose(_ic_weights(history, params), [0.7, 0.3], atol=1e-8)

    def test_maturity_and_prefix_invariance(self) -> None:
        index = pd.bdate_range("2021-01-04", periods=130)
        rng = np.random.default_rng(2026)
        prices = pd.DataFrame(np.exp(rng.normal(0, 0.014, (130, 5)).cumsum(axis=0)), index=index)
        dates = {"positive": prices.pct_change(2), "reversal": -prices.pct_change(4)}
        dates["positive"].iloc[70:74, 2] = np.nan
        params = {
            "window": 30,
            "horizon": 3,
            "refit_every": 6,
            "min_observations": 12,
            "risk_aversion": 3.0,
            "shrinkage": 0.25,
            "max_weight": 0.7,
        }
        score, audit = fit_factor_blend(
            prices,
            None,
            dates,
            params,
        )
        cutoff = index[95]
        past, truncated = fit_factor_blend(
            prices.loc[:cutoff],
            None,
            dates,
            params,
        )
        pd.testing.assert_frame_equal(past, score.loc[:cutoff])
        prefix = audit["factor_weights"]
        pd.testing.assert_frame_equal(
            prefix.loc[prefix.date <= cutoff], truncated["factor_weights"]
        )
        self.assertTrue((audit["fit_audit"].last_label_date <= audit["fit_audit"].date).all())
        self.assertTrue((audit["ic_history"].date < audit["ic_history"].label_date).all())
        self.assertLessEqual(audit["ic_history"].label_date.max(), index[-1])
        np.testing.assert_allclose(prefix.groupby("date").weight.sum(), 1.0, atol=1e-8)
        self.assertTrue((prefix.weight <= 0.7 + 1e-8).all())
        self.assertTrue(score.iloc[:12].isna().all().all())
        self.assertTrue(score.iloc[70:74, 2].isna().all())

    def test_infeasible_cap_is_explicit(self) -> None:
        prices = pd.DataFrame(np.ones((60, 4)))
        params = {"window": 25, "min_observations": 20, "max_weight": 0.4}
        with self.assertRaisesRegex(ValueError, "上限"):
            fit_factor_blend(
                prices,
                None,
                {"one": prices, "two": prices},
                params,
            )
