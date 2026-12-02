"""Financial and temporal invariants for the distribution and views research skills."""

import unittest

import numpy as np
import pandas as pd

from StockResearch.models.distribution import historical_tail, stationarity_diagnostics
from StockResearch.portfolio.views import posterior_returns
from StockResearch.research.engine import execute_plan
from StockResearch.research.research_schema import validate_plan
from StockResearch.skills import compose_skill


class CourseSkillTests(unittest.TestCase):
    def test_empirical_shortfall_uses_fractional_boundary_and_contiguous_history(self) -> None:
        daily = np.array([-0.12, -0.04, *([0.005] * 18)])
        prices = pd.DataFrame(
            {"A": np.r_[100.0, 100 * np.cumprod(1 + daily)]},
            index=pd.bdate_range("2024-01-02", periods=21),
        )
        result, audit = historical_tail(prices, 20, 0.075)
        self.assertAlmostEqual(result.iloc[-1, 0], (0.12 + 0.5 * 0.04) / 1.5)
        self.assertAlmostEqual(audit["tail_distribution"].iloc[0]["var_loss"], 0.04)
        self.assertTrue(result.iloc[:-1].isna().all().all())
        prices.iloc[7] = np.nan
        self.assertTrue(historical_tail(prices, 20, 0.075)[0].isna().all().all())

    def test_prior_and_view_endpoints_and_diagonal_case(self) -> None:
        covariance = np.diag([0.04, 0.16])
        views = np.array([0.14, 0.12])
        prior = np.array([0.10, 0.34])
        for confidence in (0.0, 0.3, 1.0):
            reference, posterior = posterior_returns(
                covariance,
                views,
                confidence,
                4.0,
                0.02,
            )
            np.testing.assert_allclose(reference, prior)
            np.testing.assert_allclose(posterior, prior + confidence * (views - prior))

    def test_stationarity_reports_contiguity_and_constants(self) -> None:
        dates = pd.bdate_range("2024-01-02", periods=105)
        rng = np.random.default_rng(9017)
        close = pd.DataFrame(
            {
                "A": 100 * np.exp(rng.normal(0, 0.01, len(dates)).cumsum()),
                "B": 101.0,
                "C": 100 * np.exp(rng.normal(0, 0.01, len(dates)).cumsum()),
            },
            index=dates,
        )
        close.loc[dates[-4], "C"] = np.nan
        frame = stationarity_diagnostics(close, 80, "log_return")["stationarity"].set_index(
            "symbol"
        )
        self.assertEqual(frame.loc["A", "status"], "ok")
        self.assertLessEqual(frame.loc["A", "adf_p"], 1.0)
        self.assertEqual(frame.loc["B", "status"], "constant_series")
        self.assertEqual(frame.loc["C", "status"], "insufficient_history")
        self.assertEqual(frame.loc["C", "observations"], 2)

    def test_skill_graph_clips_future_and_requires_upstream_views(self) -> None:
        dates = pd.bdate_range("2024-01-02", periods=130)
        advances = np.random.default_rng(814).normal(0.001, 0.012, (len(dates), 3))
        prices = pd.DataFrame(
            100 * np.exp(advances.cumsum(axis=0)), index=dates, columns=list("ABC")
        )
        nodes = []
        for skill, alias, bindings, options in [
            ("historical-tail-risk", "risk", {}, {"window": 40}),
            ("stationarity-tests", "tests", {}, {"window": 60}),
            ("time-series", "alpha", {}, {"window": 30, "method": "ar1"}),
            ("black-litterman-allocation", "mix", {"alpha": "alpha"}, {"lookback": 30}),
        ]:
            nodes.extend(
                compose_skill(
                    skill,
                    alias,
                    bindings,
                    options,
                )["nodes"]
            )
        plan = {"name": "Tail risk and model views", "nodes": nodes}
        start, end = dates[65].date().isoformat(), dates[110].date().isoformat()
        initial = execute_plan(
            plan,
            prices,
            start,
            end,
        )
        prices.loc[dates[111] :] *= 3
        revised = execute_plan(
            plan,
            prices,
            start,
            end,
        )
        for key, table in (("risk", "signals"), ("mix", "views"), ("tests", "stationarity")):
            pd.testing.assert_frame_equal(initial[key][table], revised[key][table])
        self.assertTrue(initial["mix"]["weights"].groupby("date").weight.sum().le(1.000001).all())
        del nodes[-1]["inputs"]["alpha"]
        with self.assertRaisesRegex(ValueError, "alpha"):
            validate_plan(plan)
