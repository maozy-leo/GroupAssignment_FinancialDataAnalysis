"""Verify selected skill enforcement, causal forecasting and local factor-test contracts."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from StockResearch import engine
from StockResearch.backtesting.lab import build_plan
from StockResearch.market import DEFAULT_DB, StockMarket
from StockResearch.models.autoregression import rolling_autoregression
from StockResearch.models.supervised import fit_forecasts
from StockResearch.research_schema import TOOLS
from StockResearch.skills import compose_skill, load_skill
from StockResearch.workspace.planner import _PlanningSession


class WorkbenchContracts(unittest.TestCase):
    """Enforce declared skill use and preserve feature versions in executable graphs."""

    def test_required_skill_must_be_in_the_submitted_graph(self) -> None:
        session = _PlanningSession(
            {"selected_skills": ["volatility-model"]},
            engine.tool_catalog(),
            engine.validate_plan,
            None,
            True,
        )
        session.observe("load_skill", {"name": "volatility-model"})
        submission = {
            "message": "估计风险",
            "brief": {"factor_preferences": [], "steps": [], "assumptions": []},
            "market_request": {
                "symbols": ["600036.SH"],
                "start": "2024-01-02",
                "end": "2024-12-31",
            },
            "plan": {"name": "条件波动率", "nodes": []},
        }
        with self.assertRaisesRegex(ValueError, "volatility-model"):
            session._plan(submission, "unit")
        session.observe(
            "compose_skill",
            {
                "name": "volatility-model",
                "alias": "risk",
                "bindings": {},
                "options": {"method": "ewma"},
            },
        )
        submission["plan"]["nodes"] = [{"use": "risk"}]
        proposal = session._plan(submission, "unit")
        self.assertEqual(proposal.plan["nodes"][0]["params"]["method"], "ewma")
        self.assertTrue(proposal.skills[0]["composed"])

    def test_skill_and_standalone_backtest_share_costs_and_library_revision(self) -> None:
        plan, meta = build_plan(
            "research.example", "fl_" + "a" * 64, {"direction": "ascending", "slippage_bps": 9}
        )
        self.assertEqual(meta["sha256"], load_skill("factor-backtest")["sha256"])
        self.assertEqual(plan["nodes"][0]["params"]["library_revision"], "fl_" + "a" * 64)
        engine.validate_plan(plan)
        ledgers = [node for node in plan["nodes"] if node["tool"] == "backtest"]
        self.assertEqual(len(ledgers), 2)
        self.assertEqual(ledgers[0]["params"], ledgers[1]["params"])
        self.assertEqual(ledgers[0]["params"]["slippage_bps"], 9)


class ForecastOrigins(unittest.TestCase):
    """Truncation of later observations cannot change earlier fitted values."""

    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_DB.exists():
            raise unittest.SkipTest("缺少已保存的真实日线样本。")
        market = StockMarket(DEFAULT_DB)
        records = [
            r for r in market.snapshots() if r["session_count"] >= 240 and len(r["symbols"]) >= 3
        ]
        if not records:
            raise unittest.SkipTest("需要三只股票至少240个交易日的真实样本。")
        cls.prices = market.prices(records[0]["snapshot_id"]).iloc[:240, :3].dropna(axis=1)

    def test_ar_forecast_is_stable_under_future_truncation(self) -> None:
        values = np.log(self.prices).diff()
        params = {"ar_order": 3, "window": 40, "horizon": 5, "refit_every": 9}
        forecasts, fits = rolling_autoregression(values, params)
        short, _ = rolling_autoregression(values.iloc[:163], params)
        pd.testing.assert_frame_equal(forecasts.iloc[:163], short)
        self.assertTrue(fits["stable"].any())
        self.assertTrue((fits["train_end"] == fits["date"]).all())

    def test_elastic_net_and_tree_use_only_matured_training_labels(self) -> None:
        for name in ("elastic-net-blend", "tree-factor-blend"):
            fragment = compose_skill(
                name,
                "forecast",
                {"first": "mom", "second": "risk"},
                {"window": 40, "refit_every": 21},
            )
            params = {
                k: v["default"] for k, v in TOOLS["learn"]["parameters"]["properties"].items()
            }
            params.update(fragment["nodes"][0]["params"])
            features = {
                "mom": self.prices.pct_change(5),
                "risk": self.prices.pct_change().rolling(10).std(),
            }
            predictions, tables = fit_forecasts(
                self.prices,
                None,
                features,
                params,
            )
            subset = self.prices.iloc[:180]
            earlier, _ = fit_forecasts(
                subset,
                None,
                {k: v.loc[subset.index] for k, v in features.items()},
                params,
            )
            pd.testing.assert_frame_equal(predictions.loc[subset.index], earlier)
            self.assertTrue((tables["fits"]["last_label_date"] <= tables["fits"]["date"]).all())
            self.assertFalse(tables["importance"].empty)
