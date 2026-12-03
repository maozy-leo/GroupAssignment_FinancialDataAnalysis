"""Regression coverage for generated signals, dated groups and timed portfolios."""

from __future__ import annotations

from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from StockResearch.backtesting.portfolio import portfolio_plan
from StockResearch.models.factor_code import FactorProgram, check_factor_code
from StockResearch.models.signals import evaluate_signal
from StockResearch.research.engine import execute_plan
from StockResearch.research.research_schema import tool_catalog, validate_plan
from StockResearch.tests.test_engine import price_fixture
from StockResearch.workspace.factor_agent import generate_factor
from StockResearch.workspace.planner import _PlanningSession


class DailyResearchTests(TestCase):
    def test_factor_body_aligns_bars_and_preserves_missing_history(self) -> None:
        prices, bars = price_fixture()
        body = "intraday = close / open - 1\nreturn diff(intraday, 2)"
        actual = FactorProgram.parse(body).compute(prices, bars.iloc[::-1])
        opening = bars.pivot(index="date", columns="symbol", values="adj_open").reindex_like(prices)
        pd.testing.assert_frame_equal(actual, (prices / opening - 1).diff(2))
        self.assertGreater(check_factor_code(body), 0)

    def test_rejects_undefined_or_forward_looking_code_before_execution(self) -> None:
        for body in (
            "return lag(close, -1)",
            "for x in close: pass\nreturn close",
            "return close.shift(1)",
            "return unknown + close",
            "x = close - close\nreturn x / x",
        ):
            with self.subTest(body=body), self.assertRaises(ValueError):
                check_factor_code(body)

    def test_generator_repairs_invalid_calculation_before_returning_node(self) -> None:
        client = Mock()
        responses = []
        for content in ('{"body":"lag(close, -1)"}', '{"body":"rank(ret(close, 10))"}'):
            reply = Mock()
            reply.choices = [Mock(message=Mock(content=content))]
            responses.append(reply)
        client.chat.completions.create.side_effect = responses
        result = generate_factor(client, "test", "10日动量排名")
        self.assertTrue(result["test"]["prefix_invariance"])
        self.assertEqual(result["params"]["body"], "rank(ret(close, 10))")
        self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_plan_freezes_tested_factor_without_an_unrelated_recipe(self) -> None:
        session = _PlanningSession(
            context={},
            catalog=tool_catalog(),
            validate=validate_plan,
            read_artifact=None,
            conversational=True,
        )
        client = Mock()
        reply = Mock()
        reply.choices = [Mock(message=Mock(content='{"body":"rank(ret(close, 20))"}'))]
        client.chat.completions.create.return_value = reply
        with patch("StockResearch.workspace.planner._connection", return_value=(client, "test")):
            output = session.observe(
                "generate_factor", {"alias": "momentum", "definition": "20日动量"}
            )
        turn = session.finish(
            "submit_research",
            {
                "message": "动量因子",
                "brief": {"factor_preferences": [], "steps": [], "assumptions": []},
                "plan": {"name": "动量", "nodes": [{"use": "momentum"}]},
                "market_request": {
                    "symbols": ["000001.SZ"],
                    "start": "2024-01-02",
                    "end": "2024-03-29",
                },
            },
            "test",
        )
        self.assertEqual(turn.plan["nodes"], [output["node"]])
        self.assertEqual(turn.skills, [])
        client.close.assert_called_once()

    def test_groups_are_formed_before_missing_future_returns_are_known(self) -> None:
        dates = pd.date_range("2024-03-01", periods=2)
        scores = pd.DataFrame([range(10), range(10)], index=dates, dtype=float)
        labels = scores / 100
        labels.iloc[0, :2] = np.nan
        result = evaluate_signal(
            scores,
            labels,
            pd.Series(dates + pd.Timedelta(days=1), index=dates),
            5,
        )
        first = result["quantiles"].query("date == @dates[0]").set_index("group")
        self.assertEqual(first.loc[1, "members"], 2)
        self.assertEqual(first.loc[1, "observations"], 0)
        self.assertTrue(pd.isna(first.loc[1, "forward_return"]))
        self.assertAlmostEqual(first.loc[2, "forward_return"], 0.025)
        np.testing.assert_allclose(result["ic"].cumulative_rank_ic, [1, 2])

    def test_closed_gate_holds_cash_and_benchmark_pays_configured_costs(self) -> None:
        prices, bars = price_fixture()
        plan = portfolio_plan(
            {"method": "min_variance", "frequency": "weekly", "lookback": 10},
            {"commission_bps": 5},
            {"timing": "close < 0"},
        )
        result = execute_plan(
            plan,
            prices,
            "2022-06-01",
            "2022-08-31",
            bars,
        )
        self.assertTrue(result["timed"]["weights"].weight.eq(0).all())
        self.assertTrue(result["strategy"]["nav"].nav.eq(1).all())
        self.assertGreater(result["benchmark"]["nav"].cost.sum(), 0)
