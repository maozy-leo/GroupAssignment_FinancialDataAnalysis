"""Reproduce multi-strategy plans against deterministic quotes, entirely offline."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import duckdb

from orchestration import ChatService
from orchestration.assessment import _check_baselines, summaries
from orchestration.design import Design, Scope, Task
from research_tools.contracts import Variant


QUESTION = "比较 10/40 双均线策略和 20 日动量策略，分别检验不同交易成本并分析等权组合风险。"
SCOPE = Scope(
    universe=["600519.SH", "000858.SZ"],
    start="2024-01-02",
    end="2024-12-31",
    slippage=0.0003,
    variants=[Variant(fast=10, slow=40)],
    lookback=20,
)


def _market(path: Path) -> None:
    """Create test prices with different trend frequencies and no ingestion timestamps.

    Args:
        path: A new, test-local DuckDB file.

    Returns:
        None. The temporary catalog contains daily quotes for both test assets.
    """
    with duckdb.connect(str(path)) as database:
        database.execute("""
            CREATE TABLE prices AS
            SELECT d::DATE AS date, symbol, true AS tradable, false AS is_st,
                   100 + 12 * sin(i / frequency) + i / 200 AS adj_close
            FROM generate_series(DATE '2023-01-03', DATE '2024-12-31',
                                 INTERVAL 1 DAY) WITH ORDINALITY AS days(d, i)
            CROSS JOIN (VALUES ('600519.SH', 10), ('000858.SZ', 22)) stocks(symbol, frequency)
            WHERE isodow(d) <= 5
        """)


def _split_plan() -> Design:
    """Recreate the planner's separate backtests, joint comparison and two cost branches.

    Returns:
        A DAG covering explicit, textual and inherited strategy selection.
    """
    return Design(
        scope=SCOPE,
        tasks=[
            Task(id="quotes", objective="prepare", goal="冻结行情"),
            Task(
                id="first",
                objective="backtest",
                goal="评估双均线策略",
                parents=["quotes"],
            ),
            Task(
                id="second",
                objective="backtest",
                strategy="momentum",
                goal="评估第二种策略",
                parents=["quotes"],
            ),
            Task(
                id="comparison",
                objective="comparison",
                goal="比较两种策略",
                parents=["first", "second"],
            ),
            Task(
                id="fees_a",
                objective="costs",
                goal="检验 10/40 双均线的成本敏感度",
                parents=["first"],
            ),
            Task(
                id="fees_b",
                objective="costs",
                goal="检验上游策略的成本敏感度",
                parents=["second"],
            ),
        ],
    )


class StrategyRoutingTests(TestCase):
    """Verify that labels, fee assumptions and direction-specific evidence agree."""

    def setUp(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        path = home / "quotes.duckdb"
        _market(path)
        self.enterContext(patch("financial_core.data.DATABASE", path))
        self.enterContext(patch.dict("os.environ", {"RESEARCH_OFFLINE": "1"}))
        self.enterContext(patch("requests.post", side_effect=AssertionError))
        self.service = ChatService(home)


    def _run(self, plan: Design) -> dict:
        """Exercise orchestration and the actual reviewer with a fixed planner answer.

        Args:
            plan: Validated multi-strategy graph.

        Returns:
            Completed message with all tool references and reviewed metrics.
        """
        planner = self.service.agent.planner
        with patch.object(planner, "plan", return_value=(plan, "测试规划")):
            reply = self.service.run(self.service.create(), QUESTION)
        self.assertEqual(reply["status"], "succeeded", reply["content"])
        self.assertTrue(_check_baselines(reply["tasks"]))
        return reply


    def test_independent_backtests_and_parent_bound_costs(self) -> None:
        """Require one baseline and one cost grid per distinct signal."""
        reply = self._run(_split_plan())
        evidence = summaries(reply["tasks"])
        runs = [entry for entry in evidence if entry["tool"] == "backtest_strategy"]
        costs = [entry for entry in evidence if entry["tool"] == "transaction_cost_test"]
        self.assertEqual(len(runs), 2)
        self.assertEqual(len(costs), 2)
        self.assertEqual({item["strategy_label"] for item in costs}, {"MA_10_40", "Momentum_20"})
        self.assertNotEqual(runs[0]["metrics"]["total_return"], runs[1]["metrics"]["total_return"])
        self.assertEqual(runs[0]["parameters"]["parameters"], {"fast": 10, "slow": 40})
        self.assertEqual(runs[1]["parameters"]["parameters"], {"lookback": 20})
        for baseline, grid in zip(runs, costs, strict=True):
            self.assertEqual(baseline["strategy_label"], grid["strategy_label"])
            self.assertEqual(baseline["dataset_id"], grid["dataset_id"])
            self.assertEqual(grid["parameters"]["execution"]["slippage"], 0.0003)
            self.assertAlmostEqual(
                grid["metrics"]["cost_1.0x_total_return"],
                baseline["metrics"]["total_return"],
            )
        inspected = next(item for item in evidence if item["tool"] == "inspect_dataset")
        self.assertEqual(inspected["missing_by_column"], {"updated_at": inspected["metrics"]["n_rows"]})
        self.assertEqual(inspected["metrics"]["missing_adj_close"], 0)

        # An incorrectly tagged signal must not survive independent comparison.
        reply["tasks"][2]["results"][0]["provenance"]["strategy_label"] = "MA_10_40"
        with self.assertRaisesRegex(ValueError, "不一致"):
            _check_baselines(reply["tasks"])


    def test_grouped_comparison_costs_and_independent_risk(self) -> None:
        """A single shared cost task must cover both strategies, each exactly once."""
        plan = self.service.agent.planner.compose(SCOPE, ["comparison", "costs", "risk"], QUESTION)
        reply = self._run(plan)
        evidence = summaries(reply["tasks"])
        comparison = next(item for item in evidence if item["tool"] == "compare_strategies")
        costs = [item for item in evidence if item["tool"] == "transaction_cost_test"]
        self.assertEqual(len(costs), 2)
        self.assertNotEqual(costs[0]["summary"], costs[1]["summary"])
        for item in costs:
            key = f"{item['strategy_label']}_max_drawdown"
            self.assertAlmostEqual(item["metrics"]["cost_1.0x_max_drawdown"], comparison["metrics"][key])
        risk = next(item for item in evidence if item["tool"] == "analyze_risk")
        self.assertEqual(risk["portfolio_weights"], {"600519.SH": 0.5, "000858.SZ": 0.5})
        self.assertAlmostEqual(risk["metrics"]["weight_hhi"], 0.5)
        self.assertTrue(risk["warnings"])
