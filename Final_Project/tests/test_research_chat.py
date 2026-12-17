"""Offline conversation, evidence, feedback and DAG tests using a private DuckDB."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import duckdb
from pydantic import ValidationError

from orchestration import ChatService
from orchestration.assessment import summaries
from orchestration.design import Design, Scope, Task
from orchestration.operators import Assignment, DataAgent, ToolAgent
from research_tools import RESEARCH_REGISTRY, ToolResult
from workspace.artifacts import ArtifactContext


QUESTION = "回测 600519.SH 2024-01-02 至 2024-12-31 的 10/40 双均线策略"


def _create_market(path: Path) -> None:
    """Build deterministic test quotes without reading the production market.

    Args:
        path: New DuckDB file inside the per-test temporary directory.

    Returns:
        None. Creates an oscillating series with enough pre-start trading days.
    """
    with duckdb.connect(str(path)) as connection:
        connection.execute("""
            CREATE TABLE stock_names AS
            SELECT '600519.SH' AS symbol, '样本证券' AS stock_name
        """)
        connection.execute("""
            CREATE TABLE prices AS
            SELECT d::DATE AS date, '600519.SH' AS symbol,
                   100 + 4 * sin(i / 12) + 0.01 * i AS adj_close,
                   true AS tradable, false AS is_st
            FROM generate_series(DATE '2022-01-03', DATE '2025-12-31',
                                 INTERVAL 1 DAY) WITH ORDINALITY AS days(d, i)
            WHERE isodow(d) <= 5
        """)


def _artifact(reply: dict, kind: str) -> str:
    return next(ref["id"] for ref in reply["artifacts"] if ref["type"] == kind)


def _result(reply: dict, tool: str) -> dict:
    return next(
        result
        for task in reply["tasks"]
        for result in task["results"]
        if result["tool"] == tool
    )


class ResearchChatTests(unittest.TestCase):
    """Run the actual local planner and tools with no provider requests or shared data."""

    def setUp(self) -> None:
        self.home = Path(self.enterContext(TemporaryDirectory()))
        market = self.home / "market.duckdb"
        _create_market(market)
        self.enterContext(patch("financial_core.data.DATABASE", market))
        self.enterContext(patch.dict("os.environ", {"RESEARCH_OFFLINE": "1"}))
        self.network = self.enterContext(patch("requests.post", side_effect=AssertionError))
        self.service = ChatService(self.home)
        self.thread = self.service.create()


    def tearDown(self) -> None:
        self.network.assert_not_called()


    def _finished(self) -> dict:
        """Wait for a submitted exchange's durable terminal checkpoint.

        Returns:
            Assistant message after cancellation, success or failure.
        """
        timeout = monotonic() + 15
        while monotonic() < timeout:
            thread = self.service.get(self.thread)
            if thread["status"] != "running":
                return thread["messages"][-1]
            sleep(0.02)
        self.fail("对话未写入终态")


    def test_named_stock_comparison_preserves_both_windows(self) -> None:
        """Carry the requested stock, signal windows and fee into the comparison tool."""
        question = "比较样本证券 20/120 和 10/60 双均线，滑点 3 个基点"
        reply = self.service.run(self.thread, question)
        self.assertEqual(reply["status"], "succeeded", reply["content"])
        self.assertEqual(reply["design"]["scope"]["universe"], ["600519.SH"])
        comparison = _result(reply, "compare_strategies")
        inputs = comparison["provenance"]["parameters"]
        self.assertEqual(inputs["execution"]["slippage"], 0.0003)
        self.assertEqual(comparison["metrics"]["comparison_n"], 2)
        for label in ("MA_20_120", "MA_10_60"):
            self.assertIn(f"{label}_total_return", comparison["metrics"])


    def test_reload_followup_and_isolation(self) -> None:
        """Continue a saved study, retaining immutable history and thread-specific grants."""
        original = self.service.run(self.thread, QUESTION)
        self.assertEqual(original["status"], "succeeded", original["content"])
        self.assertTrue(original["review"])
        self.assertIn("##", original["content"])
        self.assertIn("|", original["content"])
        initial = _result(original, "backtest_strategy")
        compact = summaries(original["tasks"])
        self.assertEqual(compact[-1]["metrics"], initial["metrics"])
        self.assertTrue(all("artifacts" not in entry for entry in compact))

        resumed = ChatService(self.home)
        self.assertEqual(resumed.get(self.thread)["messages"][-1], original)
        image_id = _artifact(original, "equity_plot")
        image, extension = resumed.artifact(self.thread, image_id)
        self.assertEqual(extension, "png")
        self.assertTrue(image.startswith(b"\x89PNG"))
        other = resumed.create()
        with self.assertRaises(ValueError):
            resumed.artifact(other, image_id)
        question = "上次研究的最大回撤是哪天？"
        empty = resumed.run(other, question)
        self.assertFalse(empty.get("based_on"))
        self.assertNotIn(original["run_id"][:8], empty["content"])
        self.assertFalse(empty["tasks"])

        followup = resumed.run(self.thread, question)
        self.assertEqual(followup["based_on"], original["run_id"])
        self.assertFalse(followup["tasks"])
        ledger_id = _artifact(original, "equity_curve")
        ledger = ArtifactContext(resumed.workspace, original["artifacts"]).read_table(ledger_id)
        minimum = ledger.loc[ledger["drawdown"].idxmin()]
        self.assertIn(str(minimum["date"].date()), followup["content"])
        self.assertIn(f"{minimum['drawdown']:.2%}", followup["content"])

        revised = resumed.run(self.thread, "滑点改为 9 个基点")
        self.assertEqual(revised["status"], "succeeded", revised["content"])
        self.assertNotEqual(original["run_id"], revised["run_id"])
        prior_scope = original["design"]["scope"]
        self.assertEqual(revised["design"]["scope"], {**prior_scope, "slippage": 0.0009})
        updated = _result(revised, "backtest_strategy")
        self.assertGreater(updated["metrics"]["cost_total"], initial["metrics"]["cost_total"])
        self.assertEqual(resumed.get(self.thread)["messages"][1], original)
        self.assertEqual(len(resumed.get(other)["messages"]), 2)
        self.assertEqual({thread["id"] for thread in resumed.history()}, {other, self.thread})


    def test_corrupt_evidence_is_not_reported(self) -> None:
        """Refuse both direct access and a later answer based on a changed artifact."""
        reply = self.service.run(self.thread, QUESTION)
        curve_id = _artifact(reply, "equity_curve")
        path = self.service.workspace.objects / f"{curve_id}.parquet"
        path.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "校验"):
            self.service.artifact(self.thread, curve_id)
        answer = self.service.run(self.thread, "最大回撤是哪天")
        self.assertEqual(answer["status"], "failed")
        self.assertIn("校验", answer["content"])


    def test_invalid_graphs(self) -> None:
        """Reject unknown, duplicate and circular dependencies before invoking any tool."""
        scope = Scope(start="2024-01-01", end="2024-06-30", universe=["600519.SH"])
        data = Task(id="data", goal="准备行情", objective="prepare")
        study = Task(
            id="study",
            goal="分析风险",
            objective="risk",
            parents=["data"],
        )
        cases = {
            "未知": [study],
            "重复": [data, data],
            "循环": [data.model_copy(update={"parents": ["study"]}), study],
            "行情": [study.model_copy(update={"parents": []})],
        }
        with patch.object(RESEARCH_REGISTRY, "invoke") as invoke:
            for reason, tasks in cases.items():
                with self.subTest(reason=reason), self.assertRaisesRegex(ValidationError, reason):
                    Design(scope=scope, tasks=tasks)
            invoke.assert_not_called()


    def test_siblings_run_concurrently(self) -> None:
        """Force siblings to overlap and verify each starts with only its data grant."""
        rendezvous = Barrier(2, timeout=10)
        original = ToolAgent.run
        grants: dict[str, list[str]] = {}

        def synchronized(agent: ToolAgent, job: Assignment) -> list[ToolResult]:
            grants[job.task.objective] = list(job.context.refs)
            rendezvous.wait()
            return original(agent, job)

        with patch.object(ToolAgent, "run", synchronized):
            reply = self.service.run(self.thread, f"{QUESTION}，并分析风险")
        self.assertEqual(reply["status"], "succeeded", reply["content"])
        dataset_id = _artifact(reply, "prices")
        self.assertEqual(grants, {"backtest": [dataset_id], "risk": [dataset_id]})
        self.assertTrue(all(task["status"] == "SUCCEEDED" for task in reply["tasks"]))


    def test_failed_parent_blocks_only_descendants(self) -> None:
        """Preserve independent results when the price branch fails."""
        scope = Scope(start="2024-01-01", end="2024-06-30", universe=["000001.SZ"])
        design = Design(
            scope=scope,
            tasks=[
                Task(id="coverage", goal="市场范围", objective="coverage"),
                Task(id="data", goal="读取不存在的证券", objective="prepare"),
                Task(
                    id="study",
                    goal="评估持有表现",
                    objective="performance",
                    parents=["data"],
                ),
                Task(
                    id="risk",
                    goal="分析风险",
                    objective="risk",
                    parents=["study"],
                ),
            ],
        )
        with patch.object(self.service.agent.planner, "plan", return_value=(design, "本地规划")):
            reply = self.service.run(self.thread, "分析不存在的证券")
        self.assertEqual(reply["status"], "failed")
        states = {task["id"]: task["status"] for task in reply["tasks"]}
        self.assertEqual(states, {
            "data": "FAILED",
            "coverage": "SUCCEEDED",
            "study": "BLOCKED",
            "risk": "BLOCKED",
        })
        self.assertEqual(_result(reply, "prepare_dataset")["status"], "failed")
        self.assertFalse(reply["review"])


    def test_cancellation_and_single_active_run(self) -> None:
        """Cancel at a node boundary and prevent duplicate submissions across instances."""
        started = Event()
        proceed = Event()
        original = DataAgent.run

        def pause(agent: DataAgent, job: Assignment) -> list[ToolResult]:
            started.set()
            if not proceed.wait(10):
                raise TimeoutError("等待取消信号超时")
            return original(agent, job)

        with patch.object(DataAgent, "run", pause):
            run_id = self.service.submit(self.thread, QUESTION)
            try:
                self.assertTrue(started.wait(10))
                observer = ChatService(self.home)
                with self.assertRaisesRegex(ValueError, "进行中"):
                    observer.submit(self.thread, "另一个研究")
                observer.cancel(self.thread)
            finally:
                proceed.set()
            reply = self._finished()

        self.assertEqual(reply["run_id"], run_id)
        self.assertEqual(reply["status"], "cancelled")
        self.assertEqual(reply["tasks"][-1]["status"], "CANCELLED")
        self.assertFalse(reply["tasks"][-1]["results"])
        self.assertEqual(self.service.run(self.thread, "你好")["status"], "succeeded")


    def test_reviewer_appends_supplement(self) -> None:
        """Preserve the first ledger and append a separate, bounded follow-up DAG."""
        reply = self.service.run(self.thread, f"{QUESTION}，考虑交易摩擦")
        self.assertEqual(reply["status"], "succeeded", reply["content"])
        tasks = reply["tasks"]
        self.assertEqual({task["round"] for task in tasks}, {1, 2})
        baseline = _result(reply, "backtest_strategy")
        supplement = _result(reply, "transaction_cost_test")
        self.assertTrue(baseline["task_id"].startswith("r1."))
        self.assertTrue(supplement["task_id"].startswith("r2."))
        self.assertTrue(any("补充" in note for note in reply["review"]))
        self.assertIn("equity_curve", {ref["type"] for ref in baseline["artifacts"]})
        self.assertIn("comparison", {ref["type"] for ref in supplement["artifacts"]})
        self.assertEqual(self.service.get(self.thread)["messages"][-1]["tasks"], tasks)


    def test_final_report_uses_only_reviewed_evidence_and_is_downloadable(self) -> None:
        """Combine two checked studies, skipping the intervening answer and a failed run."""
        initial = self.service.run(self.thread, QUESTION)
        self.service.run(self.thread, "上次研究的最大回撤是哪一天？")
        revised = self.service.run(self.thread, "只把滑点改为 8 个基点，其他条件不变")
        failed = self.service.run(self.thread, "重新回测 000858.SZ，近三年收益")
        self.assertEqual(failed["status"], "failed")
        with patch.object(RESEARCH_REGISTRY, "invoke", side_effect=AssertionError):
            report = self.service.run(self.thread, "比较第一次和第二次研究，写一份最终研究报告")
        self.assertEqual(report["status"], "succeeded", report["content"])
        self.assertEqual(report["source_runs"], [initial["run_id"], revised["run_id"]])
        for study in (initial, revised):
            self.assertIn(study["run_id"][:8], report["content"])
        self.assertNotIn(failed["run_id"][:8], report["content"])
        self.assertIn("费后策略", report["content"])
        digest = _artifact(report, "final_report")
        document, extension = self.service.artifact(self.thread, digest)
        self.assertEqual(extension, "md")
        self.assertEqual(document.decode(), report["content"])
        with self.assertRaises(ValueError):
            self.service.artifact(self.service.create(), digest)

        repeated = self.service.run(self.thread, "汇总以上所有结果，生成完整报告")
        self.assertEqual(repeated["source_runs"], report["source_runs"])
        self.assertFalse(repeated["tasks"])
        self.assertEqual(_artifact(repeated, "final_report"), digest)


    def test_missing_evidence_blocks_final_report(self) -> None:
        """Never publish a new report for a source whose immutable table is missing."""
        initial = self.service.run(self.thread, QUESTION)
        digest = _artifact(initial, "equity_curve")
        (self.home / "objects" / f"{digest}.parquet").unlink()
        report = self.service.run(self.thread, "结合上述结果，生成最终报告")
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["artifacts"], [])


    def test_rebased_holdout_drawdown_and_return(self) -> None:
        """Restrict an explicit holdout question to the out-of-sample part of the ledger."""
        initial = self.service.run(self.thread, QUESTION)
        context = ArtifactContext(self.service.workspace, initial["artifacts"])
        ledger = context.read_table(_artifact(initial, "equity_curve"))
        holdout = ledger.loc[ledger["segment"] == "OOS", "strategy_return"]
        wealth = (1 + holdout).cumprod()
        worst = (wealth / wealth.cummax().clip(lower=1) - 1).min()

        reply = self.service.run(self.thread, "上次回测的样本外收益和最大回撤分别是多少？")
        self.assertFalse(reply["tasks"])
        self.assertIn(f"{wealth.iloc[-1] - 1:.2%}", reply["content"])
        self.assertIn(f"{worst:.2%}", reply["content"])
