"""Offline checks for model transport, explicit assumptions and evidence disclosure."""

from __future__ import annotations

import json
import logging
import os
from unittest import TestCase
from unittest.mock import Mock, patch

import requests

from execution.sandbox import Script
from orchestration.assessment import Commentary, ReportAgent, ReviewDecision, ReviewerAgent
from orchestration.chat import _followup
from orchestration.coding import _csv_rows, read_execution_log
from orchestration.design import PlannerAgent, Scope, _bind_assumptions, _local_scope
from orchestration.model import Model
from research_tools import ToolResult
from research_tools.contracts import Variant
from workspace.artifacts import ArtifactContext


TOKEN_MARKER = "test-credential-marker"
PROMPT_MARKER = "test-private-question"
OUTPUT_MARKER = "test-provider-private-content"


class TransportGuards(TestCase):
    """Exercise the real JSON decoding and logging paths without opening sockets."""

    def setUp(self) -> None:
        self.enterContext(patch.dict(os.environ, {"DEEPSEEK_API_KEY": TOKEN_MARKER}, clear=True))
        self.enterContext(patch("orchestration.model.dotenv_values", return_value={}))
        self.post = self.enterContext(patch("orchestration.model.requests.post"))
        self.post.return_value.status_code = 200
        self.model = Model()


    def _reply(self, content: str, reason: str = "stop") -> None:
        self.post.return_value.json.return_value = {
            "id": "completion-7",
            "model": "fixture-model",
            "usage": {"total_tokens": 271},
            "choices": [{
                "finish_reason": reason,
                "message": {"content": content, "reasoning_content": OUTPUT_MARKER},
            }],
        }


    def _assert_safe(self, records: list[logging.LogRecord]) -> None:
        """Inspect structured fields as well as the rendered log messages.

        Args:
            records: Sender-side events captured from the model adapter.

        Returns:
            None. Sensitive test markers must never reach either log representation.
        """
        for record in records:
            serial = f"{record.getMessage()} {vars(record)!r}"
            for marker in (TOKEN_MARKER, PROMPT_MARKER, OUTPUT_MARKER):
                self.assertNotIn(marker, serial)


    def _review(self) -> ReviewDecision | None:
        return self.model.decide(
            "Reviewer",
            "核对结果",
            {"question": PROMPT_MARKER},
            ReviewDecision,
        )


    def test_code_budget_and_validated_trace(self) -> None:
        """Allow the larger output budget only for generation of source and tests."""
        script = Script(source=f"label = '{OUTPUT_MARKER}'", tests="assert 1 == 1")
        self._reply(script.model_dump_json())
        with self.assertLogs("orchestration.model", logging.INFO) as captured:
            result = self.model.decide(
                "Code",
                "输出代码与测试",
                {"question": PROMPT_MARKER},
                Script,
            )
        self.assertEqual(result, script)
        body = self.post.call_args.kwargs["json"]
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["max_tokens"], 16384)
        self._assert_safe(captured.records)
        trace = vars(captured.records[-1])
        self.assertTrue(trace["validated"])
        self.assertEqual(trace["agent_role"], "Code")
        self.assertEqual(trace["completion_id"], "completion-7")
        self.assertEqual(trace["total_tokens"], 271)
        self.assertEqual(trace["http_status"], 200)

        self._reply('{"approved":true,"note":"已核验"}')
        self.assertTrue(self._review().approved)
        review = self.post.call_args.kwargs["json"]
        self.assertEqual(review["thinking"], {"type": "disabled"})
        self.assertEqual(review["max_tokens"], 4096)


    def test_incomplete_valid_json_rejected(self) -> None:
        """An apparently valid payload cannot override the provider truncation signal."""
        self._reply(json.dumps({"approved": True, "note": OUTPUT_MARKER}), "length")
        with self.assertLogs("orchestration.model", logging.INFO) as captured:
            self.assertIsNone(self._review())
        self._assert_safe(captured.records)
        trace = vars(captured.records[-1])
        self.assertFalse(trace["validated"])
        self.assertEqual(trace["finish_reason"], "length")


    def test_provider_and_validation_errors_redacted(self) -> None:
        """Neither a transport exception nor a validation error may leak its input."""
        self._reply(json.dumps({"approved": OUTPUT_MARKER, "note": "格式错误"}))
        for failure in (None, requests.Timeout(f"{TOKEN_MARKER} {OUTPUT_MARKER}")):
            self.post.side_effect = failure
            with self.subTest(failure=type(failure).__name__):
                with self.assertLogs("orchestration.model", logging.INFO) as captured:
                    self.assertIsNone(self._review())
                self._assert_safe(captured.records)
                trace = vars(captured.records[-1])
                self.assertFalse(trace["validated"])
                self.assertEqual(trace["error_type"], "Timeout" if failure else "ValidationError")


class PlanningGuards(TestCase):
    """Keep explicit parameters and separate evidence questions from new experiments."""

    def test_explicit_parameters_and_omitted_defaults(self) -> None:
        """Retain specified fees, dates, signal windows and inherited rebalance frequency."""
        question = (
            "600519.SH，2024-01-02 至 2025-12-31 对比 10／40 双均线和 17 日动量，"
            "佣金 4.5 bp，滑点 3 个基点"
        )
        scope = Scope(
            universe=["600519.SH"],
            start="2024-01-02",
            end="2025-12-31",
            variants=[Variant(fast=10, slow=40)],
            lookback=17,
            commission=0.00045,
            slippage=0.0003,
            rebalance="weekly",
        )
        proposal = Scope(
            universe=["600519.SH"],
            start="2024-02-01",
            end="2025-08-31",
            variants=[Variant(fast=20, slow=120)],
            lookback=20,
            commission=0.0003,
            slippage=0.0002,
        )
        inferred = PlannerAgent.compose(proposal, ["comparison", "costs"], question)
        actual = _bind_assumptions(question, scope, inferred)
        self.assertEqual(actual.scope, scope)
        self.assertEqual(actual.tasks, inferred.tasks)
        self.assertEqual(inferred.scope, proposal)


    def test_slippage_change_is_a_new_experiment(self) -> None:
        """Recognize explicit revisions even with references to an earlier exchange."""
        for phrase in ("这次把滑点调整到 9 个基点", "上次的滑点改为 9bp", "刚才的滑点设为 9 BP"):
            with self.subTest(phrase=phrase):
                self.assertFalse(_followup(phrase))
                with patch("orchestration.design._symbols", return_value=[]):
                    scope = _local_scope(phrase, {"universe": ["600519.SH"]}, "2025-12-31")
                self.assertEqual(scope.slippage, 0.0009)
        self.assertTrue(_followup("上次回测的最大回撤是哪一天？"))
        self.assertTrue(_followup("刚才的滑点是多少？"))


class WorkerEvidenceGuards(TestCase):
    """Check worker output contracts and exact numeric reporting with in-memory fixtures."""

    def test_csv_records_and_errors(self) -> None:
        """Count logical records, including quoted newlines, and reject malformed CSV."""
        text = '\ufeffdate,comment\r\n2024-01-02,"一句,说明"\r\n\r\n2024-01-03,"跨\n行"\r\n'
        self.assertEqual(_csv_rows(text.encode()), 2)
        self.assertEqual(_csv_rows(b"date,value\n"), 0)
        for payload, error in (
            (b"", "表头"),
            (b"date,value\n2024-01-02\n", "字段数量"),
            (b'date,value\n"unterminated', "格式无效"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                _csv_rows(payload)


    def test_log_hints_exclude_worker_data(self) -> None:
        """Retain actionable line references and hints while dropping arbitrary output."""
        for message, expected in (
            ("ValueError: All arrays must be of the same length", "长度必须一致"),
            ("NoAssertionExecutedError", "显式调用测试入口"),
            ("AssertionError", "保留有效断言"),
            ("TypeError: Object of type int64 is not JSON serializable", "numpy 标量"),
            ("PermissionError: Permission denied", "工作目录"),
        ):
            with self.subTest(message=message):
                trace = f'{OUTPUT_MARKER}\nFile "/input/checks.py", line 27\n{message}'
                diagnostic = read_execution_log(trace)
                self.assertIn(expected, diagnostic)
                self.assertIn("checks", diagnostic)
                self.assertIn("27", diagnostic)
                self.assertNotIn(OUTPUT_MARKER, diagnostic)


    def test_only_executed_revision_and_exact_metrics(self) -> None:
        """Send only successful code to review and keep raw decimal precision in Markdown."""
        metrics = {"event_count": 3, "mean_return": -0.001234567891, "win_rate": 2 / 3}
        scripts = {
            "study_1": OUTPUT_MARKER,
            "checks_1": OUTPUT_MARKER,
            "study_2": "def statistic(): return 3",
            "checks_2": "assert statistic() == 3",
        }
        artifacts = [{"id": name, "type": name, "format": "py"} for name in scripts]
        item = ToolResult(
            status="success",
            tool="execute_python",
            version="1.0.0",
            run_id="run",
            task_id="r1.events",
            summary="已核算事件",
            metrics=metrics,
            artifacts=artifacts,
            provenance={
                "tests_passed": True,
                "attempts": 2,
                "assertions_run": 1,
                "csv_rows": {"events.csv": 3},
            },
        ).model_dump(mode="json")
        question = "导出事件明细并按小数显示指标"
        task = {"goal": question, "objective": "custom", "results": [item]}
        reply = {"review": [], "tasks": [task], "artifacts": artifacts}
        storage = Mock(spec=ArtifactContext)
        storage.read_file.side_effect = lambda key: (scripts[key].encode(), "py")
        model = Mock(spec=Model)
        model.decide.return_value = ReviewDecision(approved=True, note="通过")
        decision = ReviewerAgent(model).review(question, reply, storage)
        self.assertTrue(decision.approved)
        submitted = model.decide.call_args.args[2]
        expected_scripts = {scripts["study_2"], scripts["checks_2"]}
        self.assertEqual(set(submitted["scripts"].values()), expected_scripts)
        self.assertNotIn(OUTPUT_MARKER, str(submitted))
        self.assertEqual(submitted["evidence"][0]["csv_rows"], {"events.csv": 3})
        self.assertEqual(submitted["evidence"][0]["assertions_run"], 1)

        scope = Scope(start="2024-01-01", end="2024-01-31", universe=["600519.SH"])
        model.decide.return_value = Commentary(text="无依据的预估收益 99.99%")
        report = ReportAgent(model).write(question, scope, reply)
        self.assertNotIn("99.99%", report)
        for key, value in metrics.items():
            self.assertIn(f"| {key} | {value} |", report)
