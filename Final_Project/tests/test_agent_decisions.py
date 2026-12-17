"""Exercise typed model decisions and tool handoffs without contacting a provider."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from execution.sandbox import ExecutionManager, Script, WorkerReply
from financial_core.data import DATABASE
from orchestration import ChatService
from orchestration.assessment import ReviewDecision
from orchestration.model import Model
from orchestration.operators import Composition, Step
from research_tools import RESEARCH_REGISTRY


SCRIPT = Script(
    source='''
import json
from pathlib import Path

import duckdb
import pandas as pd


def positive_share(returns: pd.Series) -> float:
    """Compute a positive observation fraction.

    Args:
        returns: Daily simple returns [days].

    Returns:
        Fraction of positive observations.
    """
    return float(returns.gt(0).mean())


if __name__ == "__main__":
    prices = duckdb.read_parquet("/input/prices.parquet").df()
    sample = prices["adj_close"].pct_change(fill_method=None)[prices["is_evaluation"]]
    metrics = {"positive_share": positive_share(sample.dropna())}
    Path("result.json").write_text(json.dumps({"metrics": metrics}))
''',
    tests='''
import pandas as pd

from study import positive_share


assert positive_share(pd.Series([-1, 0, 1, 1])) == 0.5
''',
)


class Decisions(Model):
    """Supply known typed proposals while using the actual agent coordinator."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.composition = Composition(steps=[])
        self.approved = True


    def decide(
        self,
        role: str,
        instruction: str,
        context: dict,
        response: type,
    ) -> object | None:
        """Record decision roles and provide deterministic evidence for each.

        Args:
            role: Caller name.
            instruction: Role-specific system message.
            context: Bounded financial summaries.
            response: Expected structured response.

        Returns:
            Approved test response, or None to select the local planner.
        """
        self.calls.append(role)
        if role == "Code":
            assert "financial_core.features.returns" in context["library"]
            feature = context["library"]["financial_core.features.price_volume_features"]
            assert feature.startswith("from financial_core.features import price_volume_features\n")
            assert "adj_close" in context["columns"]
            return SCRIPT
        if role == "Tool":
            if response is Step:
                return Step(tool="analyze_risk")
            return self.composition
        if role == "Reviewer":
            return ReviewDecision(approved=self.approved, note="已复核测试与样本范围")
        return None


class ProviderTests(TestCase):
    """Validate the transport without sending a question to an online service."""

    def test_schema_rejection_and_role_prompt(self) -> None:
        config = {"OPENAI_BASE_URL": "https://api.deepseek.com", "OPENAI_API_KEY": "test"}
        with (
            patch.dict(os.environ, config, clear=True),
            patch("orchestration.model.dotenv_values", return_value={}),
            patch("orchestration.model.requests.post") as send,
        ):
            message = {"content": '{"approved":true,"note":"通过","ignored":"x"}'}
            send.return_value.json.return_value = {"choices": [{"message": message}]}
            answer = Model().decide(
                "Reviewer",
                "检查已有证据",
                {"question": "回测"},
                ReviewDecision,
            )
            self.assertIsNone(answer)
            body = send.call_args.kwargs["json"]
            self.assertIn("Reviewer", body["messages"][0]["content"])
            self.assertEqual(json.loads(body["messages"][1]["content"]), {"question": "回测"})
            self.assertFalse(send.call_args.kwargs["allow_redirects"])


@skipUnless(DATABASE.is_file(), "需要本地行情库")
class AgentDecisions(TestCase):
    """Use actual market inputs and a disposable workspace with mock decisions."""

    def setUp(self) -> None:
        folder = self.enterContext(TemporaryDirectory())
        self.model = Decisions()
        self.service = ChatService(Path(folder), self.model)
        self.thread = self.service.create()
        self.enterContext(patch("requests.post", side_effect=AssertionError))


    def test_program_repair_and_review(self) -> None:
        """Code attempts remain auditable and never register themselves."""
        failed = WorkerReply(exit_code=1, log='File "/input/study.py", line 4\nValueError', files={})
        payload = base64.b64encode(b'{"metrics":{"positive_share":0.5}}').decode()
        passed = WorkerReply(exit_code=0, log="", files={"result.json": payload})
        catalog = RESEARCH_REGISTRY.catalog()
        with patch.object(ExecutionManager, "run", side_effect=[failed, passed, passed]):
            run = self.service.run(self.thread, "600519.SH 自定义计算上涨比例")
            self.assertEqual(run["status"], "succeeded", run["content"])
            self.assertEqual(self.model.calls.count("Code"), 2)
            task = run["tasks"][-1]
            self.assertEqual(task["agent"], "Code")
            answer = task["results"][0]
            self.assertEqual(answer["provenance"]["maturity"], "candidate")
            self.assertEqual(answer["metrics"], {"positive_share": 0.5})
            files = {ref["type"] for ref in answer["artifacts"]}
            self.assertTrue({"study_1", "study_2", "log_1", "result"} <= files)
            self.model.approved = False
            blocked = self.service.run(self.thread, "600519.SH 自定义计算上涨比例")
            self.assertEqual(blocked["status"], "failed")
            self.assertIn("审查尚未通过", blocked["content"])
            self.assertNotIn("## 研究结果", blocked["content"])
        self.assertEqual(catalog, RESEARCH_REGISTRY.catalog())


    def test_composition_before_code_and_repair(self) -> None:
        self.model.composition = Composition(steps=[
            Step(tool="analyze_stock"),
            Step(tool="analyze_risk", inputs={"unrecognized": 1}),
        ])
        result = self.service.run(self.thread, "自定义分析 600519.SH 的收益和风险")
        self.assertEqual(result["status"], "succeeded", result["content"])
        items = result["tasks"][-1]["results"]
        self.assertEqual([item["tool"] for item in items], ["analyze_stock", "analyze_risk"])
        self.assertIn("repaired_input", items[-1]["provenance"])
        self.assertNotIn("Code", self.model.calls)


    def test_unverified_tool_route_cannot_delegate(self) -> None:
        """Do not run Python on a missing decision or an out-of-scope event tool."""
        for proposal in (None, Composition(steps=[Step(tool="event_study")])):
            with self.subTest(proposal=proposal):
                self.model.composition = proposal
                result = self.service.run(self.thread, "自定义研究 600519.SH 连续上涨事件")
                self.assertEqual(result["status"], "failed")
                self.assertIn("工具选择", result["content"])
                self.assertNotIn("Code", self.model.calls)


    def test_clarification_and_pinned_quotes(self) -> None:
        ask = self.service.run(self.thread, "回测 10/40 双均线")
        self.assertIn("clarification", ask)
        first = self.service.run(self.thread, "600519.SH")
        second = self.service.run(self.thread, "佣金改为 6 个基点")
        self.assertEqual(first["status"], "succeeded", first["content"])
        self.assertEqual(second["status"], "succeeded", second["content"])
        self.assertEqual(second["design"]["scope"]["variants"], [{"fast": 10, "slow": 40}])
        snapshot = second["tasks"][0]["results"][0]["provenance"]
        self.assertEqual(snapshot["reused_from"], first["run_id"])


    def test_industries_and_cost_scenarios(self) -> None:
        result = self.service.run(self.thread, "比较银行、医药、科技行业双均线和动量，检验不同交易成本")
        self.assertEqual(result["status"], "succeeded", result["content"])
        prepared = set()
        studied = []
        for task in result["tasks"]:
            for item in task["results"]:
                if item["tool"] == "prepare_dataset":
                    prepared.add(item["provenance"]["dataset_id"])
                if item["tool"] == "transaction_cost_test":
                    params = item["provenance"]["parameters"]
                    studied.append((params["dataset_id"], params["strategy"]))
        self.assertEqual(len(prepared), 3)
        self.assertEqual(len(set(studied)), 6)
        self.assertEqual({item[0] for item in studied}, prepared)


    def test_did_and_signal_timing(self) -> None:
        reply = self.service.run(
            self.thread,
            "DID 处理组 600519.SH，对照组 000858.SZ，干预日 2025-06-01",
        )
        self.assertEqual(reply["status"], "succeeded", reply["content"])
        self.assertEqual(reply["tasks"][-1]["results"][0]["tool"], "estimate_did")


    @skipUnless(os.environ.get("RUN_DOCKER_TESTS") == "1", "需要 Worker 镜像")
    def test_end_to_end_code_worker(self) -> None:
        """Execute the actual generated-program handoff with a fixed test proposal."""
        run = self.service.run(self.thread, "自定义计算 600519.SH 上涨比例")
        self.assertEqual(run["status"], "succeeded", run["content"])
        code = run["tasks"][-1]["results"][0]
        self.assertTrue(0 < code["metrics"]["positive_share"] < 1)
        self.assertEqual(code["provenance"]["maturity"], "candidate")
