"""Database-backed acceptance checks using only disposable working directories."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from financial_core.data import DATABASE
from orchestration import TERMINAL, ResearchService
from research import _command
from research_tools import REGISTRY, Invocation, Node, Plan, Tables
from research_tools.protocol import Request


EXAMPLE = Path(__file__).resolve().parents[1] / "docs" / "examples" / "ma-compare.request.json"
SETTINGS = json.loads(EXAMPLE.read_text(encoding="utf-8"))["params"]


class ContractTest(unittest.TestCase):
    """Reject invalid ports and ambiguous operation requests before execution."""

    def test_contract(self) -> None:
        example = Request.model_validate_json(EXAMPLE.read_text(encoding="utf-8"))
        for change in ({"tool": "market.baseline"}, {"tool_version": "9.0"}, {"command": "run"}):
            with self.assertRaises(ValidationError):
                Request.model_validate({**example.model_dump(), **change})


    def test_task_types(self) -> None:
        with self.assertRaisesRegex(ValueError, "输入应为"):
            REGISTRY.validate([Node("x", "prediction.walk_forward")])
        with self.assertRaisesRegex(ValueError, "未知"):
            REGISTRY.validate([Node("x", "prediction.walk_forward", ("missing",))])


    def test_market_scope(self) -> None:
        dates = {"start": SETTINGS["start"], "end": SETTINGS["end"]}
        with self.assertRaisesRegex(ValidationError, "symbol"):
            Plan(mode="baseline", **dates)
        with self.assertRaisesRegex(ValidationError, "全市场"):
            Plan(mode="st_enter", symbol=SETTINGS["symbol"], **dates)
        self.assertIsNone(Plan(mode="st_exit", **dates).symbol)
        with self.assertRaisesRegex(ValidationError, "variants"):
            Plan.model_validate({**SETTINGS, "mode": "baseline"})


@unittest.skipUnless(DATABASE.exists(), "需要本地市场数据库")
class WorkflowTest(unittest.TestCase):
    """Exercise real DuckDB, task execution, publication and evidence retrieval."""

    def setUp(self) -> None:
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.service = ResearchService(self.home)
        self.enterContext(patch.dict("os.environ", {"RESEARCH_OFFLINE": "1"}))


    def _wait(self, run_id: str) -> dict:
        timeout = monotonic() + 40
        while monotonic() < timeout:
            record = self.service.get(run_id)
            if record["status"] in TERMINAL:
                return record
            sleep(0.05)
        self.fail("后台任务超时")


    def test_local_planner(self) -> None:
        query = "比较贵州茅台 20/120 与 10/60 双均线，滑点 3 个基点"
        plan = self.service.plan(query, {})
        self.assertEqual(plan["symbol"], "600519.SH")
        self.assertEqual(plan["slippage_bps"], 3)
        self.assertEqual(plan["plan_mode"], "本地规则")
        self.assertEqual(plan["variants"], SETTINGS["variants"])
        with self.assertRaises(ValueError):
            self.service.plan("", {})


    def test_cli_round_trip(self) -> None:
        """Check that a locally planned request passes the explicit CLI contract."""
        args = argparse.Namespace(
            catalog=False,
            plan="比较 600519.SH 20/120 和 10/60 双均线",
            history=False,
            show=None,
            request=self.home / "request.json",
        )
        with patch("research.ResearchService", return_value=self.service):
            request = _command(args)
            self.assertEqual(request["tool"], "strategy.ma_compare")
            args.request.write_text(json.dumps(request), encoding="utf-8")
            args.plan = None
            run = _command(args)
        self.assertEqual(run["status"], "succeeded", run["error"])
        self.assertIn("compare", run["tasks"])


    def test_compare_and_reuse(self) -> None:
        run = self._wait(self.service.submit("同区间比较", SETTINGS))
        self.assertEqual(run["status"], "succeeded", run["error"])
        run_id = run["run_id"]
        self.assertIn("ma_20_120/equity", self.service.answer(run_id, "最大回撤是哪天"))
        self.assertIn("费用率", self.service.answer(run_id, "手续费和成本"))
        comparison = self.service.answer(run_id, "样本外夏普和最大回撤是多少")
        for name in ("ma_20_120", "ma_10_60"):
            metrics = run["tasks"][name]["metrics"]
            self.assertIn(f"{metrics['oos_sharpe']:.3f}", comparison)
            self.assertIn(f"{metrics['oos_max_drawdown']:.2%}", comparison)
        self.assertTrue(run["review"])
        child = self.service.run("滑点调整", dict(SETTINGS, slippage_bps=8), run_id)
        self.assertEqual(child["status"], "succeeded", child["error"])
        self.assertTrue(child["tasks"]["data"]["reused"])
        self.assertFalse(child["tasks"]["ma_10_60"]["reused"])
        self.assertEqual(child["snapshot"], run["snapshot"])
        self.assertEqual(self.service.get(run_id), run)
        replay = ResearchService(self.home).run("复用", SETTINGS, run_id)
        self.assertEqual(replay["status"], "succeeded", replay["error"])
        self.assertTrue(all(task["reused"] for task in replay["tasks"].values()))


    def test_formula_and_corrupt_artifact(self) -> None:
        params = {
            "mode": "backtest",
            "symbol": "600519.SH",
            "start": SETTINGS["start"],
            "end": SETTINGS["end"],
            "formula": "mean(close, 20) > mean(close, 120)",
        }
        run = self.service.run("均线信号", params)
        self.assertEqual(run["status"], "succeeded", run["error"])
        ref = run["tasks"]["custom"]["artifacts"]["equity"]["sha256"]
        (self.home / "objects" / f"{ref}.parquet").write_bytes(b"incomplete")
        with self.assertRaisesRegex(ValueError, "校验失败"):
            self.service.answer(run["run_id"], "最大回撤")


    def test_core_methods(self) -> None:
        for mode in ("baseline", "predict", "st_enter", "st_exit"):
            with self.subTest(mode=mode):
                params = {
                    "mode": mode,
                    "symbol": SETTINGS["symbol"],
                    "start": SETTINGS["start"],
                    "end": SETTINGS["end"],
                }
                run = self.service.run("", params)
                self.assertEqual(run["status"], "succeeded", run["error"])
                self.assertTrue(run["report"])
                self.assertTrue(self.service.answer(run["run_id"], "收益或表现"))
                if mode == "predict":
                    response = self.service.answer(run["run_id"], "最新上涨概率")
                    self.assertIn("predict/latest", response)


    def test_cancellation_between_nodes(self) -> None:
        started = Event()
        proceed = Event()
        invoke = REGISTRY.invoke

        def slow_call(call: Invocation) -> Tables:
            started.set()
            proceed.wait(5)
            return invoke(call)

        with patch.object(REGISTRY, "invoke", slow_call):
            run_id = self.service.submit("暂停测试", SETTINGS)
            self.assertTrue(started.wait(5))
            self.service.cancel(run_id)
            proceed.set()
            record = self._wait(run_id)
        self.assertEqual(record["status"], "cancelled")
        self.assertFalse(record["report"])


    def test_missing_stock_and_bad_windows(self) -> None:
        failed = self.service.run("无数据", dict(SETTINGS, symbol="510050.SH"))
        self.assertEqual(failed["status"], "blocked")
        self.assertEqual(failed["report"], "")
        with self.assertRaises(ValueError):
            self.service.run("错误窗口", dict(SETTINGS, variants=[{"fast": 30, "slow": 20}]))
