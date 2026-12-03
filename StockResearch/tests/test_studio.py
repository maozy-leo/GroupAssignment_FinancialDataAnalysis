"""Research-session protocol regressions using genuine stock observations for execution."""

from __future__ import annotations

from StockResearch.tests.market_fixture import copy_archive
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from flask import Flask

from StockResearch.agent import ResearchTurn
from StockResearch.http_api import register_api
from StockResearch.market import DEFAULT_DB, StockMarket
from StockResearch.service import ResearchService
from StockResearch.semantics import check_preferences, selection_rules


def plan_for(factor: str = "roc20") -> dict:
    """Create a factor, strategy and ledger research graph with a variable factor input."""
    return {
        "name": "因子回测",
        "nodes": [
            {
                "id": "f",
                "tool": "factor",
                "inputs": {"prices": "market"},
                "params": {"provider": "qlib", "name": factor},
            },
            {
                "id": "w",
                "tool": "strategy",
                "inputs": {"prices": "market", "score": "f"},
                "params": {"frequency": "monthly", "top_k": 3},
            },
            {
                "id": "p",
                "tool": "backtest",
                "inputs": {"prices": "market", "weights": "w"},
                "params": {},
            },
        ],
    }


def proposal(plan: dict, scope: dict | None = None) -> ResearchTurn:
    return ResearchTurn(
        kind="plan",
        message="按月检验因子。",
        plan=plan,
        brief={
            "objective": "研究因子",
            "steps": ["载入因子", "执行回测"],
            "assumptions": ["次日开盘"],
        },
        market_request=scope,
        skills=[],
        evidence=[],
        trace=[],
        model="test-transport",
    )


class SessionBoundaryTests(unittest.TestCase):
    def test_native_factor_direction_follows_transform_and_selection(self) -> None:
        graph = plan_for()
        preference = [{"factor_key": "qlib.roc20", "direction": "lower"}]
        with self.assertRaisesRegex(ValueError, "方向相反"):
            check_preferences(graph, preference)
        graph["nodes"].insert(
            1,
            {
                "id": "signed",
                "tool": "transform",
                "inputs": {"signal": "f"},
                "params": {"method": "negate"},
            },
        )
        graph["nodes"][2]["inputs"]["score"] = "signed"
        check_preferences(graph, preference)
        self.assertEqual(selection_rules(graph)[0]["direction"], "lower")
        graph["nodes"][2]["params"]["direction"] = "ascending"
        with self.assertRaisesRegex(ValueError, "方向相反"):
            check_preferences(graph, preference)

    def test_no_data_planning_defers_market_read_until_execution(self) -> None:
        with TemporaryDirectory() as root:
            service = ResearchService(root)
            state = service.new_session("我的研究")
            request = {
                "symbols": ["600036.SH", "600519.SH", "000858.SZ"],
                "start": "2024-05-01",
                "end": "2024-08-30",
                "warmup_start": "2024-01-02",
            }
            with patch(
                "StockResearch.studio.agent.converse", return_value=proposal(plan_for(), request)
            ):
                draft = service.respond(state["session_id"], "用三只股票跑月度因子组合。")
            self.assertEqual(draft["title"], "我的研究")
            self.assertEqual(draft["status"], "planned")
            self.assertEqual(draft["start"], "2024-05-01")
            self.assertEqual(service.snapshots(), [])
            self.assertEqual(service.history(), [])
            with patch.object(service, "refresh", side_effect=ValueError("真实数据供应商未响应")):
                with self.assertRaisesRegex(ValueError, "供应商"):
                    service.execute_session(state["session_id"])
            record = service.session(state["session_id"])
            self.assertEqual(record["status"], "planned")
            self.assertEqual(record["last_error"], "真实数据供应商未响应")
            self.assertEqual(record["messages"][-1]["kind"], "error")

    def test_multiple_workers_and_http_surface(self) -> None:
        with TemporaryDirectory() as root:
            service = ResearchService(root)
            app = Flask(__name__)
            register_api(app, service)
            client = app.test_client()
            state = client.post("/api/v1/sessions", json={"title": "并发检查"}).get_json()
            sid = state["session_id"]
            with service.studio._exclusive(sid):
                response = client.post(
                    f"/api/v1/sessions/{sid}/messages", json={"prompt": "进行新的研究"}
                )
            self.assertEqual(response.status_code, 400)
            self.assertIn("正在处理", response.get_json()["error"])
            self.assertEqual(client.get(f"/api/v1/sessions/{sid}").get_json()["messages"], [])
            self.assertGreaterEqual(len(client.get("/api/v1/skills").get_json()), 6)
            self.assertEqual(
                {f["provider"] for f in client.get("/api/v1/factors/catalog").get_json()},
                {"qlib", "ta", "baostock"},
            )
            self.assertEqual(client.get("/api/v1/factors/snapshots").get_json(), [])
            with self.assertRaisesRegex(ValueError, "因子目录"):
                service.validate(plan_for("no_such_factor"))


class ObservedWorkflowTests(unittest.TestCase):
    def test_session_factor_binding_revision_and_artifact_queries(self) -> None:
        if not DEFAULT_DB.exists():
            self.skipTest("需要已抓取的真实 A 股快照。")
        snapshots = StockMarket(DEFAULT_DB).snapshots()
        eligible = [
            s
            for s in snapshots
            if len(s["symbols"]) >= 3 and s["start"] <= "2021-01-04" and s["end"] >= "2024-08-30"
        ]
        if not eligible:
            self.skipTest("需要含 2021–2024 年行情的三股以上股票池。")
        with TemporaryDirectory() as root:
            copy_archive(DEFAULT_DB, Path(root))
            service = ResearchService(root)
            snap = eligible[0]["snapshot_id"]
            session = service.new_session()
            sid = session["session_id"]
            with patch("StockResearch.studio.agent.converse", return_value=proposal(plan_for())):
                service.respond(
                    sid,
                    "生成方案",
                    snap,
                    "2024-01-02",
                    "2024-04-30",
                )
            first = service.execute_session(sid)
            self.assertEqual(first["status"], "completed")
            self.assertEqual(service.execute_session(sid)["runs"], first["runs"])
            run = service.get_run(first["run_id"])
            binding = run["factor_bindings"]["f"]
            seeded = service.new_session()
            with patch("StockResearch.studio.agent.converse", return_value=proposal(plan_for())):
                pinned = service.respond(
                    seeded["session_id"],
                    "使用指定快照",
                    snap,
                    "2024-01-02",
                    "2024-04-30",
                    factor_pins={"qlib.roc20": binding["factor_snapshot_id"]},
                )
            self.assertEqual(
                pinned["plan"]["nodes"][0]["params"]["factor_snapshot_id"],
                binding["factor_snapshot_id"],
            )
            with self.assertRaisesRegex(ValueError, "不一致"):
                service.respond(
                    seeded["session_id"],
                    "换因子",
                    factor_pins={"baostock.pb_mrq": binding["factor_snapshot_id"]},
                )
            actual = service.factor_values(binding["factor_snapshot_id"], "qlib.roc20")
            signal = service.table(run["run_id"], "f", "signals").iloc[0]
            self.assertAlmostEqual(actual.loc[signal["date"], signal["symbol"]], signal["value"])
            context, _ = service._research_context(
                snap,
                run["start"],
                run["end"],
                run["plan"],
                run["run_id"],
            )
            evidence = context["query_artifact"](
                "p",
                "nav",
                1,
                order_by="drawdown",
            )
            self.assertAlmostEqual(
                evidence["rows"][0]["drawdown"],
                service.table(run["run_id"], "p", "nav")["drawdown"].min(),
            )
            with self.assertRaisesRegex(ValueError, "未知列"):
                context["query_artifact"](
                    "p",
                    "nav",
                    1,
                    order_by="drop table",
                )
            revised = plan_for()
            revised["nodes"][1]["params"]["top_k"] = 2
            with patch("StockResearch.studio.agent.converse", return_value=proposal(revised)):
                service.respond(sid, "只改为两只股票。")
            with patch.object(
                service.factors, "materialize", side_effect=AssertionError("应该复用已锁定因子")
            ):
                child = service.execute_session(sid)
                locked = service.holdout(child["run_id"], "2024-05-01", "2024-08-30")
            self.assertEqual(len(child["runs"]), 2)
            self.assertEqual(service.get_run(child["run_id"])["parent_run_id"], run["run_id"])
            self.assertEqual(service.get_run(locked)["factor_bindings"]["f"], binding)
            continued = service.new_session(run_id=child["run_id"])
            self.assertEqual(continued["messages"][-1]["kind"], "result")
            self.assertEqual(continued["run_id"], child["run_id"])

            # A process can publish the ledger, then exit before acknowledging that revision.
            interrupted = service.session(sid)
            interrupted["runs"].pop()
            interrupted["messages"].pop()
            interrupted.update(
                pending={"operation": "execute", "run_id": child["run_id"]},
                status="busy",
                executed_revision=1,
                run_id=first["run_id"],
            )
            service.studio._save(interrupted)
            recovered = ResearchService(root).session(sid)
            self.assertEqual(recovered["status"], "completed")
            self.assertEqual(recovered["run_id"], child["run_id"])
            self.assertEqual(recovered["plan_revision"], recovered["executed_revision"])
