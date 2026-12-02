"""Integration checks for the online planner, real market research, and HTTP protocol."""

from __future__ import annotations

import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from flask import Flask

from StockResearch import agent, engine
from StockResearch.http_api import register_api
from StockResearch.market import DEFAULT_DB, StockMarket
from StockResearch.research_schema import ordered_nodes
from StockResearch.service import ResearchService


class BoundaryTests(unittest.TestCase):
    """Exercise protocol errors and deterministic planner recovery on an empty workspace."""

    def test_empty_workspace_and_api_validation(self) -> None:
        with TemporaryDirectory() as location:
            service = ResearchService(location)
            app = Flask(__name__)
            register_api(app, service)
            client = app.test_client()
            self.assertEqual(client.get("/api/v1/snapshots").json, [])
            self.assertIn("learn", [item["name"] for item in client.get("/api/v1/catalog").json])
            self.assertEqual(client.post("/api/v1/runs", json={"plan": []}).status_code, 400)
            self.assertEqual(client.get("/api/v1/runs?limit=banana").status_code, 400)
            self.assertEqual(client.get("/api/v1/runs/missing").status_code, 400)
            self.assertEqual(service.history(), [])

    def test_agent_repairs_invalid_graph_using_tool_feedback(self) -> None:
        graph = {
            "name": "因子",
            "nodes": [{"id": "momentum", "tool": "signal", "inputs": {"prices": "market"}}],
        }

        def reply(arguments: str) -> MagicMock:
            call = MagicMock()
            call.id = "call_id"
            call.function.name = "propose_plan"
            call.function.arguments = arguments
            response = MagicMock()
            response.choices[0].message.tool_calls = [call]
            return response

        import json

        connection = MagicMock()
        connection.chat.completions.create.side_effect = [reply("{}"), reply(json.dumps(graph))]
        context = {
            "snapshot": {"symbols": ["600036.SH"]},
            "start": "2024-01-01",
            "end": "2024-03-29",
        }
        with patch.object(agent, "_connection", return_value=(connection, "transport-test")):
            proposal = agent.propose(
                "研究动量",
                context,
                engine.tool_catalog(),
                engine.validate_plan,
            )
        self.assertEqual([entry["status"] for entry in proposal.trace], ["invalid", "ok"])
        self.assertEqual(proposal.plan, graph)
        connection.close.assert_called_once()

    def test_abandoned_run_is_marked_failed(self) -> None:
        with TemporaryDirectory() as location:
            service = ResearchService(location)
            with sqlite3.connect(service.database) as db:
                db.execute(
                    "INSERT INTO experiments VALUES(?,?,?)",
                    (
                        "lost",
                        "2026-01-01",
                        '{"run_id":"lost","status":"running","worker_pid":2147483647}',
                    ),
                )
            self.assertEqual(service.get_run("lost")["status"], "failed")
            self.assertIn("本地计算进程", service.history()[0]["error"])


class StockWorkflowTests(unittest.TestCase):
    """Compute and publish research against the independently ingested A-share snapshot."""

    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_DB.is_file():
            raise unittest.SkipTest("先联网刷新包含 2020 至 2024 年、至少三只股票的市场快照。")
        market = StockMarket(DEFAULT_DB)
        eligible = [
            s
            for s in market.snapshots()
            if len(s["symbols"]) >= 3 and s["start"] <= "2020-06-01" and s["end"] >= "2024-12-31"
        ]
        if not eligible:
            raise unittest.SkipTest("缺少用于跨期测试的真实行情范围。")
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.service = ResearchService(Path(cls.temp.name))
        cls.service.market = market
        cls.snapshot = eligible[0]["snapshot_id"]
        cls.plan = {
            "name": "滚动验证",
            "nodes": [
                {
                    "id": "factor",
                    "tool": "expression",
                    "inputs": {"prices": "market"},
                    "params": {"formula": "rank(ret(close, 10))"},
                },
                {
                    "id": "risk",
                    "tool": "signal",
                    "inputs": {"prices": "market"},
                    "params": {"method": "ewma", "window": 20},
                },
                {
                    "id": "model",
                    "tool": "learn",
                    "inputs": {"prices": "market", "feature_1": "factor", "feature_2": "risk"},
                    "params": {"method": "ridge", "window": 40, "horizon": 5, "refit_every": 10},
                },
                {
                    "id": "optimal",
                    "tool": "allocate",
                    "inputs": {"prices": "market", "alpha": "model", "risk": "risk"},
                    "params": {"alpha_mode": "annual_return", "frequency": "monthly"},
                },
                {
                    "id": "ledger",
                    "tool": "backtest",
                    "inputs": {"prices": "market", "weights": "optimal"},
                },
            ],
        }
        cls.run_id = cls.service.run(
            cls.plan,
            cls.snapshot,
            "2022-01-04",
            "2022-06-30",
        )

    def test_frozen_graph_holdout_and_dated_provenance(self) -> None:
        parent = self.service.get_run(self.run_id)
        child_id = self.service.holdout(self.run_id, "2022-07-01", "2022-12-30")
        child = self.service.get_run(child_id)
        self.assertEqual(child["plan_sha256"], parent["plan_sha256"])
        self.assertEqual(child["source_digest"], parent["source_digest"])
        self.assertEqual(child["parent_run_id"], self.run_id)
        self.assertEqual(child["study_type"], "holdout")
        self.assertEqual(child["effective_start"], "2022-07-01")
        self.assertEqual(
            len([log for log in child["log"] if log["event"] == "执行节点"]),
            len(self.plan["nodes"]),
        )
        with self.assertRaisesRegex(ValueError, "晚于"):
            self.service.holdout(self.run_id, "2022-06-30", "2022-07-15")
        with self.assertRaisesRegex(ValueError, "相同"):
            self.service.compare_runs(self.run_id, child_id)

    def test_actual_paged_artifact_read_and_manifest(self) -> None:
        app = Flask(__name__)
        register_api(app, self.service)
        client = app.test_client()
        path = f"/api/v1/runs/{self.run_id}"
        self.assertEqual(client.get(path).json["source"], "BaoStock")
        page = client.get(f"{path}/tables/ledger/nav?limit=3&offset=1").json
        full = self.service.table(self.run_id, "ledger", "nav")
        self.assertEqual(page["total"], len(full))
        np.testing.assert_allclose([row["nav"] for row in page["rows"]], full["nav"].iloc[1:4])
        self.assertEqual(client.get(f"{path}/tables/ledger/nav?limit=1001").status_code, 400)

    def test_learning_uses_matured_labels_for_both_estimators(self) -> None:
        from StockResearch.supervised import fit_forecasts

        prices = self.service.prices(self.snapshot).iloc[:100, :3]
        features = {"momentum": prices.pct_change(5), "reversal": -prices.pct_change(2)}
        base = next(node for node in ordered_nodes(self.plan) if node["tool"] == "learn")["params"]
        for method in ("ridge", "gradient_boosting"):
            with self.subTest(method=method):
                params = {**base, "method": method, "trees": 8}
                outputs, audit = fit_forecasts(
                    prices,
                    None,
                    features,
                    params,
                )
                partial, _ = fit_forecasts(
                    prices.iloc[:80],
                    None,
                    features,
                    params,
                )
                pd.testing.assert_frame_equal(outputs.iloc[:80], partial)
                self.assertTrue((audit["fits"]["last_label_date"] <= audit["fits"]["date"]).all())
                self.assertEqual(set(audit["importance"]["feature"]), set(features))

    def test_sweep_handles_nodes_without_explicit_params(self) -> None:
        ids = self.service.sweep(
            self.plan,
            self.snapshot,
            "2022-01-04",
            "2022-06-30",
            "ledger",
            "slippage_bps",
            [0, 10],
            self.run_id,
        )
        comparison = self.service.compare_runs(*ids)
        self.assertEqual(set(comparison["node_id"]), {"ledger"})
        self.assertEqual(len(comparison), 2)
        self.assertGreater(comparison["total_cost"].iloc[-1], comparison["total_cost"].iloc[0])
