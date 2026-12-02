"""Regression tests for graph editing, stage handoff and result-page routing."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from StockResearch import editor, views
from StockResearch.app import append_branch, create_app
from StockResearch.examples import example_plan
from StockResearch.research_schema import tool_catalog, validate_plan
from StockResearch.service import ResearchService


class ResearchInterfaceTest(unittest.TestCase):
    """Exercise the Dash application through its public service and editing interfaces."""

    def test_node_rename_rewires_downstream_and_retains_parent(self) -> None:
        parent = example_plan()
        fields = {
            "edit-origin": "forecast",
            "edit-id": "predicted_return",
            "edit-tool": "signal",
            "port:prices": "market",
            "param:method": "ar1",
            "param:window": 80,
        }
        edited = editor.edit_node(parent, fields, tool_catalog())
        nodes = {node["id"]: node for node in edited["nodes"]}
        self.assertEqual(nodes["forecast_rank"]["inputs"]["signal"], "predicted_return")
        self.assertEqual(nodes["predicted_return"]["params"]["window"], 80)
        self.assertEqual(parent["nodes"][0]["id"], "forecast")
        with self.assertRaisesRegex(ValueError, "下游"):
            editor.edit_node(
                edited,
                {"edit-origin": "predicted_return"},
                tool_catalog(),
                remove=True,
            )

    def test_branch_preserves_baseline_costs_limits_and_ancestry(self) -> None:
        parent = example_plan()
        by_id = {node["id"]: node for node in parent["nodes"]}
        by_id["strategy"]["params"]["commission_bps"] = 6.5
        saved = deepcopy(parent)
        child = append_branch(parent, "alpha", "alpha")
        allocate, backtest, compare = child["nodes"][-3:]
        self.assertEqual(parent, saved)
        self.assertEqual(allocate["inputs"]["alpha"], "alpha")
        self.assertEqual(
            allocate["params"]["max_weight"], by_id["portfolio"]["params"]["max_weight"]
        )
        self.assertEqual(backtest["inputs"]["weights"], allocate["id"])
        self.assertEqual(backtest["params"], by_id["strategy"]["params"])
        self.assertEqual(compare["inputs"], {"left": backtest["id"], "right": "strategy"})
        reused = append_branch(child, "portfolio", "weights")
        validate_plan(reused)
        self.assertEqual(reused["nodes"][-2]["inputs"]["weights"], "portfolio")

    def test_backtest_selection_excludes_comparison_tables(self) -> None:
        run = {
            "plan": example_plan(),
            "artifacts": {
                "comparison": ["nav", "comparison"],
                "benchmark": ["nav"],
                "strategy": ["nav"],
            },
        }
        screen = views.node_screen(
            run,
            "test",
            "回测",
            "nav",
            preferred="comparison",
        )
        choices = screen["test-node"]
        self.assertEqual(choices.options, ["strategy", "benchmark"])
        self.assertEqual(choices.value, "strategy")
        screen = views.node_screen(
            run,
            "test",
            "回测",
            "nav",
            preferred="benchmark",
        )
        self.assertEqual(screen["test-node"].value, "benchmark")

    def test_score_can_branch_into_rule_based_targets(self) -> None:
        plan = append_branch(example_plan(), "momentum", "score")
        rules, ledger, _ = plan["nodes"][-3:]
        self.assertEqual(rules["tool"], "strategy")
        self.assertEqual(rules["inputs"], {"prices": "market", "score": "momentum"})
        self.assertEqual(ledger["inputs"]["weights"], rules["id"])
        run = {"plan": plan, "artifacts": {rules["id"]: ["weights", "decisions", "diagnostics"]}}
        screen = views.node_screen(
            run,
            "alloc",
            "组合",
            "weights",
            preferred=rules["id"],
        )
        self.assertEqual(screen["alloc-node"].value, rules["id"])

    def test_pages_and_catalog_share_one_http_server(self) -> None:
        with TemporaryDirectory() as home:
            service = ResearchService(Path(home))
            client = create_app(service).server.test_client()
            for route in views.ROUTES:
                with self.subTest(route=route):
                    self.assertEqual(client.get(route).status_code, 200)
            self.assertEqual(client.get("/_dash-layout").status_code, 200)
            self.assertEqual(client.get("/api/v1/catalog").get_json(), service.catalog())


if __name__ == "__main__":
    unittest.main()
