"""Offline tool protocol and end-to-end studies using scoped, temporary storage."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from pydantic import ValidationError

from financial_core.data import DATABASE
from research_tools import MemoryContext, RESEARCH_REGISTRY, ToolRequest, ToolResult
from research_tools.mcp import MCPAdapter
from workspace import Workspace
from workspace.artifacts import ArtifactContext


SYMBOLS = ["600519.SH", "000858.SZ", "600036.SH"]


def _sample() -> pd.DataFrame:
    """Generate three deterministic sinusoidal return streams and a scoring mask.

    Returns:
        Synthetic daily prices [360 days * 3 symbols, fields].
    """
    dates = pd.bdate_range("2020-01-01", periods=360)
    days = np.arange(len(dates))
    stocks: list[pd.DataFrame] = []
    for number, symbol in enumerate(SYMBOLS):
        close = 20 + days / 100 + np.sin(days / (number + 3))
        stocks.append(pd.DataFrame({
            "date": dates,
            "symbol": symbol,
            "adj_close": close,
            "volume": 100 + days % 13,
            "tradable": True,
            "is_evaluation": days >= 150,
        }))
    return pd.concat(stocks).sort_values(["date", "symbol"]).reset_index(drop=True)


class ToolTests(unittest.TestCase):
    """Test the public contract through the same artifact layer as agents."""

    def setUp(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        self.storage = Workspace(home)
        self.context = ArtifactContext(self.storage, [])
        self.dataset_id = self.context.save_table("prices", _sample())


    def call(self, name: str, **inputs: object) -> ToolResult:
        """Invoke a study with the test dataset and validate JSON round-tripping.

        Args:
            name: Public registered tool.
            inputs: Optional changes from the default frozen price sample.

        Returns:
            Validated result. Failures remain available for negative assertions.
        """
        request = ToolRequest(
            tool=name,
            run_id="run_001",
            task_id="task_003",
            inputs={"dataset_id": self.dataset_id, **inputs},
        )
        result = RESEARCH_REGISTRY.invoke(request, self.context)
        self.assertEqual(ToolResult.model_validate_json(result.model_dump_json()), result)
        return result


    def _reference(self, result: ToolResult, name: str) -> str:
        self.assertEqual(result.status, "success", result.error)
        return next(ref.id for ref in result.artifacts if ref.type == name)


    def _consume(self, name: str, reference: str) -> dict:
        response = MCPAdapter().call_tool(
            name,
            {"artifact_id": reference},
            run_id="run_001",
            task_id="task_004",
            context=self.context,
        )
        self.assertFalse(response["isError"], response)
        return response["structuredContent"]


    def test_discovery_and_routing(self) -> None:
        """Check version errors, schema discovery and rejection of unsafe identifiers."""
        catalog = RESEARCH_REGISTRY.catalog()
        definitions = {entry["name"]: entry for entry in catalog}
        self.assertEqual(len(definitions), len(MCPAdapter().list_tools()))
        for item in catalog:
            self.assertEqual(item["input_schema"]["additionalProperties"], False)
            self.assertIn("artifacts", item["output_schema"]["properties"])
            self.assertTrue(item["execution"]["read_only"])
            self.assertGreater(item["execution"]["timeout_seconds"], 0)
            self.assertTrue(set(item["components"]) <= definitions.keys())
        json.dumps(catalog, allow_nan=False)
        self.assertEqual(self.call("unknown").error.code, "UNKNOWN_TOOL")
        self.assertEqual(
            self.call("backtest_strategy", strategy="invalid").error.code,
            "INVALID_INPUT",
        )
        with self.assertRaises(ValidationError):
            ToolRequest(tool="abc", run_id="test", task_id="../../files")
        request = ToolRequest(
            tool="analyze_stock",
            run_id="run",
            task_id="task",
            version="0.1.0",
        )
        failure = RESEARCH_REGISTRY.invoke(request, self.context)
        self.assertEqual(failure.error.code, "VERSION_MISMATCH")


    def test_dataset_isolation_and_warmup(self) -> None:
        """Require both a task-local table grant and sufficient history."""
        original = self.call("inspect_dataset")
        self.assertEqual(original.metrics["n_rows"], 1080)
        self.context = ArtifactContext(self.storage, [])
        self.assertEqual(self.call("inspect_dataset").status, "failed")

        self.dataset_id = self.context.save_table("prices", _sample().assign(is_evaluation=True))
        result = self.call("backtest_strategy")
        self.assertFalse(result.artifacts)
        self.assertTrue(result.error.retryable)
        self.assertEqual(result.error.code, "INSUFFICIENT_DATA")
        self.assertEqual(result.error.details["available"], 0)
        self.assertEqual(result.error.details["required"], 120)


    def test_strategy_composition(self) -> None:
        """Check consistent NAVs, trading dates and repeated robustness scenarios."""
        result = self.call(
            "evaluate_strategy",
            execution={"rebalance": "weekly", "commission": 0.0003, "slippage": 0.0002},
            parameters={"fast": 20, "slow": 120},
        )
        curve = self.context.read_table(self._reference(result, "equity_curve"))
        self.assertEqual(len(curve), 210)
        self.assertAlmostEqual(curve["equity"].iloc[-1] - 1, result.metrics["total_return"])
        self.assertTrue((curve["date"] > curve["signal_date"]).all())
        self.assertEqual(len(result.provenance["components"]), 6)
        self.assertEqual(result.provenance["dataset_id"], self.dataset_id)
        self.assertEqual(result.metrics["n_folds"], 4)
        self.assertEqual(result.metrics["sensitivity_n"], 2)
        self.assertEqual(result.metrics["cost_scenarios_n"], 3)
        self.assertEqual(self.call("compare_strategies").metrics["comparison_n"], 2)
        stress = self.call("stress_test")
        self.assertIn("worst_20d_return", stress.metrics, stress.error)

        for tool in (
            "backtest_strategy", "parameter_sensitivity", "transaction_cost_test",
            "walk_forward_test", "compare_benchmark",
        ):
            with self.subTest(tool=tool):
                study = self.call(tool, strategy="momentum", parameters={"lookback": 10})
                self.assertEqual(study.status, "success", study.error)


    def test_risk_portfolio_factor_and_plots(self) -> None:
        """Reconcile risk shares, weights and factor evidence with authorized plots."""
        self.assertEqual(self.call("analyze_market").metrics["n_symbols"], 3)
        outcome = self.call("analyze_stock", universe=SYMBOLS[:1])
        image = self._consume("plot_equity", self._reference(outcome, "equity_curve"))
        image_id = image["artifacts"][0]["id"]
        self.assertTrue(self.context.read_file(image_id)[0].startswith(b"\x89PNG"))

        risk = self.call("analyze_risk")
        portfolio = self.call("analyze_portfolio")
        self.assertAlmostEqual(risk.metrics["var_95"], portfolio.metrics["var_95"])
        attribution = self.call("risk_attribution")
        details = self.context.read_table(self._reference(attribution, "attribution"))
        self.assertAlmostEqual(details["risk_share"].sum(), 1)
        self.assertAlmostEqual(
            details["risk_contribution"].sum(),
            risk.metrics["annual_volatility"],
        )
        allocation = self.call("optimize_portfolio", max_weight=0.4)
        weights = self.context.read_table(self._reference(allocation, "weights"))
        self.assertAlmostEqual(weights["weight"].sum(), 1)
        self.assertLessEqual(weights["weight"].max(), 0.400001)

        factor = self.call("analyze_factor", factor="low_volatility")
        self._consume("plot_factor_analysis", self._reference(factor, "factor_daily"))
        comparison = self.call("compare_factors")
        self.assertIn("momentum_rank_ic", comparison.metrics, comparison.error)


    def test_predictions_and_treatment(self) -> None:
        """Verify predictions and treatment estimates through a second invocation."""
        training = self.call("train_predictor", universe=SYMBOLS[:1])
        detailed = self._reference(training, "predictions")
        validation = self._consume("evaluate_predictor", detailed)
        for name in ("accuracy", "auc", "f1", "baseline_accuracy"):
            self.assertAlmostEqual(training.metrics[name], validation["metrics"][name])
        estimate = self.call(
            "estimate_did",
            treated_symbols=SYMBOLS[:1],
            intervention_date="2021-01-01",
        )
        panel_id = self._reference(estimate, "did_panel")
        direct = self.call("estimate_did", dataset_id=panel_id)
        self.assertEqual(direct.metrics, estimate.metrics)


    def test_worker_context(self) -> None:
        """Run against one frozen input without needing the host artifact service."""
        context = MemoryContext(_sample())
        extracted = context.read_table("prices")
        extracted["is_evaluation"] = False
        request = ToolRequest(
            tool="backtest_strategy",
            run_id="worker",
            task_id="backtest",
            inputs={"dataset_id": "prices"},
        )
        result = RESEARCH_REGISTRY.invoke(request, context)
        curve_id = self._reference(result, "equity_curve")
        self.assertEqual(len(context.read_table(curve_id)), 210)
        image_id = self._reference(result, "equity_plot")
        self.assertTrue(context.images[image_id].startswith(b"\x89PNG"))
        with self.assertRaises(ValueError):
            MemoryContext(_sample()).read_table(curve_id)


    @unittest.skipUnless(DATABASE.is_file(), "需要本地数据库验证市场切片与 ST 事件")
    def test_live_preparation_and_study(self) -> None:
        """Verify price, fundamental and event reads against the local DuckDB."""
        scope = {"start": "2025-01-01", "end": "2025-12-31"}
        adapter = MCPAdapter()
        for name, inputs in (
            ("prepare_dataset", {**scope, "universe": SYMBOLS, "include_fundamentals": True}),
            ("event_study", scope),
            ("backtest_strategy", {**scope, "universe": SYMBOLS}),
        ):
            with self.subTest(name=name):
                response = adapter.call_tool(
                    name,
                    inputs,
                    run_id="live",
                    task_id=name,
                    context=self.context,
                )
                self.assertFalse(response["isError"], response)
                record = response["structuredContent"]
                if name != "event_study":
                    frame = self.context.read_table(record["provenance"]["dataset_id"])
                    self.assertTrue(frame["is_evaluation"].any())
                    self.assertFalse(frame["is_evaluation"].all())
