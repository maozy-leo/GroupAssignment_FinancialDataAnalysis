"""Integration checks for provenance, persistence, dashboards and failure recovery."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from FinalProject.agents.language import LanguageClient
from FinalProject.app_dash import _metrics, create_app
from FinalProject.charts import make_charts
from FinalProject.contracts import MARKET, SIMULATED, ResearchError, preset, validate_request
from FinalProject.data import MarketRepository
from FinalProject.workflow import ResearchService


class WorkflowTest(unittest.TestCase):
    """Exercise public requests against the supplied database, without an API key."""

    def setUp(self) -> None:
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.service = ResearchService(Path(self.folder.name))
        self.addCleanup(self.service.close)

    def test_persisted_review_and_concurrent_submission(self) -> None:
        request = preset("portfolio_comparison")

        def submit(_: int) -> str:
            return self.service.submit_run(request, "identical")

        with ThreadPoolExecutor(max_workers=3) as pool:
            ids = list(pool.map(submit, range(3)))
        self.assertEqual(len(set(ids)), 1)
        state = self.service.wait(ids[0])
        self.assertEqual(state["status"], "awaiting_confirmation", state.get("error"))
        self.assertEqual(state["report_mode"], "Fallback")
        self.assertEqual(len(state["data_info"]["sources"]), 2)
        other = ResearchService(Path(self.folder.name))
        self.addCleanup(other.close)
        self.assertEqual(other.get_run(ids[0]), state)
        with self.assertRaises(ResearchError):
            other.confirm_run(ids[0], "stale", "confirmed")
        confirmed = other.confirm_run(ids[0], state["report_version"], "confirmed")
        self.assertEqual(self.service.get_run(ids[0])["status"], confirmed["status"])
        with self.assertRaises(ResearchError):
            other.submit_run({**request, "end": "2024-10-20"}, "identical")

    def test_simulated_fallback_is_explicit_and_auditable(self) -> None:
        original = MarketRepository.prices

        def unavailable(
            repository,
            instruments,
            frequency,
            end,
            snapshot_id,
        ):
            if snapshot_id == MARKET:
                raise ResearchError("INSUFFICIENT_DATA", "指定真实快照缺行情")
            return original(
                repository,
                instruments,
                frequency,
                end,
                snapshot_id,
            )

        request = {**preset("volatility_forecast"), "end": "2025-02-28"}
        with patch.object(MarketRepository, "prices", unavailable):
            failed = self.service.wait(self.service.submit_run(request, "pinned"))
            self.assertEqual(failed["error"]["code"], "INSUFFICIENT_DATA")
            state = self.service.wait(
                self.service.submit_run(
                    {**request, "allow_simulated_fallback": True},
                    "fallback",
                )
            )
        self.assertEqual(state["effective_request"]["snapshot_id"], SIMULATED)
        self.assertEqual(state["request"]["snapshot_id"], MARKET)
        self.assertEqual(state["data_info"]["data_kind"], "simulated")
        self.assertIn(SIMULATED, state["report"])

    def test_each_dashboard_has_two_figures_and_three_metrics(self) -> None:
        app = create_app(self.service, False)
        client = app.server.test_client()
        for path in ("/", "/_dash-layout", "/_dash-dependencies"):
            self.assertEqual(client.get(path).status_code, 200)
        for task in (
            "portfolio_comparison",
            "strategy_backtest",
            "volatility_forecast",
            "combined_allocation",
        ):
            with self.subTest(task=task):
                run_id = self.service.submit_run(preset(task), task)
                state = self.service.wait(run_id)
                self.assertEqual(state["status"], "awaiting_confirmation", state.get("error"))
                self.assertEqual(len(_metrics(state)), 3)
                figures = make_charts(
                    task,
                    lambda key: self.service.read_artifact(run_id, key),
                    set(state["artifacts"]),
                )
                self.assertTrue(all(figure.data for figure in figures))

    def test_invalid_inputs_and_offline_parser(self) -> None:
        form = preset("portfolio_comparison")
        for patch_values in (
            {"start": "20240201"},
            {"query": ""},
            {"parameters": {"max_weight": float("nan")}},
        ):
            with self.subTest(patch=patch_values), self.assertRaises(ResearchError):
                validate_request({**form, **patch_values})
        result, mode, _ = LanguageClient(False).parse("检验组合", form)
        self.assertEqual(mode, "Fallback")
        self.assertEqual(result["parameters"], form["parameters"])
