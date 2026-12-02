"""Regression tests for graph editing, stage handoff and result-page routing."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from StockResearch import studio_views, views
from StockResearch.app import create_app
from StockResearch.examples import example_plan
from plotly.utils import PlotlyJSONEncoder
from StockResearch.service import ResearchService


class ResearchInterfaceTest(unittest.TestCase):
    """Exercise the Dash application through its public service and editing interfaces."""

    def test_home_has_one_primary_question_and_optional_scope(self) -> None:
        with TemporaryDirectory() as home:
            service = ResearchService(Path(home))
            contents = studio_views.landing(service, {"idea": "factor"})
            rendered = json.dumps(contents, cls=PlotlyJSONEncoder, ensure_ascii=False)
            self.assertIn("question-input", rendered)
            self.assertIn(studio_views.IDEAS["factor"][2], rendered)
            self.assertIn("生成研究方案", rendered)
            self.assertNotIn("研究图与工具参数", rendered)
            self.assertNotIn("edit-origin", rendered)
            self.assertEqual(service.sessions(), [])

    def test_session_keeps_plan_revision_and_transcript_together(self) -> None:
        with TemporaryDirectory() as home:
            service = ResearchService(Path(home))
            study = service.new_session("研究动量")
            study.update(
                plan=example_plan(),
                plan_revision=1,
                status="planned",
                brief={
                    "objective": "检验因子",
                    "steps": ["估计预测", "比较组合"],
                    "assumptions": ["先形成信号再执行"],
                },
                messages=[
                    {"content": "研究动量", "role": "user"},
                    {"content": "方案已生成", "role": "assistant"},
                ],
            )
            rendered = json.dumps(
                studio_views.conversation(service, study, {}),
                cls=PlotlyJSONEncoder,
                ensure_ascii=False,
            )
            for content in [
                "继续研究",
                "运行这份方案",
                "检验因子",
                "先形成信号再执行",
                "估计预测",
                "研究动量",
            ]:
                self.assertIn(content, rendered)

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

    def test_comparison_surfaces_both_factor_versions_and_environment_change(self) -> None:
        previous = {
            "run_id": "one",
            "code_sha256": "version_a",
            "plan": {"nodes": [{"id": "ic", "tool": "evaluate"}]},
            "metrics": {"ic": [{"mean_rank_ic": 0.01}]},
        }
        current = {
            **previous,
            "run_id": "two",
            "code_sha256": "version_b",
            "metrics": {"ic": [{"mean_rank_ic": -0.02}]},
        }
        content = json.dumps(
            studio_views.version_results(previous, current),
            cls=PlotlyJSONEncoder,
            ensure_ascii=False,
        )
        for expected in ("上一版", "当前版", "计算实现", "0.01", "-0.02"):
            self.assertIn(expected, content)

    def test_planned_sorting_and_market_scope_are_visible(self) -> None:
        plan = {
            "plan": example_plan(),
            "market_request": {"symbols": ["600036.SH", "600519.SH"]},
            "brief": {"ranking_rules": ["市净率由低至高排序"]},
            "start": "2024-01-02",
            "end": "2024-12-31",
        }
        panel = studio_views.plan_panel(plan)
        visible = next(
            item for item in panel.children if getattr(item, "className", None) == "plan-checks"
        )
        rendered = json.dumps(visible, cls=PlotlyJSONEncoder, ensure_ascii=False)
        for expected in ("市净率由低至高排序", "600036.SH", "2024-12-31"):
            self.assertIn(expected, rendered)

    def test_record_links_pin_session_or_experiment(self) -> None:
        row = {
            "updated_at": "2026-12-02T10:00:00Z",
            "status": "completed",
            "name": "往期实验",
            "run_id": "abc",
        }
        result, session = studio_views.history_rows(
            [row, {**row, "session_id": "def", "title": "对话"}]
        )
        self.assertEqual(result.href, "/results?run=abc")
        self.assertEqual(session.href, "/?session=def")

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
