"""Regression checks for external evidence, observation timing and integrated news routes."""

from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from dash import Dash
from flask import Flask
import pandas as pd

from StockResearch.newsroom import editor, ui
from StockResearch.newsroom.api import register_api
from StockResearch.newsroom.desk import NewsDesk
from StockResearch.newsroom.sources import CHINA, Article, PublicNews, safe_link
from StockResearch.service import ResearchService


class NewsroomTests(unittest.TestCase):
    def setUp(self) -> None:
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.service = ResearchService(Path(workspace.name))
        self.service.universe = Mock(return_value=[{"symbol": "600519.SH", "name": "贵州茅台"}])
        self.desk = NewsDesk(self.service)
        self.provider = PublicNews("600519.SH", "贵州茅台", 3)
        self.article = Article(
            "贵州茅台披露分红 12 元",
            "每股派发现金红利。",
            "https://finance.sina.com.cn/example",
            "上市公司公告",
            "sina",
            (datetime.now(CHINA) - timedelta(days=2)).isoformat(),
        )
        self.rows = [self.article.document() | {"id": "N1"}]
        self.coverage = {"sina": {"status": "ok", "read": 1, "matched": 1}}
        self.draft = {
            "labels": [["N1", True, 1, "分红回购", 2]],
            "highlights": [
                {"text": "贵州茅台披露分红 12 元。", "refs": ["N1"], "quote": "披露分红"}
            ],
        }

    def test_retrieval_bounds_scope_links_duplicates_and_partial_sources(self) -> None:
        self.assertEqual(safe_link("https://sina.com.cn.other.example/path", "sina.com.cn"), "")
        self.assertEqual(safe_link("https://person@sina.com.cn/path", "sina.com.cn"), "")
        self.assertEqual(
            safe_link("http://finance.sina.com.cn/x#a", "sina.com.cn"),
            "https://finance.sina.com.cn/x",
        )
        self.assertFalse(
            self.provider.accepts(
                replace(
                    self.article,
                    published_at=(self.provider.start - timedelta(hours=1)).isoformat(),
                )
            )
        )
        self.assertFalse(self.provider.accepts(replace(self.article, code="600000")))
        self.assertFalse(
            self.provider.accepts(replace(self.article, title="16005190", excerpt="贵州旅游"))
        )
        self.assertTrue(
            self.provider.accepts(replace(self.article, title="600519：分红", excerpt=""))
        )
        with (
            patch.object(self.provider, "sina", return_value=[self.article, self.article]),
            patch.object(self.provider, "eastmoney", side_effect=ValueError("upstream change")),
        ):
            rows, coverage = self.provider.collect(["sina", "eastmoney"])
        self.assertEqual([row["id"] for row in rows], ["N1"])
        self.assertEqual(coverage["eastmoney"]["status"], "error")

    def test_editor_rejects_unknown_ids_unsupported_numbers_and_unattributed_text(self) -> None:
        draft = editor.validate(self.draft, self.rows)
        self.assertEqual(draft["labels"]["N1"]["tone"], 1)
        for edit in [
            {"quote": "虚构引文"},
            {"text": "获利 80 元"},
            {"refs": ["N99"]},
            {"text": "录得 12% 涨幅"},
        ]:
            invalid = self.draft | {"highlights": [self.draft["highlights"][0] | edit]}
            with self.assertRaises(ValueError):
                editor.validate(invalid, self.rows)
        with self.assertRaises(ValueError):
            editor.validate(self.draft | {"labels": [["N1", True, True, "分红回购", 2]]}, self.rows)
        partly_valid = self.draft | {
            "highlights": [
                *self.draft["highlights"],
                self.draft["highlights"][0] | {"quote": "错误"},
            ]
        }
        self.assertEqual(len(editor.validate(partly_valid, self.rows, True)["highlights"]), 1)

    def observe(self, scope: str = "600519") -> dict:
        def classify(_, retrieve):
            return editor.validate(self.draft, retrieve()), "fixture-model", "model_tool_call"

        with (
            patch.object(PublicNews, "collect", return_value=(self.rows, self.coverage)),
            patch.object(
                editor,
                "edit",
                side_effect=classify,
            ),
        ):
            return self.desk.refresh(scope, 3, ["sina"])

    def test_archive_factors_and_as_of_never_backfill_publication_date(self) -> None:
        first = self.observe()
        repeated = self.observe("茅台")
        self.assertEqual(first, repeated)
        report = self.desk.archive.get(first["report_id"])
        self.assertEqual(report["metrics"]["balance"], 100)
        self.assertGreater(report["available_at"][:10], self.rows[0]["published_at"][:10])
        release = self.desk.publish(first["report_id"], "balance")
        self.assertEqual(release["lineage"]["reports"], [first["report_id"]])
        early = self.service.factors.library.query(
            release["factor_key"], as_of=self.rows[0]["published_at"]
        )
        self.assertTrue(early.empty)
        late = self.service.factors.library.query(
            release["factor_key"], as_of=report["available_at"]
        )
        self.assertEqual(late.value.to_list(), [100])
        self.assertEqual(
            self.desk.publish(first["report_id"], "balance")["revision"], release["revision"]
        )
        invalid = self.observe("market")
        with self.assertRaisesRegex(ValueError, "个股"):
            self.desk.publish(invalid["report_id"], "balance")

    def test_weekend_signal_first_enters_the_following_decision_window(self) -> None:
        observed = self.observe()
        report = self.desk.archive.get(observed["report_id"])
        weekend = report | {
            "id": "weekend",
            "available_at": "2025-05-17T11:15:00+08:00",
            "metrics": report["metrics"] | {"balance": -50.0},
        }
        self.desk.archive.save(weekend)
        partial = weekend | {
            "id": "partial",
            "available_at": "2025-05-17T13:00:00+08:00",
            "complete_sources": False,
        }
        self.desk.archive.save(partial)
        release = self.desk.publish(weekend["id"], "balance")
        prices = pd.DataFrame(
            {"600519.SH": [1.0, 1.0]}, index=pd.to_datetime(["2025-05-16", "2025-05-19"])
        )
        panel = self.service.factors.library.panel(
            release["factor_key"], release["revision"], prices
        )
        self.assertTrue(pd.isna(panel.iloc[0, 0]))
        self.assertEqual(panel.iloc[1, 0], -50.0)
        self.assertNotIn("partial", release["lineage"]["reports"])

    def test_source_only_missing_instead_of_synthetic_neutral_signal(self) -> None:
        with (
            patch.object(PublicNews, "collect", return_value=(self.rows, self.coverage)),
            patch.object(editor, "edit", side_effect=ValueError("editor unavailable")),
        ):
            observed = self.desk.refresh("600519", 3, ["sina"])
        self.assertEqual(observed["status"], "source_only")
        fallback = self.desk.archive.get(observed["report_id"])
        self.assertEqual(fallback["source_headlines"], ["N1"])
        self.assertIsNotNone(ui._render(fallback, [fallback]))
        self.assertIsNone(observed["metrics"]["balance"])
        with self.assertRaises(ValueError):
            self.desk.publish(observed["report_id"], "events")
        with (
            patch.object(
                PublicNews,
                "collect",
                return_value=([], {"sina": {"status": "error", "reason": "upstream"}}),
            ),
            patch.object(editor, "edit", side_effect=ValueError("editor unavailable")),
            self.assertRaisesRegex(ValueError, "均未"),
        ):
            self.desk.refresh("600519", 3, ["sina"])

    def test_routes_dashboard_worker_submission_and_scope_validation(self) -> None:
        observed = self.observe()
        self.service.jobs = Mock()
        self.service.jobs.submit.return_value = {"id": "fixture-job"}
        server = Flask(__name__)
        register_api(server, self.service)
        app = Dash(__name__, server=server)
        ui.register_callbacks(app, self.service)
        app.layout = ui.layout(self.service, {"symbol": "600519"})
        client = server.test_client()
        self.assertEqual(client.get("/_dash-layout").status_code, 200)
        with client.get("/api/v1/news/assets/news.css") as stylesheet:
            self.assertEqual(stylesheet.status_code, 200)
        self.assertEqual(
            client.post("/api/v1/news/refresh", json={"symbol": "贵州茅台"}).status_code, 202
        )
        self.assertEqual(self.service.jobs.submit.call_args.args[0], "newsroom_refresh")
        self.assertEqual(self.service.jobs.submit.call_args.args[1]["symbol"], "600519.SH")
        self.assertEqual(
            client.post("/api/v1/news/refresh", json={"sources": ["other"]}).status_code, 400
        )
        self.assertEqual(client.post("/api/v1/news/refresh", json={"days": True}).status_code, 400)
        listing = client.get("/api/v1/news/reports?symbol=600519").get_json()
        self.assertEqual(listing[0]["id"], observed["report_id"])
        url = "/api/v1/news/reports/" + observed["report_id"]
        report = client.get(url).get_json()
        self.assertIn("分红", report["highlights"][0]["text"])
        self.assertIsNotNone(ui._render(report, [report]))
        self.assertEqual(client.post(url + "/factors", json={"metric": "events"}).status_code, 200)
