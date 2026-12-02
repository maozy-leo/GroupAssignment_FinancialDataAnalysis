"""Point-in-time market evidence and bounded Agent access through the real tool registry."""

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from jsonschema import Draft202012Validator

from StockResearch.equity_data.source import normalize_day
from StockResearch.equity_data.store import EquityStore
from StockResearch.newsroom.archive import NewsArchive
from StockResearch.service import ResearchService
from StockResearch.tests.test_equity_data import DAY, EASTMONEY
from StockResearch.workspace.market_evidence import MarketEvidence
from StockResearch.workspace.planner import _PlanningSession


class MarketEvidenceTests(TestCase):
    def setUp(self) -> None:
        clock = self.enterContext(
            patch("StockResearch.workspace.market_evidence.datetime", wraps=datetime)
        )
        clock.now.return_value = datetime(
            2026,
            12,
            3,
            tzinfo=timezone.utc,
        )
        self.workspace = Path(self.enterContext(TemporaryDirectory()))
        self.service = ResearchService(self.workspace)
        self.tools = MarketEvidence(self.workspace, DAY)

    def test_capital_source_units_and_pagination(self) -> None:
        stocks = [row["SECUCODE"] for row in EASTMONEY]
        store = EquityStore(self.workspace)
        store.publish(DAY, len(stocks), normalize_day(EASTMONEY, DAY, set(stocks)))
        args = {"symbols": stocks, "start": DAY, "end": DAY, "limit": 1}
        first = self.tools.read_local_capital(**args)
        second = self.tools.read_local_capital(**args, offset=first["next_offset"])
        self.assertEqual(first["total"], 3)
        self.assertEqual(first["cash_unit"], "CNY")
        self.assertEqual(second["rows"][0]["symbol"], "600000.SH")
        self.assertEqual(second["rows"][0]["total_shares"], 33305838300)
        self.assertEqual(second["rows"][0]["observation_basis"], "published")
        with (
            self.assertRaisesRegex(ValueError, "只读"),
            EquityStore(self.workspace, read_only=True).connect(write=True),
        ):
            self.fail("A planner must not acquire a capital writer")
        for changes in [
            {"symbols": []},
            {"symbols": stocks * 3},
            {"symbols": ["159915.SZ"]},
            {"limit": 25},
            {"offset": -1},
            {"end": "2026-12-03"},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.tools.read_local_capital(**(args | changes))

    def test_archive_cutoff_and_exact_microsecond_collision(self) -> None:
        archive = NewsArchive(self.workspace)
        base = {
            "scope": "600000.SH",
            "profile": "rules",
            "coverage": {},
            "model": "editor",
            "metrics": {"relevant": 1},
            "status": "edited",
            "labels": {},
            "articles": [
                {
                    "id": "N1",
                    "title": "报告第一个标题",
                    "excerpt": "公开摘录",
                    "url": "https://static.cninfo.com.cn/one.pdf",
                    "publisher": "发行人",
                    "source": "cninfo",
                    "precision": "day",
                    "published_at": "2025-01-01T00:00:00+08:00",
                }
            ],
            "highlights": [{"text": "第一份摘要", "quote": "标题", "refs": ["N1"]}],
        }
        timings = [
            ("before", "2025-01-02T18:00:00.000001+08:00"),
            ("after", "2025-01-02T18:00:00.000002+08:00"),
            ("another_day", "2025-01-03T00:00:00.000001+08:00"),
        ]
        for identifier, timestamp in timings:
            archive.save(base | {"id": identifier, "available_at": timestamp})
        tool = MarketEvidence(self.workspace, "2025-01-02")
        read = tool.read_archived_news
        self.assertEqual(read("600000.SH", "2025-01-02T09:59:59Z")["status"], "no_archive")
        self.assertEqual(read("600000.SH", "2025-01-02T10:00:00.000001Z")["report_id"], "before")
        self.assertEqual(read("600000.SH", "2025-01-03T18:00:00+08:00")["report_id"], "after")
        self.assertEqual(read("market", "2025-01-02T22:00:00+08:00")["rows"], [])
        archive.save(
            base
            | {
                "id": "market-fallback",
                "scope": "market",
                "status": "source_only",
                "available_at": "2025-01-02T15:12:11+08:00",
                "highlights": [],
            }
        )
        fallback = read("market", "2025-01-02T22:00:00+08:00")
        self.assertIsNone(fallback["metrics"])
        self.assertEqual(fallback["rows"][0]["kind"], "source_headline")
        sources = read("market", "2025-01-02T22:00:00+08:00", view="sources")
        self.assertEqual(sources["rows"][0]["url"], base["articles"][0]["url"])
        for params in [
            {"scope": ["market"]},
            {"as_of": "2025-01-02"},
            {"as_of": "2025-01-02T18:00:00"},
            {"limit": 9},
            {"offset": -1},
            {"scope": "600000.SH' UNION"},
        ]:
            with self.subTest(params=params), self.assertRaises(ValueError):
                read(**({"scope": "market", "as_of": "2025-01-02T18:00:00Z"} | params))

    def test_actual_service_context_and_read_only_absent_archives(self) -> None:
        context, reader = self.service._research_context(
            None,
            "2024-01-01",
            DAY,
            None,
            None,
        )
        session = _PlanningSession(
            context,
            self.service.catalog(),
            self.service.validate,
            reader,
            True,
        )
        schemas = {
            tool["function"]["name"]: Draft202012Validator(tool["function"]["parameters"])
            for tool in session.tools()
        }
        self.assertTrue(
            schemas["read_local_capital"].is_valid(
                {"symbols": ["600519.SH"], "start": DAY, "end": DAY}
            )
        )
        self.assertFalse(schemas["read_archived_news"].is_valid({"scope": "market", "as_of": DAY}))
        self.assertFalse(
            schemas["read_archived_news"].is_valid(
                {"scope": "600519.SH", "as_of": DAY + "T23:00:00+08:00", "limit": 9}
            )
        )
        capital = session.observe(
            "read_local_capital", {"start": DAY, "end": DAY, "symbols": ["600519.SH"]}
        )
        news = session.observe(
            "read_archived_news", {"scope": "market", "as_of": DAY + "T16:00:00+08:00"}
        )
        self.assertEqual(capital["total"], 0)
        self.assertEqual(news["status"], "no_archive")
        self.assertFalse((self.workspace / "equity_data").exists())
        self.assertFalse((self.workspace / "newsroom").exists())
