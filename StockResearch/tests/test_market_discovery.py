"""Test the Agent's dated market discovery against actual local BaoStock source rows."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from jsonschema import Draft202012Validator

from StockResearch.service import ResearchService
from StockResearch.workspace.planner import _PlanningSession


class DiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = ResearchService(self.enterContext(TemporaryDirectory()))
        self.fixture = json.loads(
            (Path(__file__).parent / "fixtures" / "baostock_daily_20261202.json").read_text()
        )
        self.service.hub.side.save_calendar(self.fixture)
        self.service.hub.side.save_day(self.fixture)
        self.day = self.fixture["date"]

    def test_history_cutoff_industry_and_full_page_counts(self) -> None:
        # These real classifications are dated Nov 30 but this archive was first retrieved Dec 3.
        self.service.hub.side.save_sectors(self.fixture, "2026-12-03")
        no_class = self.service.search_local_stocks(as_of=self.day, industry="J66")
        self.assertEqual(no_class["matched_total"], 0)
        self.assertIsNone(no_class["industry_vintage"])
        self.service.hub.side.save_sectors(self.fixture, self.day)
        snap = self.service.inspect_local_market("2026-12-04")
        self.assertEqual((snap["observed_start"], snap["observed_end"]), (self.day, self.day))
        self.assertEqual((snap["expected"], snap["observed"], snap["sectors"]), (3, 3, 3))
        self.assertEqual(snap["industries"]["J66货币金融服务"], 1)
        first = self.service.search_local_stocks(as_of=self.day, limit=2)
        last = self.service.search_local_stocks(
            as_of=self.day, limit=2, offset=first["next_offset"]
        )
        self.assertEqual((first["matched_total"], first["returned"], last["returned"]), (3, 2, 1))
        self.assertIsNone(last["next_offset"])
        items = first["items"] + last["items"]
        self.assertEqual([r["symbol"] for r in items], ["002653.SZ", "600000.SH", "600180.SH"])
        self.assertTrue(all(r["quote_observed"] for r in items))
        self.assertFalse(any(r["historical_partition_complete"] for r in items))
        self.assertEqual(
            self.service.search_local_stocks(historical_partitions_only=True)["matched_total"], 0
        )
        bank = self.service.search_local_stocks(as_of=self.day, query="浦发", industry="J66")
        self.assertEqual(bank["items"][0]["industry_source_date"], "2026-11-30")
        self.assertEqual(bank["industry_vintage"], self.day)
        self.assertEqual(self.service.search_local_stocks(as_of="2026-12-01")["items"], [])
        with self.assertRaisesRegex(ValueError, "limit"):
            self.service.search_local_stocks(limit=101)

    def test_planner_advertises_and_calls_only_connected_discovery_tools(self) -> None:
        context, reader = self.service._research_context(
            None,
            "2026-11-01",
            self.day,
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
        available = {t["function"]["name"]: t["function"]["parameters"] for t in session.tools()}
        schema = Draft202012Validator(available["search_local_stocks"])
        self.assertFalse(schema.is_valid({"limit": 200, "as_of": "today"}))
        self.assertTrue(schema.is_valid({"as_of": self.day, "query": "600000", "limit": 1}))
        result = session.observe(
            "search_local_stocks", {"as_of": self.day, "query": "600000", "limit": 1}
        )
        self.assertEqual(result["matched_total"], 1)
        self.assertEqual(result["items"][0]["name"], "浦发银行")
        self.assertEqual(session.observe("inspect_local_market", {})["observed"], 3)
        session.context = {}
        disconnected = [t["function"]["name"] for t in session.tools()]
        self.assertNotIn("search_local_stocks", disconnected)
        self.assertNotIn("inspect_local_market", disconnected)
