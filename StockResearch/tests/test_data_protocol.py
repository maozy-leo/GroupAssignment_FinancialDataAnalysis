"""Verify date semantics and consistent discovery across the local JSON data interfaces."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from flask import Flask

from StockResearch.factor_library.api import register_api as register_factors
from StockResearch.interface.data_api import register_api
from StockResearch.service import ResearchService


class LocalDataProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.service = ResearchService(root)
        packet = json.loads(
            (Path(__file__).parent / "fixtures" / "baostock_daily_20261202.json").read_text()
        )
        self.day = packet["date"]
        hub = self.service.hub
        hub.side.save_calendar(packet)
        hub.side.save_day(packet)
        hub.side.save_sectors(packet, self.day)
        server = Flask(__name__)
        register_api(server, self.service)
        register_factors(server, self.service)
        self.client = server.test_client()

    def test_exact_day_and_historical_membership(self) -> None:
        """Keep stock bars on their requested day and identify different classification dates."""
        base = "/api/v1/datahub"
        quotes = self.client.get(f"{base}/days/{self.day}/bars?limit=1").get_json()
        self.assertEqual((quotes["total"], len(quotes["rows"])), (3, 1))
        self.assertEqual(quotes["rows"][0]["date"], self.day)
        self.assertEqual(quotes["coverage"]["observed"], 3)
        later = self.client.get(f"{base}/days/2026-12-05/bars").get_json()
        self.assertEqual(later["total"], 0)
        self.assertEqual(later["coverage"]["latest_observed_session"], self.day)
        members = self.client.get(f"{base}/industries?date={self.day}").get_json()["rows"]
        self.assertEqual((members[0]["as_of"], members[0]["date"]), (self.day, "2026-11-30"))
        banks = self.client.get(f"{base}/stocks?industry=J66&date={self.day}").get_json()
        self.assertEqual(banks["matched_total"], 1)
        self.assertEqual(banks["items"][0]["symbol"], "600000.SH")
        self.assertEqual(self.client.get(f"{base}/stocks?limit=120").status_code, 400)

    def test_search_definition_description_in_http_and_sql(self) -> None:
        """Keep the searchable SQL and HTTP descriptions aligned with the same factor revision."""
        library = self.service.factors.library
        key = "ta.ema20"
        found = self.client.get(
            "/api/v1/factor-library",
            query_string={"q": "指数移动平均"},
        ).get_json()
        self.assertIn(key, {item["factor_key"] for item in found})
        with library.connection() as database:
            description = database.execute(
                "SELECT description FROM factor_definitions WHERE factor_key=?", [key]
            ).fetchone()[0]
        self.assertEqual(
            next(item["description"] for item in found if item["factor_key"] == key), description
        )
