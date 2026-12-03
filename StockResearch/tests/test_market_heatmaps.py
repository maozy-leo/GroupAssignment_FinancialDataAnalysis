"""Test search-before-limit, turnover/return calibration, and bounded close-brief prose."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd
from flask import Flask

from StockResearch.market_view.analytics import STOCK_MAP_LIMIT, MarketReader, _cross_section
from StockResearch.market_view.api import register_api
from StockResearch.market_view.brief import SYSTEM, MarketBriefAgent, _checked_sentence, _evidence
from StockResearch.market_view.heatmaps import heatmap
from StockResearch.tests.test_market_view import market_report


class MarketHeatmapTests(TestCase):
    """Verify the common denominators and drill identifiers seen by tools, maps and the editor."""

    def setUp(self) -> None:
        self.reader = object.__new__(MarketReader)
        length = STOCK_MAP_LIMIT + 5
        self.quotes = pd.DataFrame(
            {
                "symbol": [f"{i:06}.SZ" for i in range(length)],
                "name": [f"股票{i}" for i in range(length)],
                "preclose": 100,
                "industry": ["银行"] * (length - 2) + ["零售", "零售"],
                "amount": [1e8 * (length - i) for i in range(length)],
                "close": [85.0 + i for i in range(length)],
                "tradable": True,
            }
        )
        self.quotes.loc[1, "preclose"] = 0
        self.quotes.loc[2, "amount"] = 0

    def test_bounded_view_filters_before_rank_and_preserves_full_denominator(self) -> None:
        with patch.object(
            self.reader, "_panel", return_value=(self.quotes, {"date": "2024-01-03"})
        ):
            sample = self.reader.stock_map("2024-01-03")
            self.assertEqual(len(sample["rows"]), STOCK_MAP_LIMIT)
            self.assertEqual(sample["eligible"], len(self.quotes) - 2)
            self.assertGreater(sample["amount"], sample["displayed_amount"])
            self.assertEqual(sample["rows"][0]["symbol"], "000000.SZ")
            sector = self.reader.stock_map("2024-01-03", industry="零售", order="gainers")
            self.assertEqual(sector["eligible"], 2)
            self.assertEqual(sector["rows"][0]["symbol"], self.quotes.symbol.iloc[-1])
            exact = self.reader.stock_map("2024-01-03", search=self.quotes.name.iloc[-1])
            self.assertEqual(len(exact["rows"]), 1)
            missing = self.reader.stock_map("2024-01-03", search=".*")
            self.assertEqual(missing["observed"], 0)
            with self.assertRaisesRegex(ValueError, "order"):
                self.reader.stock_map("2024-01-03", order="unknown")

    def test_map_area_colour_and_drill_id_keep_original_observations(self) -> None:
        with patch.object(
            self.reader, "_panel", return_value=(self.quotes, {"date": "2024-01-03"})
        ):
            sample = self.reader.stock_map("2024-01-03", industry="零售")
        trace = heatmap(sample["rows"], is_industry=False).data[0]
        self.assertEqual(list(trace.ids), [row["symbol"] for row in sample["rows"]])
        self.assertEqual(list(trace.values), [row["amount"] / 1e8 for row in sample["rows"]])
        self.assertEqual(trace.marker.cmin, -0.05)
        self.assertGreater(trace.marker.colors[0], trace.marker.cmax)
        self.assertIn(f"{sample['rows'][0]['change']:+.2%}", trace.hovertext[0])
        self.assertEqual(trace.textposition, "middle center")
        report = market_report()
        self.assertAlmostEqual(report["advance_ratio"], 0.5)
        self.assertAlmostEqual(report["advancing_amount_share"], 0.6)
        self.assertEqual(report["eligible_amount"], 5e8)
        self.assertEqual(_evidence(report)["participation"]["values"]["amount_share"], "60.0%")

    def test_prose_uses_at_most_two_numeric_fields_and_ignores_industry_codes(self) -> None:
        facts = _evidence(market_report())
        with self.assertRaisesRegex(ValueError, "两个数值"):
            _checked_sentence(
                {
                    "text": "样本上涨{breadth.advancing}，下跌{breadth.declining}，中位数{median.change}。",
                    "evidence_ids": ["breadth", "median"],
                },
                facts,
                False,
            )

    def test_missing_weight_and_colour_have_disjoint_exclusions(self) -> None:
        self.quotes.loc[3, "amount"] = float("inf")
        self.quotes.loc[4, "close"] = float("inf")
        self.quotes.loc[5, "tradable"] = False
        self.quotes.loc[6, "industry"] = None
        self.quotes["volume"] = 100
        report = _cross_section(self.quotes, {"date": "2024-01-03"})
        self.assertEqual(report["industry_map_scope"]["unclassified"], 1)
        self.assertEqual(report["industry_map_scope"]["no_change"], 2)
        self.assertEqual(report["industry_map_scope"]["missing_amount"], 1)
        self.assertNotIn("participation", _evidence(report))
        with patch.object(
            self.reader, "_panel", return_value=(self.quotes, {"date": "2024-01-03"})
        ):
            sample = self.reader.stock_map("2024-01-03")
        self.assertEqual(
            sample["excluded"],
            {
                "suspended": 1,
                "no_change": 2,
                "missing_amount": 1,
                "zero_amount": 1,
            },
        )
        self.assertEqual(sample["eligible"] + sum(sample["excluded"].values()), sample["observed"])

    def test_prompt_changes_isolate_published_close_brief(self) -> None:
        with (
            TemporaryDirectory() as directory,
            patch(
                "StockResearch.market_view.brief._connection", return_value=(Mock(), "test-model")
            ),
        ):
            agent = MarketBriefAgent(Path(directory))
            report = market_report()
            digest, _ = agent._key(report, "test-model")
            agent.directory.mkdir()
            (agent.directory / f"{digest}.json").write_text('{"headline":"已核验旧版简报"}')
            self.assertEqual(agent.cached(report)["headline"], "已核验旧版简报")
            with patch("StockResearch.market_view.brief.SYSTEM", SYSTEM + "新口径"):
                self.assertIsNone(agent.cached(report))
            self.assertEqual(agent.cached(report)["headline"], "已核验旧版简报")

    def test_api_checks_date_and_uses_dated_local_reader(self) -> None:
        app = Flask(__name__)
        register_api(app, self)
        self.directory = "."
        with patch("StockResearch.market_view.api.MarketReader") as reader:
            reader.return_value.stock_map.return_value = {"rows": []}
            client = app.test_client()
            self.assertEqual(client.get("/api/v1/market/stock-map").status_code, 400)
            route = (
                "/api/v1/market/stock-map?date=2024-01-03&industry=银行&search=平安&order=losers"
            )
            self.assertEqual(client.get(route).json["rows"], [])
            reader.return_value.stock_map.assert_called_once_with(
                "2024-01-03",
                industry="银行",
                order="losers",
                search="平安",
            )
