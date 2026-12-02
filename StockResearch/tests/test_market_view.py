"""Test market scope, point-in-time industry construction and evidence-bounded brief publication."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd
from flask import Flask

from StockResearch.market_view.analytics import _cross_section, _industry_series
from StockResearch.market_view.api import register_api
from StockResearch.market_view.brief import REVISION, MarketBriefAgent, _checked_sentence, _evidence
from StockResearch.market_view.ui import _brief_article, _chart, _overview


def market_report() -> dict:
    """Return a small numerical test fixture containing a halt and a missing price reference."""
    quotes = pd.DataFrame(
        [
            ["600001.SH", "甲", "银行", 11, 10, 300, 3e8, True],
            ["600002.SH", "乙", "银行", 9, 10, 200, 2e8, True],
            ["000001.SZ", "丙", None, 10, 10, 0, 0, False],
            ["000002.SZ", "丁", None, 8, 0, 100, 1e8, True],
        ],
        columns=["symbol", "name", "industry", "close", "preclose", "volume", "amount", "tradable"],
    )
    result = _cross_section(quotes, {"date": "2024-01-03", "expected": 7, "complete": False})
    return {**result, "classification_date": "2024-01-03"}


class MarketViewTests(unittest.TestCase):
    def test_breadth_excludes_suspensions_and_unpriced_sessions(self) -> None:
        result = market_report()
        self.assertEqual(
            [
                result[k]
                for k in [
                    "observed",
                    "expected",
                    "eligible",
                    "advancing",
                    "declining",
                    "suspended",
                    "no_reference",
                ]
            ],
            [4, 7, 2, 1, 1, 1, 1],
        )
        self.assertEqual(result["gainers"][0]["symbol"], "600001.SH")
        self.assertEqual(result["losers"][0]["symbol"], "600002.SH")
        self.assertEqual(sum(result["breadth_histogram"].values()), 2)
        self.assertEqual(sum(row["count"] for row in result["amount_distribution"]), 4)
        self.assertAlmostEqual(result["industries"][0]["change"], 0)
        self.assertFalse(result["complete"])
        self.assertEqual(len(_overview(result).children), 5)

    def test_industry_membership_replaces_snapshot_without_backfilling(self) -> None:
        days = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
        metadata = pd.DataFrame(
            [
                (days[1], "A", "银行"),
                (days[1], "B", "银行"),
                (days[2], "A", "工业"),
                (days[2], "B", "银行"),
            ],
            columns=["as_of", "symbol", "industry"],
        )
        metadata["date"] = metadata["as_of"]
        bars = pd.DataFrame(
            [
                (day, symbol, close, 100, 10, 1000, True)
                for day in [*days[:3], days[4]]
                for symbol, close in [("A", 120), ("B", 100)]
            ],
            columns=["date", "symbol", "close", "preclose", "volume", "amount", "tradable"],
        )
        result = _industry_series(
            "银行",
            days,
            metadata,
            bars,
        )
        self.assertTrue(pd.isna(result.iloc[0]["index"]))
        self.assertEqual(result.members.tolist(), [0, 2, 1, 1, 1])
        self.assertEqual(result.observed.tolist(), [0, 2, 1, 0, 1])
        self.assertAlmostEqual(result.iloc[1]["index"], 110)
        self.assertAlmostEqual(result.iloc[2]["index"], 110)
        self.assertTrue(pd.isna(result.iloc[3]["index"]))
        self.assertAlmostEqual(result.iloc[4]["index"], 100)
        self.assertEqual(len(_chart(result.to_dict("records"), industry=True).data), 2)

    @staticmethod
    def _reply(payload: dict) -> SimpleNamespace:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
                )
            ]
        )

    def test_editorial_sentences_use_cited_fields_and_separate_review(self) -> None:
        draft = {
            "lead": "breadth",
            "supporting": ["coverage", "median"],
            "summary": [
                {"text": "样本中涨跌家数相同。", "evidence_ids": ["breadth"]},
                {
                    "text": "已覆盖股票当天合计成交{turnover.values.amount}。",
                    "evidence_ids": ["turnover"],
                },
            ],
        }
        review = {
            "verdicts": [
                {"index": 0, "supported": True, "reason": "涨跌家数各一只"},
                {"index": 1, "supported": True, "reason": "全数来自成交额字段"},
            ]
        }
        client = Mock()
        client.chat.completions.create.side_effect = [self._reply(draft), self._reply(review)]
        with (
            TemporaryDirectory() as directory,
            patch(
                "StockResearch.market_view.brief._connection", return_value=(client, "unit-model")
            ),
        ):
            agent = MarketBriefAgent(Path(directory))
            agent.directory.mkdir()
            legacy = agent.directory / "old-editor.json"
            legacy.write_text('{"revision":"market-close-editor/1"}')
            with patch("StockResearch.market_view.brief.REVISION", "market-close-editor/1"):
                old_digest, _ = agent._key(market_report(), "unit-model")
            first = agent.generate(market_report())
            second = agent.generate(market_report())
            self.assertEqual(first["revision"], REVISION)
            self.assertNotEqual(first["evidence_sha256"], old_digest)
            self.assertEqual(legacy.read_text(), '{"revision":"market-close-editor/1"}')
            self.assertFalse(first["cached"])
            self.assertTrue(second["cached"])
            self.assertEqual(first["summary_mode"], "editorial")
            self.assertIn("turnover", [item["id"] for item in first["observations"]])
            self.assertIn("部分样本", first["coverage"])
            self.assertEqual(first["summary"][1]["text"], "已覆盖股票当天合计成交6.00 亿元。")
            self.assertEqual(
                first["summary"][1]["value_bindings"], {"turnover.amount": "6.00 亿元"}
            )
            self.assertTrue(_brief_article(first).children)
            self.assertEqual(client.chat.completions.create.call_count, 2)
            payload = json.loads(
                client.chat.completions.create.call_args_list[1].kwargs["messages"][-1]["content"]
            )
            self.assertEqual(set(payload["sentences"][0]["facts"]), {"breadth"})

    def test_unbound_numeric_external_news_and_partial_scope_rejected_locally(self) -> None:
        facts = _evidence(market_report())
        invalid = [
            ("样本共成交五倍。", ["turnover"]),
            ("样本成交达６亿元。", ["turnover"]),
            ("样本成交{turnover.amount}。", ["breadth"]),
            ("样本成交{turnover.unknown}。", ["turnover"]),
            ("样本受政策影响而普涨。", ["breadth"]),
            ("全市场下跌只数较多。", ["breadth"]),
            ("样本中涨跌家数相同。", ["unseen"]),
        ]
        for sentence, refs in invalid:
            with self.subTest(sentence=sentence), self.assertRaises(ValueError):
                _checked_sentence(
                    {"text": sentence, "evidence_ids": refs},
                    facts,
                    False,
                )

    def test_semantic_check_repairs_once_then_publishes_only_verified_facts(self) -> None:
        draft = {
            "lead": "breadth",
            "supporting": ["coverage", "turnover"],
            "summary": [
                {"text": "样本中上涨家数多于下跌家数。", "evidence_ids": ["breadth"]},
            ],
        }
        denied = {"verdicts": [{"index": 0, "supported": False, "reason": "实测涨跌家数持平"}]}
        reply = self._reply
        client = Mock()
        client.chat.completions.create.side_effect = [
            reply(draft),
            reply(denied),
            reply(draft),
            reply(denied),
        ]
        with (
            TemporaryDirectory() as directory,
            patch(
                "StockResearch.market_view.brief._connection", return_value=(client, "unit-model")
            ),
        ):
            agent = MarketBriefAgent(Path(directory))
            rejected = agent.generate(market_report())
            self.assertEqual(rejected["summary_mode"], "verified_facts")
            self.assertEqual(rejected["summary"], [])
            self.assertNotIn("多于下跌", json.dumps(rejected, ensure_ascii=False))
            self.assertEqual(client.chat.completions.create.call_count, 4)
            self.assertTrue(agent.cached(market_report())["cached"])
            # A subsequent explicit click can replace a temporary facts-only edition.
            good = {
                **draft,
                "summary": [{"text": "样本上涨与下跌家数持平。", "evidence_ids": ["breadth"]}],
            }
            client.chat.completions.create.side_effect = [
                reply(good),
                reply({"verdicts": [{"index": 0, "supported": True, "reason": "两者相等"}]}),
            ]
            final = agent.generate(market_report())
            self.assertEqual(final["summary_mode"], "editorial")
            self.assertEqual(final["evidence_sha256"], rejected["evidence_sha256"])

    def test_api_brief_reads_warehouse_evidence_and_quotes_are_read_only(self) -> None:
        app = Flask("test_market")
        register_api(app, SimpleNamespace(directory=Path(".")))
        with patch("StockResearch.market_view.api.MarketReader") as reader:
            reader.return_value.overview.return_value = market_report()
            client = app.test_client()
            self.assertEqual(
                client.get("/api/v1/market/overview?date=2024-01-03").json["observed"], 4
            )
            self.assertEqual(client.get("/api/v1/market/overview?date=tomorrow").status_code, 400)
            self.assertEqual(client.get("/api/v1/market/stocks/600001.SH").status_code, 400)
            self.assertEqual(client.get("/api/v1/market/brief?date=2024-01-03").status_code, 404)
