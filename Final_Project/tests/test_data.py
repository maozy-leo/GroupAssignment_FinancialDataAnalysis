"""Regression checks for read-only data access and the legacy data tools."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from agents import TOOL_REGISTRY, call_tool, get_connection, resolve_db_path
from financial_core.data import DATABASE, MarketDataStore


class DataValidationTests(unittest.TestCase):
    """Validation failures must be detected even without any local data."""

    def test_invalid_parameters(self) -> None:
        store = MarketDataStore()
        for symbols in ([], ["600000"], ["600519.SH", "600519.sh"]):
            with self.assertRaises(ValueError):
                store.prices(symbols, "2025-02-01", "2025-02-03")
        for invalid in ("2025-02-29", "20250201", "2025-03-02"):
            with self.assertRaises(ValueError):
                store.prices(["600519.SH"], invalid, "2025-03-01")
        with self.assertRaises(ValueError):
            store.panel(
                ["600519.SH"],
                "2025-01-01",
                "2025-01-02",
                warmup=-1,
            )

    def test_external_inputs_rejected(self) -> None:
        self.assertEqual(len(TOOL_REGISTRY), 17)
        with self.assertRaises(ValueError):
            get_connection("other.duckdb")
        result = json.loads(call_tool("get_event_features", events="external.csv"))
        self.assertIn("error", result)


@unittest.skipUnless(DATABASE.is_file(), "本机未安装行情库")
class MarketDataTests(unittest.TestCase):
    """Compare API results with locally stored observations."""

    def test_catalogue(self) -> None:
        store = MarketDataStore()
        with patch.dict("os.environ", {"MARKET_DB": "external.duckdb"}):
            self.assertEqual(resolve_db_path(), DATABASE)
        self.assertGreater(store.snapshot_info()["n_symbols"], 1)
        self.assertEqual(store.inspect("600519.SH")["n_symbols"], 1)
        stock = store.search("600519.sh")[0]
        self.assertEqual(store.search(stock["name"])[0], stock)
        response = json.loads(call_tool("search_symbols", keyword=stock["name"]))
        self.assertEqual(response["matches"][0]["symbol"], stock["symbol"])

    def test_shared_warmup_and_ordering(self) -> None:
        store = MarketDataStore()
        symbols = ["600519.SH", "600000.SH"]
        prices = store.prices(
            symbols,
            "2025-01-01",
            "2025-01-06",
            warmup=5,
        )
        panel = store.panel(
            symbols,
            "2025-01-01",
            "2025-01-06",
            warmup=5,
        )
        self.assertIn("industry", panel)
        self.assertTrue(prices.set_index(["date", "symbol"]).index.is_monotonic_increasing)
        self.assertEqual(len(prices.loc[prices["date"] < "2025-01-01"]), 10)
        pd.testing.assert_frame_equal(panel[prices.columns], prices)
        with self.assertRaises(ValueError):
            store.prices(["510050.SH"], "2025-01-01", "2025-01-06")

    def test_diagnostic_sql_and_cache(self) -> None:
        query = "SELECT symbol FROM prices ORDER BY date, symbol LIMIT 2"
        with TemporaryDirectory() as directory:
            with patch("agents.tool_runtime.CACHE_DIR", Path(directory)):
                response = json.loads(call_tool("query_sql", sql=query, max_rows=1))
                self.assertEqual(response["n_rows_total"], 2)
                self.assertTrue(Path(response["saved_to"]).is_file())
        rejected = (
            "SELECT * FROM read_csv('external.csv')",
            "DROP TABLE prices",
            "SELECT 1; SELECT 2",
        )
        for sql in rejected:
            self.assertIn("error", json.loads(call_tool("query_sql", sql=sql)))
