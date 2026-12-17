"""Regression checks for read-only access to the project's market database."""

import unittest
from unittest.mock import patch

import pandas as pd

from financial_core.data import DATABASE, MarketDataStore, market_connection


class DataValidationTests(unittest.TestCase):
    """Validation failures must be detected even without any local data."""

    def test_invalid_parameters(self) -> None:
        """Reject malformed date ranges, symbols and prehistory before reading prices."""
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


    def test_market_database_is_fixed_and_read_only(self) -> None:
        """Ignore external path overrides and keep the connection read-only."""
        with (
            patch.dict("os.environ", {"MARKET_DB": "external.duckdb"}),
            patch("pathlib.Path.is_file", return_value=True),
            patch("financial_core.data.duckdb.connect") as connect,
        ):
            market_connection()
        connect.assert_called_once_with(str(DATABASE), read_only=True)


@unittest.skipUnless(DATABASE.is_file(), "本机未安装行情库")
class MarketDataTests(unittest.TestCase):
    """Compare API results with locally stored observations."""

    def test_catalogue(self) -> None:
        """Look up an existing stock by symbol and display name."""
        store = MarketDataStore()
        self.assertGreater(store.snapshot_info()["n_symbols"], 1)
        self.assertEqual(store.inspect("600519.SH")["n_symbols"], 1)
        stock = store.search("600519.sh")[0]
        self.assertEqual(store.search(stock["name"])[0], stock)


    def test_shared_warmup_and_ordering(self) -> None:
        """Preserve the same prehistory and chronology with and without fundamentals."""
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
