"""Reference-data tests for historical coverage, relistings and immutable row budgets."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from StockResearch.baostock_feed import FeedError
from StockResearch.universe import _build_manifest, write_universe


class HistoricalUniverseTests(unittest.TestCase):
    """Use a short calendar around the exchange-disclosed code change."""

    def setUp(self) -> None:
        self.basic = pd.DataFrame(
            [
                ("sz.300114", "中航电测", "2010-08-27", "2025-02-17", "1", "0"),
                ("sz.302132", "中航成飞", "2010-08-27", "", "1", "1"),
                ("sh.600000", "浦发银行", "1999-11-10", "", "1", "1"),
                ("sh.689009", "九号公司", "2020-10-29", "", "1", "1"),
                ("bj.920008", "北证股票", "2022-01-01", "", "1", "1"),
                ("sh.000300", "沪深300", "2005-04-08", "", "2", "1"),
                ("sh.900900", "沪市B股", "1994-01-01", "", "1", "1"),
                ("sh.510300", "沪深300ETF", "2012-01-01", "", "4", "1"),
            ],
            columns=["code", "code_name", "ipoDate", "outDate", "type", "status"],
        )
        self.calendar = pd.DataFrame(
            {
                "calendar_date": ["2025-02-14", "2025-02-15", "2025-02-16", "2025-02-17"],
                "is_trading_day": ["1", "0", "0", "1"],
            }
        )
        self.endpoints = {
            "2025-02-14": self.basic.copy(),
            "2025-02-17": self.basic.loc[self.basic["code"].ne("sz.300114")].copy(),
        }

    def manifest(self) -> dict:
        return _build_manifest(
            self.basic,
            self.calendar,
            self.endpoints,
            "2025-02-14",
            "2025-02-17",
        )

    def test_historical_interval_uses_dated_security_identifier(self) -> None:
        actual = self.manifest()
        self.assertEqual(actual["symbol_count"], 3)
        self.assertEqual(actual["expected_rows"], 4)
        self.assertEqual((actual["active_at_start"], actual["active_at_end"]), (2, 2))
        windows = {
            row["symbol"]: (row["first_session"], row["last_session"]) for row in actual["listings"]
        }
        self.assertEqual(windows["302132.SZ"], ("2025-02-17", "2025-02-17"))
        self.assertEqual(windows["300114.SZ"], ("2025-02-14", "2025-02-14"))
        self.assertEqual(actual["exchange_counts"], {"SH": 1, "SZ": 2})
        self.assertEqual(self.manifest()["content_sha256"], actual["content_sha256"])

    def test_reject_partial_provider_inventory(self) -> None:
        self.endpoints["2025-02-17"] = self.endpoints["2025-02-17"].iloc[1:]
        with self.assertRaisesRegex(FeedError, "清单"):
            self.manifest()

    def test_preserve_previous_inventory_on_write_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "universe.json"
            write_universe(self.manifest(), path)
            before = path.read_bytes()
            with patch("StockResearch.universe.json.dump", side_effect=OSError("磁盘故障")):
                with self.assertRaises(OSError):
                    write_universe(self.manifest(), path)
            self.assertEqual(before, path.read_bytes())
            self.assertEqual(list(path.parent.iterdir()), [path])
