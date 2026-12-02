"""Checks for online-only refresh and point-in-time stock snapshot integrity."""

import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from StockResearch.market import DEFAULT_DB, MarketError, StockMarket, _normalized_symbols


class RequestTests(unittest.TestCase):
    """Validate the public boundary before any network request."""

    def test_accepts_main_board_star_and_chinext_stock_codes(self) -> None:
        codes = _normalized_symbols(["688981.sh", "300750.SZ", "600036.SH"])
        self.assertEqual(codes, ["300750.SZ", "600036.SH", "688981.SH"])

    def test_rejects_nonstock_or_invalid_requests(self) -> None:
        with TemporaryDirectory() as root:
            market = StockMarket(Path(root) / "prices.duckdb")
            with patch("StockResearch.market._download") as download:
                for codes in (["510050.SH"], ["110038.SH"], ["000300.SH"], ["600036.SH"] * 2, []):
                    with self.subTest(codes=codes), self.assertRaises(MarketError):
                        market.refresh(codes, "2025-01-01", "2025-01-31")
                with self.assertRaises(MarketError):
                    market.refresh(["600036.SH"], "2025-02-01", "2025-01-31")
                download.assert_not_called()
            self.assertEqual(market.snapshots(), [])

    def test_upstream_failure_does_not_publish_or_substitute(self) -> None:
        with TemporaryDirectory() as root:
            market = StockMarket(Path(root) / "prices.duckdb")
            with patch(
                "StockResearch.market._download", side_effect=MarketError("BaoStock unavailable")
            ):
                with self.assertRaisesRegex(MarketError, "BaoStock unavailable"):
                    market.refresh(["600036.SH"], "2025-01-01", "2025-01-31")
            self.assertEqual(market.snapshots(), [])


class RealSnapshotTests(unittest.TestCase):
    """Verify the genuine downloaded corporate-action period without generated stock prices."""

    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_DB.is_file():
            raise unittest.SkipTest("需先运行 python -m StockResearch.market 下载真实股票行情。")
        cls.market = StockMarket()
        eligible = [
            s
            for s in cls.market.snapshots()
            if {"600036.SH", "600519.SH"} <= set(s["symbols"])
            and s["start"] <= "2020-07-06"
            and s["end"] >= "2020-07-13"
        ]
        if not eligible:
            raise unittest.SkipTest("需含招商银行和贵州茅台 2020-07-06 至 2020-07-13 的真实快照。")
        cls.manifest = eligible[0]
        cls.codes = ["600036.SH", "600519.SH"]
        frame = cls.market.bars(cls.manifest["snapshot_id"])
        sample = frame.loc[
            frame.symbol.isin(cls.codes) & frame.date.between("2020-07-06", "2020-07-13")
        ].copy()
        sample["date"] = sample["date"].dt.strftime("%Y-%m-%d")
        cls.sample = {
            "sdk_version": cls.manifest["sdk_version"],
            "sessions": sorted(sample["date"].unique()),
            "listings": [
                {
                    "symbol": s["symbol"],
                    "name": s["name"],
                    "ipo_date": s["ipo_date"],
                    "delist_date": s["delist_date"] or "",
                    "listing_status": "1",
                }
                for s in cls.manifest["coverage"]
                if s["symbol"] in cls.codes
            ],
            "bars": sample.to_dict(orient="records"),
        }

    def test_real_ex_dividend_raw_and_adjusted_marks(self) -> None:
        rows = pd.DataFrame.from_records(self.sample["bars"])
        cmb = rows.loc[rows.symbol == "600036.SH"].set_index("date")
        self.assertAlmostEqual(cmb.at["2020-07-10", "close"], 37.25)
        self.assertEqual(cmb.at["2020-07-10", "volume"], 152815945)
        self.assertNotEqual(cmb.at["2020-07-09", "adj_factor"], cmb.at["2020-07-10", "adj_factor"])
        self.assertAlmostEqual(
            cmb.at["2020-07-10", "open"] * cmb.at["2020-07-10", "adj_factor"],
            cmb.at["2020-07-10", "adj_open"],
        )
        panel = self.market.prices(self.manifest["snapshot_id"])
        self.assertAlmostEqual(
            panel.at[pd.Timestamp("2020-07-10"), "600036.SH"], cmb.at["2020-07-10", "adj_close"]
        )

    def test_vintage_replay_and_no_partial_write_on_bad_frame(self) -> None:
        with TemporaryDirectory() as root:
            market = StockMarket(Path(root) / "verify.duckdb")
            with patch("StockResearch.market._download", return_value=self.sample):
                first = market.refresh(self.codes, "2020-07-06", "2020-07-13")
                again = market.refresh(list(reversed(self.codes)), "2020-07-06", "2020-07-13")
            self.assertEqual(first, again)
            self.assertEqual(len(market.snapshots()), 1)
            clipped = copy.deepcopy(self.sample)
            clipped["bars"].pop(2)
            with patch("StockResearch.market._download", return_value=clipped):
                with self.assertRaisesRegex(MarketError, "缺少"):
                    market.refresh(self.codes, "2020-07-06", "2020-07-13")
            trailing = copy.deepcopy(self.sample)
            trailing["bars"] = [row for row in trailing["bars"] if row["date"] < "2020-07-13"]
            with patch("StockResearch.market._download", return_value=trailing):
                with self.assertRaisesRegex(MarketError, "缺少"):
                    market.refresh(self.codes, "2020-07-06", "2020-07-13")
            self.assertEqual(market.describe(first)["row_count"], len(self.sample["bars"]))
            self.assertEqual(market.prices(first).shape, (len(self.sample["sessions"]), 2))

    def test_source_coverage_and_universe(self) -> None:
        self.assertEqual(self.manifest["source"], "BaoStock")
        self.assertEqual(self.manifest["volume_unit"], "shares")
        self.assertEqual(len(self.manifest["content_sha256"]), 64)
        self.assertEqual(
            sum(row["rows"] for row in self.manifest["coverage"]), self.manifest["row_count"]
        )
        verified = {s["symbol"] for s in self.market.universe()}
        self.assertTrue(set(self.manifest["symbols"]) <= verified)
