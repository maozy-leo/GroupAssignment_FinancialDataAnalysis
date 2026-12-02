"""Factor snapshot integrity, upstream provenance and causal numerical regression checks."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from StockResearch.factor_sources import local_values, remote_values
from StockResearch.factors import FactorStore
from StockResearch.market import DEFAULT_DB, StockMarket
from StockResearch.tests.market_fixture import copy_archive


class CatalogTests(unittest.TestCase):
    def test_catalog_and_input_validation(self) -> None:
        with TemporaryDirectory() as location:
            store = FactorStore(StockMarket(Path(location) / "bars.duckdb"))
            definitions = store.catalog()
            self.assertEqual(len(definitions), len({item["factor_key"] for item in definitions}))
            self.assertEqual({item["provider"] for item in definitions}, {"baostock", "qlib", "ta"})
            for item in definitions:
                self.assertTrue(item["source_url"].startswith("https://"))
                self.assertTrue(item["unit"])
            for keys in [[], ["made_up"], ["ta.rsi14", "ta.rsi14"]]:
                with self.subTest(keys=keys), self.assertRaisesRegex(ValueError, "factor_keys"):
                    store.materialize("unknown_market", keys)
            self.assertEqual(store.snapshots(), [])


class StockFactorTests(unittest.TestCase):
    """Use the available verified stock vintage for all price and signal data."""

    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_DB.is_file():
            raise unittest.SkipTest("请先获取至少 60 个交易日的股票行情。")
        # Supplier-refresh tests exercise a standalone price archive. A live workspace
        # may now also own a warehouse export that correctly serves the same IDs locally.
        cls.archive = TemporaryDirectory()
        cls.addClassCleanup(cls.archive.cleanup)
        root = Path(cls.archive.name)
        for source in [DEFAULT_DB, DEFAULT_DB.with_name("factors.duckdb")]:
            if source.is_file():
                copy_archive(source, root)
        cls.market = StockMarket(root / DEFAULT_DB.name)
        snapshots = [item for item in cls.market.snapshots() if item["session_count"] > 60]
        if not snapshots:
            raise unittest.SkipTest("需含至少 60 个交易日的股票快照。")
        valued = {
            item["market_snapshot_id"]
            for item in FactorStore(cls.market).snapshots()
            if "baostock.pb_mrq" in item["factor_keys"]
        }
        cls.market_id = next(
            (item["snapshot_id"] for item in snapshots if item["snapshot_id"] in valued),
            snapshots[0]["snapshot_id"],
        )
        bars = cls.market.bars(cls.market_id)
        bars["date"] = bars["date"].astype("datetime64[ns]")
        cls.bars = bars.set_index(["date", "symbol"]).sort_index()

    def setUp(self) -> None:
        location = TemporaryDirectory()
        self.addCleanup(location.cleanup)
        self.enterContext(
            patch(
                "StockResearch.provider_session._LOCK_PATH", Path(location.name) / "provider.lock"
            )
        )
        self.store = FactorStore(self.market, Path(location.name) / "factors.duckdb")

    def test_freeze_reopen_and_prevent_cross_vintage_reads(self) -> None:
        keys = ["qlib.roc20", "qlib.std20", "ta.rsi14"]
        first = self.store.materialize(self.market_id, keys)
        repeated = self.store.materialize(self.market_id, keys[::-1])
        self.assertEqual(first, repeated)
        reader = FactorStore(self.market, self.store.database)
        self.assertEqual(len(reader.snapshots(self.market_id)), 1)
        self.assertEqual(reader.snapshots("unknown"), [])
        manifest = reader.describe(first)
        self.assertEqual(manifest["row_count"], len(self.bars) * len(keys))
        self.assertEqual(len(manifest["content_sha256"]), 64)
        panel = reader.panel(first, "qlib.roc20", self.market_id)
        spot = self.market.prices(self.market_id)
        self.assertTrue(panel.index.equals(spot.index))
        symbol = spot.columns[0]
        valid = panel[symbol].dropna().index[-1]
        self.assertAlmostEqual(
            panel.at[valid, symbol], (spot[symbol].shift(20) / spot[symbol]).loc[valid]
        )
        with self.assertRaisesRegex(ValueError, "行情快照"):
            reader.panel(first, "qlib.roc20", "different_market")
        with self.assertRaisesRegex(ValueError, "没有包含"):
            reader.panel(first, "ta.mfi14", self.market_id)

    def test_prefix_invariance_and_native_library_parity(self) -> None:
        from ta.momentum import RSIIndicator

        dates = self.bars.index.get_level_values("date")
        cutoff = dates.unique()[80] if dates.nunique() > 80 else dates.unique()[50]
        keys = ["ta.rsi14", "ta.mfi14", "qlib.roc20", "qlib.ma20", "ta.bollinger_p20"]
        early = local_values(self.bars[dates <= cutoff], keys)
        full = local_values(self.bars, keys)
        pd.testing.assert_frame_equal(early, full.loc[early.index])
        symbol = self.bars.index.get_level_values("symbol").unique()[0]
        closes = self.bars.xs(symbol, level="symbol")["adj_close"]
        expected = RSIIndicator(closes, window=14).rsi()
        np.testing.assert_allclose(
            full.xs(symbol, level="symbol")["ta.rsi14"], expected, equal_nan=True
        )

    def test_remote_response_rejects_revisions_and_missing_rows(self) -> None:
        # Replay a short real price/valuation response, then corrupt only its identity/keys.
        if not self.market.database.with_name("factors.duckdb").is_file():
            self.skipTest("需先联网获取 baostock.pb_mrq 的真实因子样本。")
        upstream = FactorStore(self.market)
        snapshots = [
            s for s in upstream.snapshots(self.market_id) if "baostock.pb_mrq" in s["factor_keys"]
        ]
        if not snapshots:
            self.skipTest("需先联网获取 baostock.pb_mrq 的真实因子样本。")
        frozen = upstream.panel(
            snapshots[0]["factor_snapshot_id"], "baostock.pb_mrq", self.market_id
        )
        bars = self.bars.iloc[:5]
        frame = bars[["close"]].reset_index()
        frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")
        frame["pbMRQ"] = [
            frozen.at[pd.Timestamp(day), symbol] for day, symbol in zip(frame.date, frame.symbol)
        ]
        rows = frame.to_dict("records")

        def response(records: list[dict]) -> CompletedProcess:
            return CompletedProcess([], 0, stdout=json.dumps({"rows": records}))

        with patch("StockResearch.provider_session.subprocess.run", return_value=response(rows)):
            panel = remote_values(bars, ["baostock.pb_mrq"])
            np.testing.assert_allclose(panel["baostock.pb_mrq"], frame["pbMRQ"])
        with patch(
            "StockResearch.provider_session.subprocess.run", return_value=response(rows[:-1])
        ):
            with self.assertRaisesRegex(ValueError, "股票和日期"):
                remote_values(bars, ["baostock.pb_mrq"])
        rows[0]["close"] += 1
        with patch("StockResearch.provider_session.subprocess.run", return_value=response(rows)):
            with self.assertRaisesRegex(ValueError, "收盘价"):
                remote_values(bars, ["baostock.pb_mrq"])

    def test_revised_factor_point_is_a_distinct_replayable_vintage(self) -> None:
        key = "baostock.pb_mrq"
        stock_store = FactorStore(self.market)
        available = [
            item for item in stock_store.snapshots(self.market_id) if key in item["factor_keys"]
        ]
        if not available:
            self.skipTest("需要已下载的真实市净率。")
        original = stock_store.panel(available[0]["factor_snapshot_id"], key, self.market_id)
        rows = (
            original.rename_axis(columns="symbol")
            .stack()
            .rename(key)
            .to_frame()
            .reindex(self.bars.index)
        )
        with patch("StockResearch.factors.remote_values", return_value=rows):
            first = self.store.materialize(self.market_id, [key])
        # A supplier may withdraw a previously published observation on a later retrieval.
        revised = rows.copy()
        day, symbol = revised[key].first_valid_index()
        revised.at[(day, symbol), key] = np.nan
        with patch("StockResearch.factors.remote_values", return_value=revised):
            second = self.store.materialize(self.market_id, [key])
        self.assertNotEqual(first, second)
        self.assertEqual(self.store.snapshots()[0]["factor_snapshot_id"], second)
        self.assertEqual(
            self.store.panel(first, key, self.market_id).at[day, symbol], original.at[day, symbol]
        )
        self.assertTrue(pd.isna(self.store.panel(second, key, self.market_id).at[day, symbol]))

    def test_failed_mixed_refresh_preserves_published_results(self) -> None:
        first = self.store.materialize(self.market_id, ["qlib.kmid"])
        before = self.store.panel(first, "qlib.kmid", self.market_id)
        with patch(
            "StockResearch.factors.remote_values", side_effect=ValueError("upstream disconnected")
        ):
            with self.assertRaisesRegex(ValueError, "upstream"):
                self.store.materialize(self.market_id, ["qlib.kmid", "baostock.turn"])
        pd.testing.assert_frame_equal(before, self.store.panel(first, "qlib.kmid", self.market_id))
        self.assertEqual(len(self.store.snapshots()), 1)
