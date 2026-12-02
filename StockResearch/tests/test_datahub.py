"""Test dated ingestion, market coverage and research exports against actual source rows."""

from __future__ import annotations

import copy
import fcntl
import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from StockResearch.datahub import DataHub, LocalCoverageError
from StockResearch.datahub.provider import fetch_provider
from StockResearch.market import StockMarket
from StockResearch.provider_session import ProviderError
from StockResearch.warehouse import MarketWarehouse


FIXTURE = Path(__file__).parent / "fixtures" / "baostock_daily_20261202.json"
DAY = "2026-12-02"


class DataHubTests(unittest.TestCase):
    """Real three-stock slice from BaoStock's Dec 2 whole-market close."""

    def setUp(self) -> None:
        self.packet = json.loads(FIXTURE.read_text())
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.hub = DataHub(self.root)

    def load_day(self) -> None:
        self.hub.side.save_calendar(self.packet)
        self.hub.side.save_day(self.packet)
        self.hub.side.save_sectors(self.packet, DAY)

    def test_atomic_missing_duplicate_and_revision(self) -> None:
        invalid = copy.deepcopy(self.packet)
        invalid["raw"]["rows"].pop()
        with self.assertRaisesRegex(ValueError, "日线与沪深"):
            self.hub.side.save_day(invalid)
        self.assertFalse(self.hub.available_dates())
        self.load_day()
        self.load_day()
        self.assertEqual(self.hub.status()["increment_bars"], 3)
        changed = copy.deepcopy(self.packet)
        row = changed["raw"]["rows"][0]
        row[changed["raw"]["columns"].index("volume")] = "100"
        with self.assertRaisesRegex(ValueError, "供应商修订"):
            self.hub.side.save_day(changed)
        duplicate = copy.deepcopy(self.packet)
        duplicate["raw"]["rows"].append(duplicate["raw"]["rows"][0])
        with self.assertRaisesRegex(ValueError, "重复"):
            self.hub.side.save_day(duplicate)

    def test_asof_members_factors_and_immutable_export(self) -> None:
        self.load_day()
        self.assertTrue(self.hub.sectors("2026-12-01").empty)
        self.assertEqual(self.hub.sector_history("2026-12-01", DAY).as_of.min(), pd.Timestamp(DAY))
        bars = self.hub.bars(None, DAY, DAY)
        self.assertEqual(len(bars), 3)
        self.assertEqual(bars.set_index("symbol").loc["600180.SH", "volume"], 0)
        self.assertFalse(bars.set_index("symbol").loc["600180.SH", "tradable"])
        coverage = self.hub.factor_coverage(DAY)
        self.assertEqual(coverage["factors"]["baostock.pe_ttm"], {"valid": 2, "missing": 1})
        self.assertEqual(coverage["factors"]["ta.rsi14"]["valid"], 0)
        self.assertTrue(self.hub.day(DAY)["complete"])
        market = StockMarket(self.root / "prices.duckdb")
        sid = self.hub.publish_subset(
            market,
            ["600000.SH", "600180.SH"],
            DAY,
            DAY,
        )
        values, source = self.hub.research_factors(sid, ["baostock.pe_ttm"], market.describe(sid))
        self.assertEqual(len(values), 2)
        self.assertIn(DAY, source["daily_cross_sections"])
        self.assertAlmostEqual(values.iloc[0, 0], 6.600693)
        self.assertTrue(pd.isna(values.iloc[1, 0]))
        with self.assertRaises(LocalCoverageError):
            self.hub.publish_subset(
                market,
                ["600000.SH"],
                "2026-12-01",
                DAY,
            )

    def test_unpublished_retry_and_no_network_on_duplicate(self) -> None:
        blank = copy.deepcopy(self.packet)
        blank["raw"]["rows"] = []
        with patch("StockResearch.datahub.hub.fetch_provider", side_effect=[self.packet, blank]):
            self.assertEqual(self.hub.sync_latest(DAY)["sync_state"], "awaiting_publication")
        self.assertFalse(self.hub.side.dates())
        with patch(
            "StockResearch.datahub.hub.fetch_provider", side_effect=[self.packet, self.packet]
        ):
            self.assertTrue(self.hub.sync_latest(DAY)["complete"])
        with patch("StockResearch.datahub.hub.fetch_provider") as remote:
            self.assertEqual(self.hub.sync_latest(DAY)["sync_state"], "already_published")
            remote.assert_not_called()
        bad = copy.deepcopy(self.packet)
        bad["sectors"]["rows"][0][0] = "2026-12-03"
        with self.assertRaisesRegex(ValueError, "晚于"):
            self.hub.side.save_sectors(bad, DAY)

    def test_real_ex_date_continuation_empty_anchor_and_cache(self) -> None:
        source = json.loads(FIXTURE.with_name("baostock_002653_event_window.json").read_text())
        source["sessions"] = source["sessions"][:-1]
        source["bars"] = source["bars"][:-1]
        start, previous = source["sessions"]
        code = "002653.SZ"
        spec = {
            **source["listings"][0],
            "first_session": start,
            "last_session": previous,
            "expected_rows": 2,
        }
        warehouse = MarketWarehouse(self.root / "warehouse")
        warehouse.initialize(
            [code],
            start,
            previous,
            {"start": start, "end": previous, "sessions": source["sessions"], "listings": [spec]},
        )
        with patch("StockResearch.warehouse.fetch_baostock", return_value=source):
            warehouse.sync()
        self.hub = DataHub(self.root)
        self.load_day()
        self.assertEqual(len(self.hub.bars(["600000.SH"], start, DAY)), 1)
        bars = self.hub.bars([code, "600000.SH"], start, DAY)
        self.assertEqual(len(bars), 4)
        stock = bars[bars.symbol.eq(code)]
        event_return = stock.adj_close.iloc[-1] / stock.adj_close.iloc[-2] - 1
        self.assertAlmostEqual(event_return, 59.11 / 59.73 - 1)
        first = self.hub.factors(
            [code],
            DAY,
            DAY,
            ["qlib.ma5"],
        )
        expected = stock.adj_close.mean() / stock.adj_close.iloc[-1]
        self.assertAlmostEqual(first["qlib.ma5"].iat[0], expected)
        with patch("StockResearch.datahub.derived.compute_daily_factors") as calculate:
            second = self.hub.factors(
                [code],
                DAY,
                DAY,
                ["qlib.ma5", "ta.rsi14"],
            )
            calculate.assert_not_called()
        self.assertAlmostEqual(second["qlib.ma5"].iat[0], expected)
        self.assertTrue(pd.isna(second["ta.rsi14"].iat[0]))

    def test_monthly_archive_reuses_real_observation_and_detects_content_change(self) -> None:
        self.load_day()
        with patch("StockResearch.datahub.hub.fetch_provider") as network:
            audit = self.hub.sync_sector_history(DAY, DAY)
            network.assert_not_called()
        self.assertTrue(audit["complete"])
        self.assertEqual(audit["required"], 1)
        self.assertEqual(audit["vintages"][0]["source_date_max"], "2026-11-30")
        self.assertEqual(self.hub.status()["sector_history"]["state"], "complete")
        with self.hub.side.connection(write=True) as db:
            db.execute("UPDATE industries SET industry='damaged value' WHERE symbol='600000.SH'")
        with self.assertRaisesRegex(ValueError, "内容指纹"):
            self.hub.sync_sector_history(DAY, DAY)
        failed = json.loads((self.hub.side.directory / "sector-audit.json").read_text())
        self.assertEqual(failed["invalid"], [DAY])

    def test_transient_network_backoff_releases_slot_but_access_denial_stops(self) -> None:
        slot = self.root / "provider.lock"
        self.enterContext(patch("StockResearch.provider_session._LOCK_PATH", slot))
        request = {"operation": "sectors", "as_of": DAY}
        transient = CompletedProcess(
            [],
            1,
            "",
            "BaoStock 10002007: 网络接收错误",
        )
        success = CompletedProcess(
            [],
            0,
            '{"published":true}',
            "",
        )

        def verify_free_slot(seconds: int) -> None:
            self.assertEqual(seconds, 15)
            with slot.open("ab") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        with (
            patch(
                "StockResearch.datahub.provider.subprocess.run", side_effect=[transient, success]
            ) as run,
            patch("StockResearch.datahub.provider.sleep", side_effect=verify_free_slot),
        ):
            self.assertTrue(fetch_provider(request)["published"])
            self.assertEqual(run.call_count, 2)
        denied = CompletedProcess(
            [],
            1,
            "",
            "BaoStock 10001011: 黑名单（网络接收错误）",
        )
        with (
            patch("StockResearch.datahub.provider.subprocess.run", return_value=denied) as run,
            patch("StockResearch.datahub.provider.sleep") as pause,
            self.assertRaises(ProviderError),
        ):
            fetch_provider(request)
        self.assertEqual(run.call_count, 1)
        pause.assert_not_called()
