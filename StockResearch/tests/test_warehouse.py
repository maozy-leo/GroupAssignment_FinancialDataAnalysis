"""Verify resumable full-history storage and research export using observed A-share rows."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

from StockResearch.factor_sources import NATIVE_FIELDS
from StockResearch.factors import FactorStore
from StockResearch.market import DEFAULT_DB, StockMarket
from StockResearch.provider_session import ProviderError
from StockResearch.warehouse import FACTOR_KEYS, MarketWarehouse


class WarehouseTests(unittest.TestCase):
    """Download transactions, bounded reads and exact historic effective periods."""

    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.warehouse = MarketWarehouse(self.root / "warehouse")

    def test_input_scope_and_network_failure(self) -> None:
        symbols = ["600036.SH", "600519.SH"]
        w = self.warehouse
        status = w.initialize(symbols, "2024-01-02", "2024-01-31")
        self.assertEqual(status["pending"], 2)
        with patch(
            "StockResearch.warehouse._download", side_effect=ProviderError("missing observations")
        ):
            status = w.sync(workers=1, batch_size=2)
        self.assertEqual(status["failed"], 2)
        self.assertEqual(status["bars"], 0)
        with self.assertRaisesRegex(ValueError, "尚未"):
            w.read(symbols, status["start"], status["end"])
        with self.assertRaisesRegex(ValueError, "固定"):
            w.initialize(symbols, "2020-01-01", "2024-01-31")
        with patch(
            "StockResearch.warehouse._download",
            side_effect=ProviderError("10001011 access blocked"),
        ) as download:
            with self.assertRaises(ProviderError):
                w.sync()
        self.assertEqual(download.call_count, 1)
        self.assertIn("10001011", w.status()["last_provider_stop"]["message"])

    def test_import_verified_prices_and_all_factor_cells(self) -> None:
        universe_path = DEFAULT_DB.parent / "warehouse" / "universe.json"
        if not universe_path.exists() or not DEFAULT_DB.exists():
            self.skipTest("需要本机已登记的真实历史清单与八股版本。")
        market = StockMarket(DEFAULT_DB)
        store = FactorStore(market)
        market_id = "bs_a2b80c94203fd8a4f3f535e7"
        factor_id = "fac_c56dca2ee1aadc606e1db945"
        if factor_id not in {manifest["factor_snapshot_id"] for manifest in store.snapshots()}:
            self.skipTest("本地没有八股的完整因子版本。")
        universe = json.loads(universe_path.read_text())
        manifest = market.describe(market_id)
        w = self.warehouse
        w.initialize(
            manifest["symbols"],
            universe["start"],
            universe["end"],
            universe=universe,
        )
        first = w.import_verified_snapshot(
            market,
            store,
            market_id,
            factor_id,
        )
        self.assertEqual(first["imported"], manifest["symbols"])
        self.assertEqual(first["bars"], manifest["row_count"])
        self.assertEqual(first["factor_columns"], 24)
        repeat = w.import_verified_snapshot(
            market,
            store,
            market_id,
            factor_id,
        )
        self.assertEqual(repeat["bars"], 0)
        self.assertEqual(repeat["already_complete"], manifest["symbols"])
        with w._connection() as db:
            record = db.execute("SELECT listing FROM jobs LIMIT 1").fetchone()[0]
            self.assertEqual(json.loads(record)["snapshot_source"]["factor_snapshot_id"], factor_id)
            counts = db.execute(
                "SELECT (SELECT count(*) FROM bars), (SELECT count(*) FROM daily_factors)"
            ).fetchone()
        self.assertEqual(counts, (first["bars"], first["bars"]))
        tampered = store.describe(factor_id) | {"availability": "changed"}
        with (
            patch.object(store, "describe", return_value=tampered),
            self.assertRaisesRegex(ValueError, "SHA-256"),
        ):
            w.import_verified_snapshot(
                market,
                store,
                market_id,
                factor_id,
            )

    def test_atomic_batches_resume_and_subset_export(self) -> None:
        if not DEFAULT_DB.exists() or not DEFAULT_DB.with_name("factors.duckdb").exists():
            self.skipTest("需本地实际股票行情和日频估值快照。")
        market = StockMarket(DEFAULT_DB)
        store = FactorStore(market)
        codes = ["000333.SZ", "600036.SH"]
        source_keys = [f"baostock.{name}" for name in NATIVE_FIELDS]
        eligible = [
            item
            for item in store.snapshots()
            if set(source_keys) <= set(item["factor_keys"])
            and set(codes) <= set(market.describe(item["market_snapshot_id"])["symbols"])
            and item["start"] <= "2024-01-02"
            and item["end"] >= "2024-04-30"
        ]
        if not eligible:
            self.skipTest("需要 2024-01 至 04 包含两股的五项真实估值字段。")
        snapshot = eligible[0]
        market_id = snapshot["market_snapshot_id"]
        raw = market.bars(market_id)
        raw = (
            raw.loc[raw.symbol.isin(codes) & raw.date.between("2024-01-02", "2024-04-30")]
            .copy()
            .set_index(["date", "symbol"])
        )
        for key in source_keys:
            panel = store.panel(snapshot["factor_snapshot_id"], key, market_id)
            raw[key] = panel.rename_axis(columns="symbol").stack()
        raw = raw.reset_index()
        raw["date"] = raw["date"].dt.strftime("%Y-%m-%d")
        days = sorted(set(raw.date))
        listings = [
            {
                "symbol": row["symbol"],
                "name": row["name"],
                "ipo_date": row["ipo_date"],
                "delist_date": "",
                "listing_status": "1",
                "first_session": days[0],
                "last_session": days[-1],
                "expected_rows": len(days),
            }
            for row in market.describe(market_id)["coverage"]
            if row["symbol"] in codes
        ]
        manifest = {"start": days[0], "end": days[-1], "listings": listings, "sessions": days}
        blocked = {codes[-1]}

        def fetch(module: str, request: dict, timeout: float) -> dict:
            self.assertEqual(request["adjustment_method"], "events")
            requested = set(request["symbols"])
            if requested & blocked:
                raise ProviderError("single-symbol unavailable")
            return {
                "bars": raw.loc[raw.symbol.isin(requested)].to_dict("records"),
                "listings": [
                    {
                        k: v
                        for k, v in row.items()
                        if k not in {"first_session", "last_session", "expected_rows"}
                    }
                    for row in listings
                    if row["symbol"] in requested
                ],
                "sessions": days,
                "sdk_version": "verified-test-input",
            }

        w = self.warehouse
        w.initialize(
            codes,
            days[0],
            days[-1],
            universe=manifest,
        )
        with patch("StockResearch.warehouse.fetch_baostock", side_effect=fetch):
            status = w.sync(batch_size=2, workers=1)
            self.assertEqual((status["complete"], status["failed"]), (1, 1))
            blocked.clear()
            w = MarketWarehouse(w.directory)
            self.assertEqual(w.sync()["bars"], 2 * len(days))
        with patch("StockResearch.warehouse._download") as download:
            self.assertEqual(w.sync()["complete"], 2)
            download.assert_not_called()
        factors = w.read(
            codes,
            days[0],
            days[-1],
            "daily_factors",
        )
        self.assertEqual(factors.shape, (2 * len(days), 2 + len(FACTOR_KEYS)))
        self.assertFalse(factors.duplicated(["symbol", "date"]).any())
        target = StockMarket(self.root / "research.duckdb")
        sid = w.publish_subset(
            target,
            codes,
            days[0],
            days[-1],
        )
        self.assertEqual(target.describe(sid)["row_count"], 2 * len(days))
        self.assertEqual(
            w.publish_subset(
                target,
                codes,
                days[0],
                days[-1],
            ),
            sid,
        )
