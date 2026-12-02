"""Check warehouse verification independently of the ingestion ledger."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from StockResearch.factor_library import FactorLibrary
from StockResearch.factor_library.warehouse_sync import publish_audited_history
from StockResearch.factors import FactorStore
from StockResearch.market import DEFAULT_DB, StockMarket
from StockResearch.warehouse import FACTOR_KEYS, MarketWarehouse
from StockResearch.warehouse_access import _manifest, audit_warehouse


class WarehouseAuditTests(unittest.TestCase):
    """Verify absent data, equal row counts with wrong keys, and real complete observations."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / "warehouse"
        self.warehouse = MarketWarehouse(self.directory)
        self.code = "600036.SH"
        self.days = ["2024-03-11", "2024-03-12"]
        listing = {
            "symbol": self.code,
            "first_session": self.days[0],
            "last_session": self.days[-1],
            "expected_rows": 2,
        }
        self.spec = {
            "start": self.days[0],
            "end": self.days[-1],
            "sessions": self.days,
            "listings": [listing],
            "expected_rows": 2,
        }
        fingerprint = json.dumps(
            self.spec,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self.spec["content_sha256"] = hashlib.sha256(fingerprint.encode()).hexdigest()
        self.warehouse.initialize(
            [self.code],
            self.days[0],
            self.days[-1],
            universe=self.spec,
        )

    def test_manifest_tamper_detection(self) -> None:
        path = self.directory / "universe.json"
        path.write_text(json.dumps(self.spec), encoding="utf-8")
        self.assertEqual(_manifest(path), self.spec)
        path.write_text(json.dumps({**self.spec, "expected_rows": 1}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "指纹"):
            _manifest(path)

    def test_zero_rows_are_pending(self) -> None:
        report = audit_warehouse(self.warehouse, self.spec, per_symbol=True)
        self.assertFalse(report["verified"])
        self.assertEqual(report["per_symbol"][0]["status"], "pending")
        self.assertEqual((report["bar_rows"], report["factor_rows"]), (0, 0))
        (self.directory / "universe.json").write_text(json.dumps(self.spec), encoding="utf-8")
        library = FactorLibrary(self.directory.parent)
        with self.assertRaisesRegex(ValueError, "0/1"):
            publish_audited_history(library)
        self.assertFalse(library.revisions("qlib.roc20"))

    def test_equal_totals_do_not_hide_wrong_keys(self) -> None:
        with self.warehouse._connection(write=True) as writer:
            writer.executemany(
                "INSERT INTO bars(date,symbol) VALUES (?,?)",
                [(day, self.code) for day in self.days],
            )
            writer.executemany(
                "INSERT INTO daily_factors(date,symbol) VALUES (?,?)",
                [(self.days[0], self.code)] * 2,
            )
            writer.execute("UPDATE jobs SET status='complete',bar_count=2")
            writer.execute("UPDATE daily_factors SET \"qlib.ma20\" = 'infinity'::DOUBLE")
        report = audit_warehouse(self.warehouse, self.spec)
        self.assertEqual(report["bar_rows"], report["factor_rows"])
        self.assertEqual(report["duplicate_factor_keys"], 1)
        self.assertEqual(report["unpaired_keys"], 1)
        self.assertEqual(report["factors"]["qlib.ma20"]["nonfinite"], 2)
        self.assertEqual(report["factors"]["qlib.roc10"]["null"], 2)
        self.assertFalse(report["verified"])

    def test_completed_real_rows(self) -> None:
        """Read actual published local observations if an existing research snapshot is available."""
        factor_path = DEFAULT_DB.with_name("factors.duckdb")
        if not DEFAULT_DB.is_file() or not factor_path.is_file():
            self.skipTest("需要本地真实行情及因子以验证完整数据通过审计。")
        market = StockMarket(DEFAULT_DB)
        with FactorStore(market, factor_path)._connection() as source:
            snapshot = source.execute(
                "SELECT metadata FROM factor_snapshots "
                "WHERE json_array_length(metadata, '$.factor_keys') = ? "
                "AND json_contains(metadata->'symbols', to_json(?::VARCHAR)) "
                "AND (metadata->>'start') <= ? AND (metadata->>'end') >= ? LIMIT 1",
                [len(FACTOR_KEYS), self.code, *self.days],
            ).fetchone()
            if not snapshot:
                self.skipTest("需要含两指定交易日与全部因子的真实快照。")
            metadata = json.loads(snapshot[0])
            long_values = source.execute(
                "SELECT date,symbol,factor_key,value FROM factor_observations "
                "WHERE factor_snapshot_id = ? AND symbol = ? AND date BETWEEN ? AND ?",
                [metadata["factor_snapshot_id"], self.code, *self.days],
            ).df()
        factors = long_values.pivot(index=["date", "symbol"], columns="factor_key", values="value")
        with market._connection() as source:
            bars = source.execute(
                "SELECT * EXCLUDE(snapshot_id) FROM bars "
                "WHERE snapshot_id = ? AND symbol = ? AND date BETWEEN ? AND ?",
                [metadata["market_snapshot_id"], self.code, *self.days],
            ).df()
        with self.warehouse._connection(write=True) as writer:
            writer.register("real_bars", bars)
            writer.register("real_values", factors.reset_index())
            writer.execute("INSERT INTO bars BY NAME SELECT * FROM real_bars")
            writer.execute("INSERT INTO daily_factors BY NAME SELECT * FROM real_values")
            writer.execute("UPDATE jobs SET status='complete',bar_count=2")
        report = audit_warehouse(self.warehouse, self.spec, per_symbol=True)
        self.assertTrue(report["verified"], report)
        self.assertTrue(report["per_symbol"][0]["verified"])
        self.assertEqual(report["factor_cells"], 2 * len(FACTOR_KEYS))
        with self.warehouse._connection(write=True) as writer:
            writer.execute("UPDATE jobs SET source_sha256=?", [metadata["factor_snapshot_id"]])
        (self.directory / "universe.json").write_text(json.dumps(self.spec), encoding="utf-8")
        library = FactorLibrary(self.directory.parent)
        releases = publish_audited_history(library)
        self.assertEqual({item["factor_key"] for item in releases}, set(FACTOR_KEYS))
        self.assertTrue(all(item["rows"] == 2 for item in releases))
        self.assertEqual(library.query("baostock.pb_mrq").shape[0], 2)
