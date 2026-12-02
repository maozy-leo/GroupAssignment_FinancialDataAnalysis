"""Exercise supervisor handoffs and bounded recovery without contacting a data provider."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

from StockResearch.provider_session import ProviderError
from StockResearch.warehouse import MarketWarehouse
from StockResearch.warehouse_backfill import BackfillBusy, run_backfill


class BackfillTests(unittest.TestCase):
    """Check lock loss, failed data and stale provider journal entries against a real DuckDB."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.warehouse = MarketWarehouse(self.directory)
        self.codes = ["600036.SH", "600519.SH"]
        day = "2024-03-11"
        spec = {
            "listings": [
                {"symbol": code, "first_session": day, "last_session": day, "expected_rows": 1}
                for code in self.codes
            ],
            "sessions": [day],
            "start": day,
            "end": day,
            "expected_rows": len(self.codes),
        }
        payload = json.dumps(
            spec,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        spec["content_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
        (self.directory / "universe.json").write_text(json.dumps(spec), encoding="utf-8")
        self.warehouse.initialize(
            self.codes,
            day,
            day,
            universe=spec,
        )

    def _stop(self, message: str, timestamp: str) -> None:
        with self.warehouse._connection(write=True) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS download_stops(stopped_at TIMESTAMPTZ, message VARCHAR)"
            )
            db.execute("INSERT INTO download_stops VALUES(?,?)", [timestamp, message])

    def _claim_complete(self, lineage: dict | None = None) -> None:
        with self.warehouse._connection(write=True) as db:
            db.execute(
                "UPDATE jobs SET status='complete',updated_at=current_timestamp,listing=?,bar_count=1 "
                "WHERE symbol=?",
                [json.dumps(lineage or {}), self.codes[0]],
            )

    def test_wait_for_another_process_then_verify_physical_tables(self) -> None:
        """A dead downloader releases its lease; an optimistic job ledger cannot pass the audit."""
        waiter = Event()
        with self.warehouse._connection(write=True) as db:
            db.execute("UPDATE jobs SET status='complete',bar_count=1")
        command = [
            sys.executable,
            "-c",
            "import fcntl,sys; s=open(sys.argv[1],'ab'); fcntl.flock(s,fcntl.LOCK_EX); "
            "print('ready',flush=True); sys.stdin.readline()",
            str(self.directory / "sync.lock"),
        ]
        with subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as child:
            self.assertEqual(child.stdout.readline().strip(), "ready")
            with patch(
                "StockResearch.warehouse_backfill._log", side_effect=lambda msg: waiter.set()
            ):
                with patch.object(MarketWarehouse, "sync") as sync, ThreadPoolExecutor(1) as pool:
                    result = pool.submit(run_backfill, self.directory)
                    try:
                        self.assertTrue(waiter.wait(3))
                        with self.assertRaises(BackfillBusy):
                            run_backfill(self.directory)
                        self.assertFalse((self.directory / "audit.json").exists())
                    finally:
                        child.kill()
                        child.wait()
                    report = result.result(timeout=5)
                    sync.assert_not_called()
        self.assertFalse(report["verified"])
        self.assertEqual(report["bar_rows"], 0)
        self.assertEqual(json.loads((self.directory / "audit.json").read_text()), report)

    def test_refusal_is_not_cleared_by_a_verified_local_import(self) -> None:
        self._stop("BaoStock 10001011 用户黑名单", "2024-03-12")
        self._claim_complete({"snapshot_source": {"market_snapshot_id": "local"}})
        with patch.object(MarketWarehouse, "sync") as sync:
            report = run_backfill(self.directory)
            sync.assert_not_called()
        self.assertIn("10001011", report["backfill"]["reason"])
        self.assertFalse(report["verified"])

    def test_later_provider_commit_supersedes_old_stop(self) -> None:
        self._stop("BaoStock 10001006 用户权限不足", "2024-03-12")
        self._claim_complete()
        final_status = {"pending": 0, "failed": 0}
        with patch.object(MarketWarehouse, "sync", return_value=final_status) as sync:
            with patch(
                "StockResearch.warehouse_backfill.audit_warehouse", return_value={"verified": True}
            ):
                report = run_backfill(self.directory)
                sync.assert_called_once_with(batch_size=8, workers=1)
        self.assertTrue(report["verified"])

    def test_external_and_own_transient_errors_share_a_bounded_retry_budget(self) -> None:
        self._stop("网络超时", "2024-03-12")
        attempts = 0

        def fail(**kwargs: object) -> dict:
            nonlocal attempts
            attempts += 1
            self._stop("连续网络连接失败", f"2024-03-{12 + attempts}")
            raise ProviderError("连续网络连接失败")

        with patch.object(MarketWarehouse, "sync", side_effect=fail) as sync:
            with patch("StockResearch.warehouse_backfill.time.sleep") as sleep:
                report = run_backfill(
                    self.directory,
                    batch_size=4,
                    max_retries=2,
                    retry_delay=5,
                )
        self.assertFalse(report["verified"])
        self.assertEqual(sync.call_count, 2)
        self.assertEqual([args.args[0] for args in sleep.call_args_list], [5, 10])

    def test_repeated_bad_rows_stop_without_exhausting_network_retries(self) -> None:
        def fail(**kwargs: object) -> dict:
            with self.warehouse._connection(write=True) as db:
                db.execute("UPDATE jobs SET status='failed',error='实际日期与上市范围不匹配'")
            return self.warehouse.status()

        with patch.object(MarketWarehouse, "sync", side_effect=fail) as sync:
            report = run_backfill(self.directory, max_retries=5, retry_delay=0)
        self.assertEqual(sync.call_count, 2)
        self.assertIn("连续两次", report["backfill"]["reason"])
        self.assertEqual(len(report["backfill"]["status"]["errors"]), 2)
        self.assertFalse(report["verified"])
