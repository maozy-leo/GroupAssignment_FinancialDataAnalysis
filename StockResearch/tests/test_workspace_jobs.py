"""Exercise durable job ownership, deduplication and terminal states without remote providers."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from StockResearch.datahub import DataHub
from StockResearch.market import CHINA
from StockResearch.workspace.jobs import WorkspaceJobs


class WorkspaceJobTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.jobs = WorkspaceJobs(self.directory)

    def test_concurrent_equivalent_requests_share_one_worker(self) -> None:
        ready = Barrier(3)

        def submit(payload: dict) -> dict:
            ready.wait(timeout=4)
            return self.jobs.submit("sync_market_day", payload)

        owner = SimpleNamespace(pid=os.getpid())
        with (
            patch("StockResearch.workspace.jobs.subprocess.Popen", return_value=owner) as spawn,
            ThreadPoolExecutor(max_workers=2) as workers,
        ):
            left = workers.submit(submit, {"as_of": "2025-02-18", "include_sectors": True})
            right = workers.submit(submit, {"include_sectors": True, "as_of": "2025-02-18"})
            ready.wait(timeout=4)
            first, second = left.result(timeout=4), right.result(timeout=4)
            self.assertEqual(first["id"], second["id"])
            self.assertEqual(first["status"], "running")
            spawn.assert_called_once()

            with patch.object(DataHub, "sync_latest", return_value={"observed": 2}) as read:
                self.jobs.execute(first["id"])
                self.jobs.execute(first["id"])
            read.assert_called_once_with(as_of="2025-02-18", include_sectors=True)
            new = self.jobs.submit(
                "sync_market_day", {"as_of": "2025-02-18", "include_sectors": True}
            )

        reopened = WorkspaceJobs(self.directory)
        finished = reopened.get(first["id"])
        self.assertEqual(finished["status"], "completed")
        self.assertEqual(finished["result"], {"observed": 2})
        self.assertIsNotNone(finished["finished_at"])
        self.assertIsNone(finished["error"])
        self.assertNotEqual(new["id"], finished["id"])
        self.assertEqual(reopened.latest("sync_market_day")["id"], new["id"])

    def test_only_owner_executes_and_dead_owner_can_be_retried(self) -> None:
        owner = SimpleNamespace(pid=os.getpid() + 1)
        with (
            patch("StockResearch.workspace.jobs.subprocess.Popen", return_value=owner),
            patch.object(WorkspaceJobs, "_alive", return_value=True),
        ):
            queued = self.jobs.submit("sync_market_day", {})
            with patch.object(DataHub, "sync_latest") as network:
                self.jobs.execute(queued["id"])
            network.assert_not_called()
            self.assertEqual(self.jobs.get(queued["id"])["status"], "running")

        with patch.object(WorkspaceJobs, "_alive", return_value=False):
            stopped = self.jobs.get(queued["id"])
        self.assertEqual(stopped["status"], "failed")
        self.assertIn("后台进程已退出", stopped["error"])
        self.assertIsNone(stopped["result"])
        self.assertIsNotNone(stopped["finished_at"])
        with patch(
            "StockResearch.workspace.jobs.subprocess.Popen",
            return_value=SimpleNamespace(pid=os.getpid()),
        ):
            retry = self.jobs.submit("sync_market_day", {})
        self.assertNotEqual(stopped["id"], retry["id"])

    def test_bad_payload_and_failed_launch_do_not_leave_running_jobs(self) -> None:
        with self.assertRaises(ValueError):
            self.jobs.submit("unknown", {})
        with patch(
            "StockResearch.workspace.jobs.subprocess.Popen", side_effect=OSError("launch failed")
        ):
            with self.assertRaisesRegex(OSError, "launch failed"):
                self.jobs.submit("sync_market_day", {})
        self.assertIsNone(self.jobs.latest("sync_market_day"))
        with self.assertRaisesRegex(ValueError, "找不到"):
            self.jobs.get("absent")

    def _wait_for_terminal_state(self, identifier: str) -> dict:
        deadline = monotonic() + 20
        while monotonic() < deadline:
            state = self.jobs.get(identifier)
            if state["status"] != "running":
                return state
            sleep(0.05)
        self.fail("An isolated local worker did not record its terminal state.")

    def _run_child(self, payload: dict) -> dict:
        """Run and reap a real local child so test teardown leaves no worker handles."""
        popen = subprocess.Popen

        def launch(*args: object, **kwargs: object) -> subprocess.Popen:
            child = popen(*args, **kwargs)
            self.addCleanup(child.wait, timeout=20)
            return child

        with patch("StockResearch.workspace.jobs.subprocess.Popen", side_effect=launch):
            initial = self.jobs.submit("sync_market_day", payload)
        return self._wait_for_terminal_state(initial["id"])

    def test_current_price_publication_survives_secondary_capital_failure(self) -> None:
        owner = SimpleNamespace(pid=os.getpid())
        published = {"date": "2026-12-02", "observed": 5224, "sync_state": "published"}
        with (
            patch("StockResearch.workspace.jobs.subprocess.Popen", return_value=owner),
            patch.object(DataHub, "sync_latest", return_value=published),
            patch(
                "StockResearch.equity_data.sync_latest",
                side_effect=ValueError("upstream unavailable"),
            ) as capital,
        ):
            job = self.jobs.submit("sync_market_day", {})
            self.jobs.execute(job["id"])
        state = self.jobs.get(job["id"])
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["result"]["observed"], 5224)
        self.assertEqual(state["result"]["equity_capital"]["state"], "failed")
        capital.assert_called_once_with(self.directory.resolve(), "2026-12-02")

    def test_real_child_persists_provider_validation_failure_without_network(self) -> None:
        future = (date.today() + timedelta(days=5)).isoformat()
        failed = self._run_child({"as_of": future})
        self.assertEqual(failed["status"], "failed")
        self.assertIn("as_of", failed["error"])
        self.assertIsNone(failed["result"])
        self.assertIsNotNone(failed["finished_at"])

    def test_real_child_reopens_an_already_published_close_without_network(self) -> None:
        fixture_path = Path(__file__).parent / "fixtures" / "baostock_daily_20261202.json"
        packet = json.loads(fixture_path.read_text())
        day = packet["date"]
        now = datetime.now(CHINA)
        if now < datetime.combine(date.fromisoformat(day), time(15), CHINA):
            self.skipTest("真实收盘样本日期尚未过去。")
        hub = DataHub(self.directory)
        hub.side.save_calendar(packet)
        hub.side.save_day(packet)
        result = self._run_child({"as_of": day, "include_sectors": False})
        self.assertEqual(result["status"], "completed", result["error"])
        self.assertEqual(result["result"]["sync_state"], "already_published")
        self.assertEqual(result["result"]["observed"], 3)
