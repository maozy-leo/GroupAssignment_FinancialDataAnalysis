"""Verify that an expired provider session is reconnected once without publishing partial data."""

import json
import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from StockResearch.market import MarketError, StockMarket
from StockResearch import provider_session
from StockResearch.provider_session import ProviderError, fetch_baostock


def failed(reason: str) -> CompletedProcess[str]:
    """Represent a worker that received an explicit BaoStock failure from its SDK."""
    return CompletedProcess(
        args=[],
        returncode=1,
        stdout="partial",
        stderr=reason,
    )


class ProviderSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = self.enterContext(TemporaryDirectory())
        self.lock_path = Path(directory) / "provider.lock"
        self.enterContext(patch.object(provider_session, "_LOCK_PATH", self.lock_path))

    def test_queue_wait_does_not_use_network_budget(self) -> None:
        script = (
            "from pathlib import Path; import sys; "
            "from StockResearch import provider_session as session; "
            "session._LOCK_PATH=Path(sys.argv[1]); "
            "guard=session.provider_session_lock(); guard.__enter__(); "
            "print('locked',flush=True); input(); guard.__exit__(None,None,None)"
        )
        holder = subprocess.Popen(
            [sys.executable, "-c", script, str(self.lock_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        with holder, ThreadPoolExecutor(max_workers=1) as worker:
            self.assertEqual(holder.stdout.readline().strip(), "locked")
            invoked = Event()

            def complete(*args: object, **kwargs: object) -> CompletedProcess:
                invoked.set()
                return CompletedProcess([], 0, stdout="{}")

            with patch.object(provider_session.subprocess, "run", side_effect=complete):
                pending = worker.submit(
                    fetch_baostock,
                    "baostock_feed",
                    {},
                    0.05,
                )
                try:
                    self.assertFalse(invoked.wait(timeout=0.15))
                finally:
                    holder.communicate("\n", timeout=5)
                self.assertEqual(pending.result(timeout=2), {})

    def test_worker_reuses_parent_lock_without_deadlock(self) -> None:
        script = (
            "from pathlib import Path; import sys; "
            "from StockResearch import provider_session as session; "
            "session._LOCK_PATH=Path(sys.argv[1]); "
            "guard=session.provider_session_lock(); "
            "print(guard.__enter__()); guard.__exit__(None,None,None)"
        )
        with provider_session.provider_session_lock() as descriptor:
            result = subprocess.run(
                [sys.executable, "-c", script, str(self.lock_path)],
                pass_fds=(descriptor,),
                env={**os.environ, provider_session._LOCK_FD_ENV: str(descriptor)},
                check=True,
                timeout=5,
                capture_output=True,
                text=True,
            )
            self.assertEqual(int(result.stdout), descriptor)

    def test_reconnect_restarts_whole_request_for_each_worker(self) -> None:
        request = {"symbols": ["600036.SH"], "start": "2025-01-02", "end": "2025-03-31"}
        success = CompletedProcess(args=[], returncode=0, stdout=json.dumps({"rows": []}))
        for module in ("baostock_feed", "factor_feed"):
            with (
                self.subTest(module=module),
                patch("StockResearch.provider_session.subprocess.run") as runner,
            ):
                runner.side_effect = [failed("FeedError: BaoStock 10001001: 用户未登录"), success]
                self.assertEqual(fetch_baostock(module, request, 80), {"rows": []})
                first, retry = runner.call_args_list
                self.assertEqual(first.args[0], retry.args[0])
                self.assertEqual(first.args[0][-1], f"StockResearch.{module}")
                self.assertEqual(first.kwargs["input"], retry.kwargs["input"])
                self.assertLessEqual(retry.kwargs["timeout"], first.kwargs["timeout"])

    def test_repeated_session_expiry_and_permanent_failures_do_not_loop(self) -> None:
        for error, attempts in (
            ("会话已失效", 2),
            ("10000001 日期参数格式错误", 1),
            ("用户密码错误", 1),
            ("10001011 黑名单用户", 1),
            ("10001005 登录数达到上限，用户未登录", 1),
        ):
            with (
                self.subTest(error=error),
                patch("StockResearch.provider_session.subprocess.run") as runner,
            ):
                runner.return_value = failed(error)
                with self.assertRaisesRegex(ProviderError, error):
                    fetch_baostock("factor_feed", {}, 5)
                self.assertEqual(runner.call_count, attempts)

    def test_exhausted_reconnect_does_not_publish_market(self) -> None:
        with TemporaryDirectory() as root:
            market = StockMarket(Path(root) / "market.duckdb")
            with patch(
                "StockResearch.provider_session.subprocess.run", return_value=failed("10001001")
            ) as runner:
                with self.assertRaisesRegex(MarketError, "10001001"):
                    market.refresh(["600036.SH"], "2025-01-02", "2025-03-31")
            self.assertEqual(runner.call_count, 2)
            self.assertEqual(market.snapshots(), [])
