"""Verify that an expired provider session is reconnected once without publishing partial data."""

import json
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from StockResearch.market import MarketError, StockMarket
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
