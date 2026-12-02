"""Check historical security windows and provider retry boundaries."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd

from StockResearch import baostock_feed as feed


class WarehouseFeedTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(
            patch("StockResearch.provider_session._LOCK_PATH", Path(directory) / "provider.lock")
        )

    def test_pinned_listing_and_calendar_skip_reference_queries(self) -> None:
        listing = {
            "symbol": "302132.SZ",
            "first_session": "2025-02-17",
            "last_session": "2025-02-18",
        }
        batch = feed.StockBatch(listing, pd.DataFrame([{"symbol": "302132.SZ"}]))
        dates = ["2025-02-14", "2025-02-17", "2025-02-18"]
        with (
            patch.object(feed, "_login"),
            patch.object(feed.bs, "logout"),
            patch.object(feed, "_trade_dates") as remote_calendar,
            patch.object(feed, "_fetch_stock", return_value=batch) as stock,
        ):
            result = feed.fetch(
                [listing["symbol"]],
                dates[0],
                dates[-1],
                include_fundamentals=True,
                known_listings=[listing],
                known_sessions=dates,
            )

        stock.assert_called_once_with(
            listing["symbol"],
            listing["first_session"],
            listing["last_session"],
            include_fundamentals=True,
            known_listing=listing,
            adjustment_method="provider",
        )
        remote_calendar.assert_not_called()
        self.assertEqual(result["sessions"], dates)

    def test_explicit_window_cannot_extend_before_effective_code_date(self) -> None:
        listing = {
            "symbol": "302132.SZ",
            "first_session": "2025-02-17",
            "last_session": "2025-02-18",
        }
        with (
            patch.object(feed, "_login") as login,
            self.assertRaisesRegex(feed.FeedError, "越界"),
        ):
            feed.fetch(
                [listing["symbol"]],
                "2025-02-14",
                "2025-02-18",
                stock_ranges={listing["symbol"]: ["2025-02-14", "2025-02-18"]},
                known_listings=[listing],
            )
        login.assert_not_called()

    def test_event_factors_apply_on_the_ex_date_and_keep_full_precision(self) -> None:
        dates = ["2025-02-14", "2025-02-17", "2025-02-18"]
        raw = pd.DataFrame({"date": dates, **{key: ["15.38"] * 3 for key in feed.PRICE_FIELDS}})
        events = pd.DataFrame(
            {
                "code": ["sh.600000", "sh.600000"],
                "dividOperateDate": dates[1:],
                "foreAdjustFactor": ["0.759535", "1.000000"],
            }
        )
        native_prefix = pd.DataFrame(
            {"date": dates[:1], **{key: ["9.12345678"] for key in feed.PRICE_FIELDS}}
        )
        with (
            patch.object(feed, "_query_rows", return_value=events),
            patch.object(feed, "_bars", return_value=native_prefix) as native,
        ):
            result = feed._event_adjusted_bars("sh.600000", raw).sort_values("date")

        native.assert_called_once_with(
            "sh.600000",
            dates[0],
            dates[0],
            "2",
        )
        for column in feed.PRICE_FIELDS:
            self.assertEqual(result[column].tolist(), ["9.12345678", "11.68164830", "15.38000000"])

    def test_retry_only_the_read_with_an_expired_session(self) -> None:
        failure = Mock(error_code="10001001", error_msg="用户未登录")
        success = Mock(error_code="0", fields=["date"])
        success.next.side_effect = [True, False]
        success.get_row_data.return_value = ["2025-02-18"]
        query = Mock(side_effect=[failure, success])
        with patch.object(feed, "_login") as login, patch.object(feed, "sleep"):
            dates = feed._query_rows(query, code="sh.600000")

        self.assertEqual(dates["date"].tolist(), ["2025-02-18"])
        self.assertEqual(query.call_count, 2)
        self.assertEqual(query.call_args_list[0], query.call_args_list[1])
        login.assert_called_once()

    def test_non_session_error_does_not_retry(self) -> None:
        query = Mock(return_value=Mock(error_code="10000001", error_msg="参数不合法"))
        with (
            patch.object(feed, "_login") as login,
            self.assertRaisesRegex(feed.FeedError, "参数"),
        ):
            feed._query_rows(query)

        query.assert_called_once()
        login.assert_not_called()
