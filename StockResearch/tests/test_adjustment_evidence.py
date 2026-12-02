"""Regression for an observed BaoStock IPO-day adjustment flag on 001239.SZ."""

import unittest
from unittest.mock import patch

import pandas as pd

from StockResearch import baostock_feed as feed


class AdjustmentEvidenceTests(unittest.TestCase):
    """Accept the recorded raw-flagged IPO close only with independent neutral-price evidence."""

    def setUp(self) -> None:
        self.code = "sz.001239"
        self.raw = pd.DataFrame(
            [
                {
                    "date": "2023-12-12",
                    "open": "27.5100",
                    "high": "28.2000",
                    "low": "23.2400",
                    "close": "23.7200",
                    "preclose": "12.0500",
                },
                {
                    "date": "2023-12-13",
                    "open": "21.7200",
                    "high": "25.7900",
                    "low": "21.7200",
                    "close": "24.1500",
                    "preclose": "23.7200",
                },
            ]
        )
        self.prefix = (
            self.raw.iloc[:1].drop(columns="preclose").assign(code=self.code, adjustflag="3")
        )
        self.events = pd.DataFrame(
            [
                {
                    "code": self.code,
                    "dividOperateDate": "2023-12-13",
                    "foreAdjustFactor": "1.000000",
                    "backAdjustFactor": "1.000000",
                    "adjustFactor": "1.000000",
                }
            ]
        )

    def test_observed_incorrect_flag_has_exact_price_equivalence(self) -> None:
        independently_adjusted = (
            self.raw.iloc[1:].drop(columns="preclose").assign(code=self.code, adjustflag="2")
        )
        with patch.object(
            feed, "_query_rows", side_effect=[self.events, self.prefix, independently_adjusted]
        ):
            values = feed._event_adjusted_bars(self.code, self.raw).sort_values("date")
        self.assertEqual(values.close.astype(float).tolist(), [23.72, 24.15])

    def test_different_open_wrong_code_or_non_neutral_event_rejected(self) -> None:
        for events, reply in (
            (self.events, self.prefix.assign(open="27.52")),
            (self.events, self.prefix.assign(code="sz.000001")),
            (self.events.assign(backAdjustFactor="1.025"), self.prefix),
        ):
            with self.subTest(reply=reply.code.iloc[0], factor=events.foreAdjustFactor.iloc[0]):
                with (
                    patch.object(
                        feed,
                        "_query_rows",
                        side_effect=[
                            events,
                            reply,
                            self.raw.iloc[1:]
                            .drop(columns="preclose")
                            .assign(code=self.code, adjustflag="2"),
                        ],
                    ),
                    self.assertRaises(feed.FeedError),
                ):
                    feed._event_adjusted_bars(self.code, self.raw)

    def test_future_dividends_scale_verified_neutral_ipo_event(self) -> None:
        code = "sz.001326"
        raw = pd.DataFrame(
            [
                {
                    "date": "2023-11-09",
                    "open": "75.0100",
                    "high": "77.7700",
                    "low": "64.5200",
                    "close": "64.6500",
                    "preclose": "41.1800",
                },
                {
                    "date": "2023-11-10",
                    "open": "59.6600",
                    "high": "90.0000",
                    "low": "59.6000",
                    "close": "74.4500",
                    "preclose": "64.6500",
                },
            ]
        )
        event = pd.DataFrame(
            [
                {
                    "code": code,
                    "dividOperateDate": "2023-11-10",
                    "foreAdjustFactor": "0.954153",
                    "backAdjustFactor": "1.000000",
                    "adjustFactor": "1.000000",
                }
            ]
        )
        prefix = raw.iloc[:1].drop(columns="preclose").assign(code=code, adjustflag="3")
        verification = pd.DataFrame(
            [
                {
                    "date": "2023-11-10",
                    "code": code,
                    "open": "56.9247679800",
                    "high": "85.8737700000",
                    "low": "56.8675188000",
                    "close": "71.0366908500",
                    "adjustflag": "2",
                }
            ]
        )
        with patch.object(feed, "_query_rows", side_effect=[event, prefix, verification]):
            values = feed._event_adjusted_bars(code, raw).set_index("date")
        self.assertEqual(values.at["2023-11-09", "close"], "61.6859914500")
        with (
            patch.object(
                feed,
                "_query_rows",
                side_effect=[event, prefix, verification.assign(high="85.8738")],
            ),
            self.assertRaisesRegex(feed.FeedError, "原生前复权 high"),
        ):
            feed._event_adjusted_bars(code, raw)
