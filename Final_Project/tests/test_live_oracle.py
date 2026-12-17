"""Independent checks of the custom-study audit against hand-calculated examples."""

from unittest import TestCase

import pandas as pd

from tests.live_oracle import verify_custom, verify_events


class LiveOracleTests(TestCase):
    """Verify overlapping signals, warmup and the inclusive exit cutoff."""


    def setUp(self) -> None:
        # The signals on Jan 3 and 4 overlap. Jan 3 uses both warmup prices,
        # and Jan 4 exits with zero return on the last allowed trading day.
        self.prices = pd.DataFrame(
            {
                "date": pd.bdate_range("2024-01-01", periods=10),
                "symbol": "600519.SH",
                "adj_close": [1, 2, 3, 4, 5, 6, 4, 8, 10, 11],
                "is_evaluation": [False] * 2 + [True] * 5 + [False] * 3,
            }
        )
        self.metrics = {"event_count": 2, "mean_return": 0.5, "win_rate": 0.5}
        self.csv = (
            "收益,价格,平仓时间,信号日\n"
            "0,4,2024-01-09,2024-01-04\n"
            "1,3,2024-01-08,2024-01-03\n"
        )


    def test_summary_matches_and_rejects_each_corruption(self) -> None:
        self.assertEqual(verify_custom(self.prices, self.metrics), self.metrics)
        for name in self.metrics:
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                verify_custom(self.prices, {**self.metrics, name: 0})
        with self.assertRaisesRegex(AssertionError, "win_rate"):
            verify_custom(self.prices, {**self.metrics, "win_rate": float("nan")})


    def test_arbitrary_headers_and_reordered_rows(self) -> None:
        raw = self.csv.encode("utf-8-sig")
        self.assertEqual(verify_events(self.prices.iloc[::-1], raw), 2)
        minimal = b"alpha,beta\n2024-01-03 00:00:00,1.0\n2024-01-04 00:00:00,0.0\n"
        self.assertEqual(verify_events(self.prices, minimal), 2)


    def test_mismatched_dates_return_pairs_and_counts(self) -> None:
        for label, corrupted in {
            "duplicate": self.csv.replace("2024-01-03", "2024-01-04"),
            "wrong_event": self.csv.replace("2024-01-04", "2024-01-05"),
            "wrong_exit": self.csv.replace("2024-01-08", "2024-01-09"),
            "missing_exit": self.csv.replace("2024-01-08", ""),
            "nonfinite": self.csv.replace("1,3,", "nan,3,"),
            "truncated": self.csv.rsplit("\n", 2)[0],
            "bad_row": self.csv.replace("0,4,", "0,"),
            "swapped": "a,b\n2024-01-03,0\n2024-01-04,1\n",
        }.items():
            with self.subTest(label=label), self.assertRaises(AssertionError):
                verify_events(self.prices, corrupted.encode())
