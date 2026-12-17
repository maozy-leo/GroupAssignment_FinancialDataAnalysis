"""Synthetic two-stock audit examples with hand-computed event windows."""

from math import sqrt
from unittest import TestCase

import pandas as pd

from tests.pair_oracle import verify_pairs


class PairOracleTests(TestCase):
    """Use a price ratio alternating between 1/2 and 2 for the warmup."""


    def setUp(self) -> None:
        warmup = pd.bdate_range(end="2022-12-30", periods=40)
        days = list(warmup) + list(pd.bdate_range("2023-01-03", periods=7))
        first = [50, 200] * 20 + [400, 25, 400, 100, 100, 200, 20]
        second = [100] * 45 + [110, 110]
        rows: list[tuple] = []
        for day, left, right in zip(days, first, second):
            rows.append((day, "600519.SH", left))
            rows.append((day, "000858.SZ", right))

        # A one-sided missing date cannot count toward the common exit horizon.
        rows.append((pd.Timestamp("2023-01-02"), "600519.SH", 900))
        rows.append((pd.Timestamp("2026-01-05"), "600519.SH", 900))
        rows.append((pd.Timestamp("2026-01-05"), "000858.SZ", 100))
        self.prices = pd.DataFrame(rows[::-1], columns=["date", "symbol", "adj_close"])
        self.prices["is_evaluation"] = self.prices["date"].between("2023-01-03", "2025-12-31")

        # In units of ln(2), the first window has sum 0 and sum of squares 40.
        # Replacing -1 by +2 changes these to 3 and 43 in the next window.
        self.positive_z = 2 * sqrt(39 / 40)
        self.negative_z = (-2 - 3 / 40) / sqrt((43 - 9 / 40) / 39)
        self.csv = (
            "date,exit_date,z,spread_return\n"
            f"2023-01-03,2023-01-10,{self.positive_z},0.6\n"
            f"2023-01-04,2023-01-11,{self.negative_z},-0.3\n"
        )
        self.metrics = {"event_count": 2, "mean_spread": 0.15, "win_rate": 0.5}


    def test_both_directions_and_overlapping_observations(self) -> None:
        observed = verify_pairs(self.prices, self.metrics, self.csv.encode("utf-8-sig"))
        self.assertEqual(observed["event_count"], 2)
        self.assertEqual(observed["win_rate"], 0.5)
        self.assertAlmostEqual(observed["mean_spread"], 0.15)


    def test_zero_spread_is_not_a_win(self) -> None:
        # The second event's two legs both earn zero at the fifth close.
        final = self.prices["date"] == "2023-01-11"
        self.prices.loc[final & (self.prices["symbol"] == "600519.SH"), "adj_close"] = 25
        self.prices.loc[final & (self.prices["symbol"] == "000858.SZ"), "adj_close"] = 100
        raw = self.csv.replace(",-0.3", ",0").encode()
        observed = verify_pairs(self.prices, {**self.metrics, "mean_spread": 0.3}, raw)
        self.assertEqual(observed["win_rate"], 0.5)


    def test_reject_tampered_metrics(self) -> None:
        for name in self.metrics:
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                verify_pairs(self.prices, {**self.metrics, name: 0}, self.csv.encode())


    def test_reject_tampered_details_even_with_valid_summary(self) -> None:
        cases = {
            "incorrect_day": self.csv.replace("2023-01-03", "2023-01-05"),
            "duplicate": self.csv.replace("2023-01-04", "2023-01-03"),
            "incorrect_exit": self.csv.replace("2023-01-10", "2023-01-11"),
            "wrong_direction": self.csv.replace(",-0.3", ",0.3"),
            "incorrect_z": self.csv.replace(str(self.positive_z), "1.5"),
            "nonfinite_z": self.csv.replace(str(self.negative_z), "nan"),
            "nonfinite_return": self.csv.replace(",-0.3", ",inf"),
            "missing": self.csv.rsplit("\n", 2)[0],
        }
        for label, corrupted in cases.items():
            with self.subTest(label=label), self.assertRaises(AssertionError):
                verify_pairs(self.prices, self.metrics, corrupted.encode())


    def test_reject_wrong_scoring_dates_and_duplicate_quotes(self) -> None:
        with self.assertRaisesRegex(ValueError, "is_evaluation"):
            verify_pairs(self.prices.assign(is_evaluation=True), self.metrics, self.csv.encode())
        duplicate = pd.concat([self.prices, self.prices.head(1)])
        with self.assertRaisesRegex(ValueError, "重复"):
            verify_pairs(duplicate, self.metrics, self.csv.encode())
