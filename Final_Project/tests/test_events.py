"""Verify complete-window calculations on local stock observations."""

import unittest

import pandas as pd

from financial_core.data import DATABASE, market_connection
from financial_core.events import study_st


class EventStudyTests(unittest.TestCase):
    """Protect event timing, industry comparisons and horizon semantics."""

    def test_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            study_st("2024-01-01", "2025-01-01", direction="any")
        with self.assertRaises(ValueError):
            study_st("2024-01-01", "2025-01-01", window=-1)

    @unittest.skipUnless(DATABASE.is_file(), "本机未安装行情库")
    def test_complete_windows(self) -> None:
        result = study_st("2025-01-01", "2025-12-31", window=10)
        observations = result["observations"]
        metrics = result["metrics"].iloc[0]
        curve = result["curve"]
        self.assertEqual(len(observations), metrics.n_events * 11)
        self.assertTrue((curve["n_events"] == metrics.n_events).all())
        self.assertEqual(result["candidates"]["included"].sum(), metrics.n_events)
        self.assertAlmostEqual(curve["mean_ar"].sum(), metrics.mean_car)
        self.assertAlmostEqual(result["events"]["car"].mean(), metrics.mean_car)
        self.assertLessEqual(observations["date"].max(), pd.Timestamp("2025-12-31"))

    @unittest.skipUnless(DATABASE.is_file(), "本机未安装行情库")
    def test_exit_benchmark_excludes_self(self) -> None:
        result = study_st(
            "2025-01-01",
            "2025-12-31",
            direction="exit",
            window=0,
        )
        event = result["observations"].iloc[0]
        # Independently compute the benchmark directly from prior traded quotes.
        with market_connection() as connection:
            count, mean = connection.execute(
                """
                WITH previous AS (
                    SELECT symbol, arg_max(adj_close, date) AS price
                    FROM prices WHERE tradable AND date < $day GROUP BY symbol
                )
                SELECT count(*), avg(p.adj_close / previous.price - 1)
                FROM prices p JOIN fundamentals USING (date, symbol)
                JOIN previous USING (symbol)
                WHERE date = $day AND industry = $industry AND symbol <> $symbol
                  AND tradable AND NOT is_st
                """,
                {"day": event.date.date(), "symbol": event.symbol, "industry": event.industry},
            ).fetchone()
        self.assertEqual(event.peer_count, count)
        self.assertAlmostEqual(event.peer_return, mean)
