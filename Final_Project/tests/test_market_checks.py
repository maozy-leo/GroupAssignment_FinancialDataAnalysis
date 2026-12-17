"""Exercise registered benchmark and data-quality tools without a market database."""

import unittest

import pandas as pd

from notebooks.offline import Study


def _quotes() -> pd.DataFrame:
    """Return two stocks with one prior day, a halt, a missing quote and stale PE."""
    return pd.DataFrame({
        "date": pd.to_datetime([
            "2025-01-03", "2025-01-03", "2025-01-06", "2025-01-06",
            "2025-01-07", "2025-01-08", "2025-01-08",
        ]),
        "symbol": ["A", "B", "A", "B", "A", "A", "B"],
        "adj_close": [100, 100, 110, 90, 110, 143, 95],
        "tradable": [True, True, True, True, False, True, True],
        "total_market_cap": [3, 1, 1, 3, 2, 3, 2],
        "pe_ttm": [12.0, None, None, None, None, 20.0, 9.0],
        "is_evaluation": [False, False, True, True, True, True, True],
    })


class MarketCheckTests(unittest.TestCase):
    """Check lagging, missingness, and strict cutoff semantics on frozen inputs."""

    def test_lagged_capitalization(self) -> None:
        """Daily size weights use the previous market session and exclude suspensions."""
        lab = Study(_quotes())
        weighted = lab.run("build_benchmark", dataset_id="prices", method="mcap")
        equal = lab.run("build_benchmark", dataset_id="prices", method="equal")
        daily = lab.table(weighted, "benchmark")
        self.assertAlmostEqual(daily.daily_return.iloc[0], 0.05)
        self.assertAlmostEqual(lab.table(equal, "benchmark").daily_return.iloc[0], 0.0)
        self.assertTrue(pd.isna(daily.daily_return.iloc[1]))
        self.assertEqual(daily.n_constituents.tolist(), [2, 0, 1])
        self.assertAlmostEqual(daily.daily_return.iloc[-1], 0.30)
        self.assertEqual(weighted.metrics["unavailable_days"], 1)
        self.assertAlmostEqual(weighted.metrics["total_return"], 1.05 * 1.30 - 1)


    def test_quality_flags(self) -> None:
        """Coverage checks retain all symbol dates, excluding pre-start history."""
        lab = Study(_quotes())
        report = lab.run("data_quality_report", dataset_id="prices")
        for field in ("suspended_rows", "missing_rows", "unpriced_rows", "extreme_returns"):
            self.assertEqual(report.metrics[field], 1)
        self.assertEqual(report.metrics["n_days"], 3)
        self.assertEqual(len(lab.table(report, "quality_issues")), 4)


    def test_asof_question_date(self) -> None:
        """Use a single point-in-time query date as an exclusive cutoff."""
        from orchestration.design import _date_range_options

        options = _date_range_options("时点查询，严格早于 2025-03-07 的市值", "2026-12-11")
        self.assertEqual(options, {"end": "2025-03-07"})


    def test_asof_lookup(self) -> None:
        """A stale field keeps its own date, and same-day values never fill gaps."""
        lab = Study(_quotes())
        result = lab.run(
            "asof_lookup",
            dataset_id="prices",
            fields=["adj_close", "pe_ttm"],
            max_staleness_days=3,
        )
        values = lab.table(result, "asof_values").set_index("symbol")
        self.assertEqual(values.at["A", "adj_close"], 110)
        self.assertEqual(values.at["A", "adj_close_age_days"], 1)
        self.assertEqual(values.at["A", "pe_ttm_age_days"], 5)
        self.assertTrue(values.at["A", "pe_ttm_stale"])
        self.assertTrue(pd.isna(values.at["A", "pe_ttm"]))
        self.assertTrue(pd.isna(values.at["B", "pe_ttm_date"]))
        self.assertEqual(result.metrics["stale_values"], 1)
        self.assertEqual(result.metrics["missing_values"], 1)
        self.assertEqual(result.metrics["A_adj_close_date"], "2025-01-07")
        self.assertIsNone(result.metrics["B_pe_ttm_date"])
        self.assertTrue(result.warnings)


    def test_frozen_lookup_never_fetches_missing_fields(self) -> None:
        """A missing input must be reauthorized through dataset preparation."""
        lab = Study(_quotes().drop(columns="total_market_cap"))
        with self.assertRaisesRegex(ValueError, "include_fundamentals"):
            lab.run("build_benchmark", dataset_id="prices", method="mcap")
        with self.assertRaisesRegex(ValueError, "as_of"):
            lab.run("asof_lookup", dataset_id="prices", as_of="2025-01-09")
