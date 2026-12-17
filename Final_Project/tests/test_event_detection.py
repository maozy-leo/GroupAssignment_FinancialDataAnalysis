"""Local deterministic fixtures for market event and point-in-time feature tools."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import duckdb
import pandas as pd

from financial_core import data
from financial_core.event_detection import (
    Detection,
    detect_events,
    get_event_features,
    price_limits,
)
from research_tools import RESEARCH_REGISTRY, MemoryContext, ToolRequest


def _quotes() -> pd.DataFrame:
    """Return [90 dates × 5 stocks, fields] with deliberately known events."""
    dates = pd.bdate_range("2022-01-03", periods=90)
    symbols = ["600001.SH", "600002.SH", "600003.SH", "600004.SH", "688001.SH"]
    index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    rows = index.to_frame(index=False)
    day = rows.groupby("symbol").cumcount()
    rows["close"] = 10.0
    for event_day, price in [(62, 11.0), (63, 12.1), (82, 13.31)]:
        rows.loc[rows.symbol.eq(symbols[2]) & day.ge(event_day), "close"] = price
    rows.loc[rows.symbol.eq(symbols[4]) & day.ge(62), "close"] = 11.7
    rows["is_st"] = rows.symbol.eq(symbols[1]) | (rows.symbol.eq(symbols[0]) & day.between(62, 70))
    rows["tradable"] = ~(rows.symbol.eq(symbols[3]) & day.between(57, 61))
    return rows.assign(
        adj_close=rows.close,
        adj_factor=1.0,
        high=rows.close,
        low=rows.close,
        amount=day + 1,
    )


class EventDetectionTests(TestCase):
    """A separate read-only DuckDB verifies the same execution path as production."""

    def setUp(self) -> None:
        """Write a small fixture with distinctive current-day valuation fields."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "market.duckdb"
        self.quotes = _quotes()
        self.dates = self.quotes["date"].drop_duplicates().dt.strftime("%Y-%m-%d").tolist()
        with duckdb.connect(str(path)) as connection:
            connection.register("quotes", self.quotes)
            connection.execute("CREATE TABLE prices AS SELECT * FROM quotes")
            connection.execute("""
                CREATE TABLE fundamentals AS
                SELECT symbol, date, 'A' AS industry, amount * 100 AS total_market_cap,
                       amount AS pe_ttm, amount AS pb_mrq, 100 AS circulating_a_market_cap
                FROM quotes
            """)
        self.enterContext(patch.object(data, "DATABASE", path))


    def test_event_calendar(self) -> None:
        """Enforce history, follow-up and global spacing across truncated date ranges."""
        rules = Detection("limit_up", min_pre=61, min_post=7)
        events = detect_events(self.dates[0], self.dates[-1], rules)["events"]
        self.assertEqual(events.n_pre.tolist(), [62, 82])
        self.assertTrue(events.one_price_limit.all())
        second = detect_events(self.dates[63], self.dates[-1], rules)["events"]
        self.assertEqual(second.event_id.tolist(), events.event_id.tolist()[1:])
        with self.assertRaisesRegex(ValueError, "min_post"):
            detect_events(self.dates[63], self.dates[88], rules)

        extreme = Detection("extreme_move_pos", min_pre=61, min_post=0)
        selected = detect_events(self.dates[62], self.dates[62], extreme)["events"]
        self.assertEqual(selected.symbol.tolist(), ["688001.SH"])


    def test_cutoffs_and_controls(self) -> None:
        """Use lagged fields for matching and current-day data only for eligibility."""
        rules = Detection("st_enter", 61, 0)
        events = detect_events(self.dates[62], self.dates[-1], rules)["events"]
        pool = get_event_features(events, "non_st", 61)
        treated = pool.loc[pool.is_treated.eq(1)].iloc[0]
        self.assertEqual(treated.symbol, "600001.SH")
        self.assertEqual(treated.pe_ttm, 62)
        self.assertAlmostEqual(treated.turnover_20, 0.525)
        self.assertNotIn("600002.SH", pool.symbol.tolist())
        strict = get_event_features(events, "still_st", 61)
        self.assertEqual(strict.symbol.tolist(), ["600001.SH", "600002.SH"])
        truncated = events.assign(as_of=pd.Timestamp(self.dates[81]))
        self.assertEqual(len(get_event_features(truncated, "still_st", 61)), 1)

        resume = detect_events(self.dates[62], self.dates[-1], Detection("suspend_resume", 61, 0))
        candidates = get_event_features(resume["events"], "clean", 61)
        self.assertEqual(candidates.symbol.tolist(), ["600004.SH", "600001.SH", "600002.SH"])
        self.assertEqual(candidates.pe_ttm.tolist(), [57, 62, 62])


    def test_price_adjustment(self) -> None:
        """A factor change must update the limit reference and exclude halted rows."""
        prices = self.quotes.loc[self.quotes.symbol.eq("600001.SH")].head(3).copy()
        prices["adj_factor"] = [1.0, 2.0, 2.0]
        prices["close"] = [10.0, 5.50, 6.05]
        prices["tradable"] = [True, True, False]
        prices["adj_close"] = prices.close * prices.adj_factor
        limits = price_limits(prices, self.dates[1], self.dates[2])
        self.assertEqual(limits.limit_up.tolist(), [5.50, 6.05])
        self.assertEqual(limits.at_limit_up.tolist(), [True, False])


    def test_registered_chain(self) -> None:
        """Only the same table context may pass detection results to feature extraction."""
        context = MemoryContext()
        request = ToolRequest(
            tool="detect_events",
            run_id="test",
            task_id="dates",
            inputs={
                "event_type": "st_exit",
                "start": self.dates[0],
                "end": self.dates[-1],
                "min_pre": 61,
                "min_post": 0,
            },
        )
        result = RESEARCH_REGISTRY.invoke(request, context)
        self.assertEqual(result.status, "success", result.summary)
        reference = next(item.id for item in result.artifacts if item.type == "events")
        selection = ToolRequest(
            tool="get_event_features",
            run_id="test",
            task_id="features",
            inputs={"artifact_id": reference, "min_pre": 61},
        )
        self.assertEqual(RESEARCH_REGISTRY.invoke(selection, MemoryContext()).status, "failed")
        features = RESEARCH_REGISTRY.invoke(selection, context)
        self.assertEqual(features.status, "success", features.summary)
        self.assertEqual(features.metrics["n_events"], 1)


    def test_seed_and_revisions(self) -> None:
        """Reuse a deterministic subset and reject cross-revision feature requests."""
        context = MemoryContext()
        request = ToolRequest(
            tool="detect_events",
            run_id="test",
            task_id="limits",
            inputs={
                "event_type": "limit_up",
                "start": self.dates[0],
                "end": self.dates[-1],
                "min_pre": 61,
                "min_post": 0,
                "max_events": 1,
                "seed": 13,
            },
        )
        selected: list[pd.DataFrame] = []
        for _ in range(2):
            result = RESEARCH_REGISTRY.invoke(request, context)
            self.assertEqual(result.metrics["n_eligible"], 2)
            self.assertTrue(result.metrics["sampled"])
            reference = next(item.id for item in result.artifacts if item.type == "events")
            selected.append(context.read_table(reference))
        pd.testing.assert_frame_equal(*selected)

        stale = context.save_table("events", selected[0].assign(revision="older"))
        lookup = ToolRequest(
            tool="get_event_features",
            run_id="test",
            task_id="features",
            inputs={"artifact_id": stale},
        )
        result = RESEARCH_REGISTRY.invoke(lookup, context)
        self.assertEqual(result.status, "failed")
        self.assertIn("更新", result.summary)


    def test_fixed_controls_and_cutoff(self) -> None:
        """Reprice a matched set, exclude day zero and reject a changed cutoff."""
        from notebooks.offline import Study

        lab = Study()
        events = lab.run(
            "detect_events",
            event_type="limit_up",
            start=self.dates[0],
            end=self.dates[-1],
            min_pre=61,
            min_post=7,
        )
        features = lab.run(
            "get_event_features",
            artifact_id=lab.reference(events, "events"),
            min_pre=61,
            control_pool="clean",
        )
        matches = lab.run(
            "match_controls",
            artifact_id=lab.reference(features, "event_features"),
            method="nearest",
            k=1,
        )
        reference = lab.reference(matches, "matches")
        profile = lab.run(
            "matched_event_study",
            artifact_id=reference,
            end=self.dates[-1],
            first_day=0,
            last_day=2,
        )
        self.assertEqual(profile.metrics["n_events"], 2)
        self.assertAlmostEqual(profile.metrics["event_day_ar"], 0.10)
        summary = lab.run(
            "summarize_event_windows",
            artifact_id=lab.reference(profile, "observations"),
            windows=[[0, 2], [1, 2]],
        )
        self.assertAlmostEqual(summary.metrics["[1,2]_mean_car"], 0.05)
        self.assertIsNone(summary.metrics["[1,2]_cluster_se"])
        with self.assertRaisesRegex(ValueError, "as_of"):
            lab.run("matched_event_study", artifact_id=reference, end=self.dates[-2])
