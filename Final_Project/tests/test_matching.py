"""Synthetic checks for event-level matching without market or model access."""

import unittest

import numpy as np
import pandas as pd

from financial_core.matching import match_controls
from research_tools import MemoryContext, RESEARCH_REGISTRY, ToolRequest


def _candidates() -> pd.DataFrame:
    """Return two complete strata, a singleton and a missing treatment [9, fields]."""
    return pd.DataFrame({
        "event_id": ["A", "A", "A", "B", "B", "B", "C", "D", "D"],
        "symbol": ["A", "Z", "X", "B", "X", "Y", "C", "D", "X"],
        "is_treated": [1, 0, 0, 1, 0, 0, 1, 1, 0],
        "industry": "bank",
        "event_date": pd.Timestamp("2025-01-03"),
        "log_mktcap": [3.0, 2, 2, 6, 2, 8, 9, np.nan, 2],
        "pe_ttm": 5.2,
        "pb_mrq": 1.2,
        "ret_60": 0.04,
        "vol_60": 0.2,
        "turnover_20": 0.01,
    })


class MatchingTests(unittest.TestCase):
    """Control eligibility, score estimation and artifact checks."""

    def test_ties_and_missing(self) -> None:
        """Equal distances use symbol order and invalid strata remain auditable."""
        rows = _candidates()
        rows.loc[rows["symbol"].eq("Y"), "pe_ttm"] = np.nan
        result = match_controls(rows, method="nearest", k=1)
        matches = result["matches"]
        self.assertEqual(matches.symbol.tolist(), ["A", "X", "B", "Y"])
        self.assertEqual(matches.match_rank.tolist(), [0, 1, 0, 1])
        self.assertEqual(matches.treated_symbol.tolist(), ["A", "A", "B", "B"])
        reasons = result["unmatched"].set_index("event_id")["reason"]
        self.assertEqual(reasons["C"], "no_complete_control")
        self.assertEqual(reasons["D"], "missing_treated_features")
        self.assertEqual(result["metrics"].match_rate.iloc[0], 0.5)
        smd = result["balance"].set_index("variable").at["log_mktcap", "smd_after"]
        self.assertAlmostEqual(smd, -0.5 / np.sqrt((4.5 + 18) / 2))


    def test_nearest_uses_absolute_gaps(self) -> None:
        """Exercise two active covariates and a ranking different from Euclidean."""
        rows = _candidates().iloc[:3].copy()
        rows["log_mktcap"] = [0.0, 3.0, 2.0]
        rows["vol_60"] = [0.0, 0.0, 2.0]
        # Add an out-of-stratum control to equalize the scales across features.
        extra = rows.iloc[[0, 1]].assign(event_id="second", symbol=["B", "W"])
        extra["log_mktcap"] = [3.0, 0.0]
        extra["vol_60"] = [2.0, 3.0]
        members = pd.concat([rows, extra])
        result = match_controls(members, method="nearest", k=1)
        group = result["matches"].query("event_id == 'A'")
        self.assertEqual(group.symbol.tolist(), ["A", "Z"])


    def test_st_screen(self) -> None:
        """Missing T capitalization excludes ST cases with a specific audit reason."""
        rows = _candidates().assign(event_type="st_enter", has_event_market_cap=True)
        rows.loc[rows.event_id.eq("A"), "has_event_market_cap"] = False
        result = match_controls(rows, caliper=None)
        reasons = result["unmatched"].set_index("event_id")["reason"]
        self.assertEqual(reasons["A"], "missing_event_market_cap")
        self.assertEqual(result["matches"].event_id.unique().tolist(), ["B"])


    def test_propensity_and_caliper(self) -> None:
        """Finite conditional logit indices support strict or disabled calipers."""
        rows = _candidates()
        unrestricted = match_controls(rows, caliper=None)
        matches = unrestricted["matches"]
        self.assertTrue(np.isfinite(matches.ps_logit).all())
        self.assertTrue(matches.n_controls_in_set.eq(2).all())
        self.assertEqual(unrestricted["metrics"].n_partial.iloc[0], 2)
        self.assertEqual(matches.symbol.eq("X").sum(), 2)
        strict = match_controls(rows, caliper=0.0)
        self.assertTrue(strict["matches"].empty)
        self.assertEqual(len(strict["unmatched"]), 4)
        self.assertEqual(strict["unmatched"].reason.eq("outside_caliper").sum(), 2)


    def test_wrong_strata(self) -> None:
        """Reject malformed treatment counts, industry leakage and reused IDs."""
        rows = _candidates()
        with self.assertRaisesRegex(ValueError, "恰好"):
            match_controls(rows.assign(is_treated=0))
        with self.assertRaisesRegex(ValueError, "唯一"):
            match_controls(pd.concat([rows, rows]))
        rows.loc[1, "industry"] = "other"
        with self.assertRaisesRegex(ValueError, "industry"):
            match_controls(rows)


    def test_empty_and_missing(self) -> None:
        """No matches still returns sample coverage and the exclusion audit."""
        rows = _candidates().assign(ret_60=np.nan)
        result = match_controls(rows)
        self.assertEqual(result["metrics"].n_matched.iloc[0], 0)
        self.assertEqual(len(result["unmatched"]), 4)
        self.assertTrue(result["balance"].smd_after.isna().all())


    def test_registry(self) -> None:
        """The registry resolves a feature reference and publishes four tables."""
        context = MemoryContext()
        reference = context.save_table("event_features", _candidates())
        request = ToolRequest(
            tool="match_controls",
            run_id="matching",
            task_id="neighbors",
            inputs={"artifact_id": reference, "method": "nearest", "k": 2},
        )
        response = RESEARCH_REGISTRY.invoke(request, context)
        self.assertIsNone(response.error)
        self.assertEqual(response.metrics["n_controls"], 4)
        self.assertIsNone(response.metrics["max_abs_smd_after"])
        self.assertEqual(
            {artifact.type for artifact in response.artifacts},
            {"metrics", "matches", "balance", "unmatched"},
        )
