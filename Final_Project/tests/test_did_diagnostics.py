"""Offline arithmetic checks for daily DID diagnostics and the live-case oracle."""

from math import erfc, fsum, sqrt
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import pandas as pd

from financial_core.data import DATABASE, load_prices
from financial_core.did_diagnostics import diagnose_did
from research_tools import RESEARCH_REGISTRY, ToolRequest
from tests.did_oracle import CONTROL, END, INTERVENTION, START, TREATED, verify_did
from workspace import Workspace
from workspace.artifacts import ArtifactContext


def _gap_reference(x: list[int], y: list[float]) -> tuple[float, float, float]:
    """Recalculate the slope and Bartlett HAC(5) error from scalar regression weights.

    Args:
        x: Time counter or binary intervention flag [days].
        y: Treatment-minus-control return [days].

    Returns:
        Slope, corrected standard error and two-sided normal p-value.
    """
    size = len(x)
    center = mean(x)
    baseline = mean(y)
    denom = fsum((value - center) ** 2 for value in x)
    weights = [(value - center) / denom for value in x]
    slope = fsum(w * value for w, value in zip(weights, y))
    scores = [
        w * (value - baseline - slope * (day - center))
        for w, day, value in zip(weights, x, y)
    ]
    variance = fsum(score ** 2 for score in scores)
    for lag in range(1, 6):
        cross = fsum(a * b for a, b in zip(scores[lag:], scores))
        variance += 2 * (1 - lag / 6) * cross
    error = sqrt(variance * size / (size - 2))
    return slope, error, erfc(abs(slope) / (sqrt(2) * error))


def _panel() -> pd.DataFrame:
    """Return a balanced daily panel [14 sessions * 2 stocks, 5 fields]."""
    dates = pd.bdate_range("2024-01-02", periods=14)
    differences = [5, 4, -3, 2, 4, -1, 2, 8, 3, -5, 3, 2, 0, 1]
    rows = []
    for index, day in enumerate(dates):
        common = 0.002 * (index % 3)
        for group in (0, 1):
            rows.append({
                "date": day,
                "symbol": str(group),
                "outcome": common + group * differences[index] / 1000,
                "treated": group,
                "post": int(index >= 9),
            })
    return pd.DataFrame(rows)


class DiagnosticTests(TestCase):
    """Verify both DID identities, HAC uncertainty and pre-period isolation."""


    def test_independent_scalar_regressions(self) -> None:
        tables = diagnose_did(_panel())
        metrics = tables["metrics"].iloc[0]
        daily = tables["did_daily"]
        sample = daily["gap"].tolist()
        regressions = [
            ("did", "did_hac", [0] * 9 + [1] * 5),
            ("pretrend_slope", "pretrend", list(range(9))),
            ("placebo_did", "placebo", [0] * 4 + [1] * 5),
        ]
        for name, prefix, regressor in regressions:
            slope, error, probability = _gap_reference(regressor, sample[:len(regressor)])
            self.assertAlmostEqual(metrics[name], slope, places=12)
            self.assertAlmostEqual(metrics[f"{prefix}_std_error"], error, places=12)
            self.assertAlmostEqual(metrics[f"{prefix}_p_value"], probability, places=12)
        self.assertEqual(metrics["placebo_date"], daily["date"].iloc[4].date().isoformat())
        self.assertEqual(metrics["permutation_count"], 2)
        # Swapping the two stocks flips only the sign. Both assignments count.
        self.assertEqual(metrics["permutation_share"], 1.0)


    def test_diagnostics_never_consume_post_period_outcomes(self) -> None:
        panel = _panel()
        first = diagnose_did(panel)["metrics"].iloc[0]
        panel.loc[panel["post"].eq(1) & panel["treated"].eq(1), "outcome"] += 0.05
        second = diagnose_did(panel)["metrics"].iloc[0]
        self.assertAlmostEqual(second["did"] - first["did"], 0.05)
        for key in first.index:
            if key.startswith(("pretrend_", "placebo_")):
                self.assertEqual(second[key], first[key])


    def test_legacy_panel_and_assignment_limit(self) -> None:
        panel = _panel()
        legacy = diagnose_did(panel.drop(columns=["date", "symbol"]))
        self.assertNotIn("did_daily", legacy)
        self.assertEqual(len(legacy["did_cells"]), 4)
        large = pd.concat(
            [panel.assign(symbol=panel["symbol"] + str(index)) for index in range(8)],
            ignore_index=True,
        )
        results = diagnose_did(large)
        self.assertNotIn("did_permutations", results)
        self.assertIn("did_daily", results)


    @skipUnless(DATABASE.is_file(), "本机未安装行情库")
    def test_six_stock_case_and_audit(self) -> None:
        """Verify every treatment assignment on the real frozen market sample."""
        prices = load_prices(
            list(TREATED + CONTROL),
            START,
            END,
            warmup=1,
        )
        prices["is_evaluation"] = prices["date"].between(START, END)
        home = Path(self.enterContext(TemporaryDirectory()))
        context = ArtifactContext(Workspace(home), [])
        request = ToolRequest(
            tool="estimate_did",
            run_id="six_stocks",
            task_id="diagnose",
            inputs={
                "dataset_id": context.save_table("prices", prices),
                "treated_symbols": list(TREATED),
                "intervention_date": INTERVENTION,
            },
        )
        response = RESEARCH_REGISTRY.invoke(request, context)
        self.assertEqual(response.status, "success", response.error)
        self.assertIn("不能确立因果关系", "".join(response.warnings))
        result = response.model_dump()
        reply = {"tasks": [{"results": [result]}]}
        metrics = verify_did(reply, context)
        self.assertEqual(metrics["permutation_count"], 15)
        self.assertEqual(metrics["pre_days"], 359)
        self.assertEqual(metrics["post_days"], 368)
        for field in ("treated_pre", "pretrend_slope", "placebo_did", "permutation_share"):
            result["metrics"] = {**metrics, field: metrics[field] + 0.01}
            with self.subTest(field=field), self.assertRaisesRegex(AssertionError, field):
                verify_did(reply, context)
