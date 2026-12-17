"""Multi-horizon factor evidence, temporal boundaries and portfolio attribution."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from financial_core import compare_factor_horizons
from financial_core.data import DATABASE
from research_tools import RESEARCH_REGISTRY, ToolRequest, ToolResult
from workspace import Workspace
from workspace.artifacts import ArtifactContext


SYMBOLS = ["600519.SH", "000858.SZ", "600036.SH", "601318.SH", "000333.SZ", "600276.SH"]
HORIZONS = [1, 5, 10]
DATES = pd.bdate_range("2024-01-02", periods=75)
START = DATES[20].date().isoformat()
END = DATES[69].date().isoformat()


def _prices() -> pd.DataFrame:
    """Produce six non-collinear histories with warmup and a trailing holdout.

    Returns:
        Adjusted prices [75 sessions × 6 assets, fields] in long format.
    """
    generator = np.random.default_rng(19)
    shocks = generator.normal(0.0005, 0.01, (len(DATES), len(SYMBOLS)))
    close = pd.DataFrame(100 * np.exp(shocks.cumsum(axis=0)), index=DATES, columns=SYMBOLS)
    quotes = close.rename_axis(index="date", columns="symbol").stack().reset_index(name="adj_close")
    return quotes.assign(tradable=True, is_evaluation=quotes["date"].ge(START))


def _comparison(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return compare_factor_horizons(
        prices,
        START,
        END,
        HORIZONS,
    )


def _nw_reference(series: pd.Series, lags: int) -> float:
    """Check HAC inference independently using the full Bartlett kernel matrix.

    Args:
        series: Daily information coefficients [valid days].
        lags: Positive bandwidth in valid days.

    Returns:
        Test statistic using a symmetric [valid days, valid days] kernel.
    """
    positions = np.arange(len(series))
    distance = np.abs(positions[:, None] - positions[None, :])
    kernel = np.maximum(0, 1 - distance / (lags + 1))
    errors = series.to_numpy() - series.mean()
    return float(series.sum() / np.sqrt(errors @ kernel @ errors))


class FactorHorizonTests(unittest.TestCase):
    """Reconcile score formation, future labels, grouped returns and inference."""

    def test_calendar_and_cross_sections(self) -> None:
        """Use independently sliced windows to verify the first eligible cross section."""
        prices = _prices()
        close = prices.pivot(index="date", columns="symbol", values="adj_close")
        tables = _comparison(prices)
        summary = tables["factor_comparison"]
        self.assertEqual(len(summary), len(HORIZONS) * 2)
        history = close.iloc[:21].to_numpy()
        scores = {
            "momentum": history[-1] / history[0] - 1,
            "low_volatility": -(history[1:] / history[:-1] - 1).std(axis=0, ddof=1),
        }
        for row in summary.itertuples():
            with self.subTest(factor=row.factor, horizon=row.horizon):
                daily = tables["factor_daily"]
                daily = daily[(daily.factor == row.factor) & (daily.horizon == row.horizon)]
                self.assertEqual(row.n_days, 50 - row.horizon)
                self.assertEqual(len(daily), row.n_days)
                self.assertEqual(daily.date.min(), DATES[20])
                self.assertEqual(daily.label_date.max(), DATES[69])
                self.assertEqual(daily.date.max(), DATES[69 - row.horizon])
                self.assertTrue((daily.label_date > daily.date).all())

                score = scores[row.factor]
                forward = (close.iloc[20 + row.horizon] / close.iloc[20] - 1).to_numpy()
                ranks = score.argsort().argsort()
                outcome_ranks = forward.argsort().argsort()
                first = daily.iloc[0]
                self.assertAlmostEqual(first.ic, np.corrcoef(score, forward)[0, 1])
                self.assertAlmostEqual(first.rank_ic, np.corrcoef(ranks, outcome_ranks)[0, 1])
                ordered = forward[score.argsort()].reshape(3, 2)
                for group, expected in enumerate(ordered.mean(axis=1), start=1):
                    self.assertAlmostEqual(first[f"group_{group}"], expected)
                self.assertAlmostEqual(row.spread, row.group_3 - row.group_1)
                self.assertAlmostEqual(row.ic, daily.ic.mean())
                self.assertGreaterEqual(row.nw_lags, row.horizon - 1)
                self.assertAlmostEqual(row.ic_nw_t, _nw_reference(daily.ic, row.nw_lags))


    def test_holdout_and_unobserved_terminal_quote(self) -> None:
        """Ignore post-window prices and reject incomplete realization dates as a unit."""
        prices = _prices()
        expected = _comparison(prices)
        prices.loc[prices.date > END, "adj_close"] *= 1_000
        changed = _comparison(prices)
        for name in expected:
            pd.testing.assert_frame_equal(changed[name], expected[name])

        absent = (prices.date == DATES[69]) & (prices.symbol == SYMBOLS[0])
        with_gap = _comparison(prices[~absent])
        self.assertFalse(with_gap["factor"].label_date.eq(DATES[69]).any())
        for row in with_gap["factor_comparison"].itertuples():
            self.assertEqual(row.n_days, 49 - row.horizon)


    def test_future_prices_do_not_determine_groups(self) -> None:
        """A shock after the first signal changes its labels and leaves its ranks intact."""
        prices = _prices()
        first = _comparison(prices)["factor"]
        future = (prices.date > START) & (prices.symbol == SYMBOLS[0])
        prices.loc[future, "adj_close"] *= 2
        changed = _comparison(prices)["factor"]
        first = first[first.date == START]
        changed = changed[changed.date == START]
        self.assertFalse(first.forward_return.equals(changed.forward_return))
        columns = ["symbol", "factor", "horizon", "value", "group"]
        pd.testing.assert_frame_equal(first[columns], changed[columns])


    def test_composite_standardizes_before_averaging(self) -> None:
        """Exclude zero-dispersion dates jointly and check z scores stock by stock."""
        prices = _prices()
        first = prices.date == START
        prices.loc[first, "adj_close"] = prices.loc[prices.date == DATES[0], "adj_close"].values
        tables = compare_factor_horizons(
            prices,
            START,
            END,
            HORIZONS,
            include_composite=True,
        )
        signals = tables["factor"]
        self.assertFalse(signals.date.eq(START).any())
        self.assertEqual(len(tables["factor_comparison"]), 9)
        fields = ["date", "horizon", "symbol"]
        aligned = signals.pivot(index=fields, columns="factor", values="value")
        self.assertFalse(aligned.isna().any().any())
        raw = aligned[["momentum", "low_volatility"]]
        by_day = raw.groupby(level=["date", "horizon"])
        scaled = (raw - by_day.transform("mean")) / by_day.transform("std", ddof=0)
        np.testing.assert_allclose(aligned["composite"], scaled.mean(axis=1), atol=1e-12)


class FactorToolTests(unittest.TestCase):
    """Exercise the registered tools through isolated persistent artifacts."""

    def setUp(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        self.context = ArtifactContext(Workspace(home), [])
        self.dataset = self.context.save_table("prices", _prices())


    def _invoke(self, tool: str, **inputs: object) -> ToolResult:
        request = ToolRequest(
            tool=tool,
            run_id="study",
            task_id=tool,
            inputs=inputs,
        )
        return RESEARCH_REGISTRY.invoke(request, self.context)


    def _reference(self, result: ToolResult, name: str) -> str:
        self.assertEqual(result.status, "success", result.error)
        return next(ref.id for ref in result.artifacts if ref.type == name)


    def test_invalid_windows_and_groups(self) -> None:
        """Reject ambiguous, nonpositive, oversized and duplicate horizon selections."""
        invalid = [
            {"horizon": 1, "horizons": [5]},
            {"include_composite": True},
            {"horizons": [1, 1]},
            {"horizons": []},
            {"horizons": [0]},
            {"horizons": [121]},
            {"horizons": [True]},
            {"horizons": list(range(1, 14))},
            {"groups": 21},
        ]
        for inputs in invalid:
            with self.subTest(inputs=inputs):
                result = self._invoke("compare_factors", dataset_id=self.dataset, **inputs)
                self.assertEqual(result.error.code, "INVALID_INPUT")
                self.assertFalse(result.artifacts)
        result = self._invoke("compare_factors", dataset_id=self.dataset, groups=7)
        self.assertEqual(result.error.code, "INSUFFICIENT_DATA")


    def test_metric_contract_and_replay(self) -> None:
        """Preserve scalar metrics and reconstruct the multi-horizon chart from evidence."""
        result = self._invoke("compare_factors", dataset_id=self.dataset, horizons=HORIZONS)
        daily = self._reference(result, "factor_daily")
        replay = self._invoke("plot_factor_analysis", artifact_id=daily)
        self.assertEqual(
            self._reference(result, "factor_plot"),
            self._reference(replay, "factor_plot"),
        )
        self.assertNotIn("horizon", result.provenance["parameters"])
        self.assertEqual(result.provenance["parameters"]["groups"], 3)
        warnings = "".join(result.warnings)
        for phrase in ["6 只", "重叠", "毛收益", "Newey-West"]:
            self.assertIn(phrase, warnings)

        scalar = self._invoke("compare_factors", dataset_id=self.dataset, horizon=5)
        self.assertEqual(scalar.status, "success", scalar.error)
        self.assertEqual(scalar.metrics["n_days"], result.metrics["momentum_5d_n_days"])
        for name in ("momentum", "low_volatility"):
            for field in ("ic", "rank_ic", "spread", "group_2"):
                self.assertAlmostEqual(
                    scalar.metrics[f"{name}_{field}"],
                    result.metrics[f"{name}_5d_{field}"],
                )


    def test_short_series_has_no_hac_claim(self) -> None:
        """With a single effective date preserve IC and emit a missing t statistic."""
        result = self._invoke(
            "compare_factors",
            dataset_id=self.dataset,
            horizons=[10],
            start=START,
            end=DATES[30].date().isoformat(),
        )
        self.assertEqual(result.status, "success", result.error)
        self.assertEqual(result.metrics["momentum_10d_n_days"], 1)
        self.assertIsNone(result.metrics["momentum_10d_ic_nw_t"])
        self.assertIn("不可用", "".join(result.warnings))


    @unittest.skipUnless(DATABASE.is_file(), "需要本地 DuckDB 行情")
    def test_six_stock_study(self) -> None:
        """Compare forecasts and independently attribute equal-weight volatility."""
        from tests.factor_oracle import verify_factors

        frozen = self._invoke(
            "prepare_dataset",
            universe=SYMBOLS,
            start="2023-01-03",
            end="2025-12-31",
            warmup=20,
        )
        dataset = self._reference(frozen, "prices")
        result = self._invoke(
            "compare_factors",
            dataset_id=dataset,
            horizons=HORIZONS,
            include_composite=True,
        )
        attribution = self._invoke("risk_attribution", dataset_id=dataset)
        for study, name in ((result, "factor_plot"), (attribution, "risk_plot")):
            content, extension = self.context.read_file(self._reference(study, name))
            self.assertEqual(extension, "png")
            self.assertTrue(content.startswith(b"\x89PNG\r\n\x1a\n"))

        results = [item.model_dump() for item in (frozen, result, attribution)]
        reply = {"tasks": [{"results": results}]}
        audit = verify_factors(reply, self.context)
        self.assertEqual(len(audit["rows"]), 9)
        results[1]["metrics"]["composite_5d_ic"] += 0.01
        with self.assertRaisesRegex(AssertionError, "composite_5d_ic"):
            verify_factors(reply, self.context)
