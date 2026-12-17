"""Independent checks of the constrained allocation tool's time and risk semantics."""

from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.linalg import hadamard

from financial_core import portfolio
from research_tools import MemoryContext, RESEARCH_REGISTRY, ToolRequest, ToolResult
from tests.allocation_oracle import verify_ledgers


DATES = pd.bdate_range("2024-01-01", periods=28, name="date")
CUTOFF = DATES[20].date().isoformat()
SYMBOLS = pd.Index([f"{index:06}.SZ" for index in range(1, 7)], name="symbol")


def _prices() -> pd.DataFrame:
    """Build orthogonal training returns with different volatilities and a held-out loss.

    Returns:
        Long adjusted prices [28 dates * 6 assets, 5 fields]. Four warmup dates
        precede sixteen training and eight out-of-sample return observations.
    """
    daily = pd.DataFrame(0.0, index=DATES, columns=SYMBOLS)
    # Including the warmup changes the optimal weight of the first stock dramatically.
    daily.iloc[1:4, 0] = [0.5, -0.4, 0.5]
    daily.iloc[4:20] = hadamard(16)[:, 1:7] * np.arange(1, 7) / 100.0
    daily.iloc[20] = -0.10
    daily.iloc[21:] = hadamard(8)[1:, 1:7] * np.arange(6, 0, -1) / 200.0
    close = (1.0 + daily).cumprod() * 100
    quotes = close.stack().rename("adj_close").reset_index()
    return quotes.assign(tradable=True, is_evaluation=quotes["date"] >= DATES[4])


def _invoke(context: MemoryContext, **overrides: object) -> ToolResult:
    """Invoke the public L2 endpoint and check that its result is serializable.

    Args:
        context: An isolated in-memory dataset.
        overrides: Optional replacements for cutoff, dataset or position cap.

    Returns:
        Typed success or failure envelope after its JSON round trip.
    """
    inputs = {"dataset_id": "prices", "oos_start": CUTOFF, "max_weight": 0.25}
    request = ToolRequest(
        tool="evaluate_allocation",
        run_id="allocation",
        task_id="holdout",
        inputs={**inputs, **overrides},
    )
    result = RESEARCH_REGISTRY.invoke(request, context)
    return ToolResult.model_validate_json(result.model_dump_json())


class AllocationTests(TestCase):
    """Exercise the registry with known analytical weights and independent accounting."""

    def test_single_fit_and_held_out_invariance(self) -> None:
        """Exclude warmup and future observations from the sole covariance estimate."""
        quotes = _prices()
        context = MemoryContext(quotes)
        with patch.object(portfolio, "optimize_portfolio", wraps=portfolio.optimize_portfolio) as fit:
            result = _invoke(context)
        self.assertEqual(result.status, "success", result.error)
        fit.assert_called_once()
        training = fit.call_args.args[0]
        self.assertListEqual(training.index.tolist(), DATES[4:20].tolist())
        self.assertEqual(result.metrics["train_days"], 16)
        self.assertEqual(result.metrics["oos_days"], 8)
        self.assertEqual(result.provenance["oos_start"], CUTOFF)

        # For diagonal covariance the free weights are proportional to inverse variance.
        # Four uncapped stocks [4] share the remaining half of the six-stock budget [6].
        inverse: np.ndarray = 1 / np.arange(3, 7) ** 2
        expected: np.ndarray = np.r_[0.25, 0.25, 0.5 * inverse / inverse.sum()]
        observed = [result.metrics[f"{symbol}_weight"] for symbol in SYMBOLS]
        np.testing.assert_allclose(observed, expected, atol=2e-6)

        quotes.loc[quotes["date"] >= DATES[20], "adj_close"] *= 1.05
        shifted = _invoke(MemoryContext(quotes))
        self.assertEqual(shifted.status, "success", shifted.error)
        self.assertEqual(
            shifted.provenance["portfolio_weights"],
            result.provenance["portfolio_weights"],
        )
        self.assertNotEqual(
            shifted.metrics["min_variance_total_return"],
            result.metrics["min_variance_total_return"],
        )


    def test_daily_accounting_and_euler_shares(self) -> None:
        """Recalculate both portfolios from raw prices, including the first held-out return."""
        quotes = _prices()
        context = MemoryContext(quotes)
        result = _invoke(context)
        self.assertEqual(result.status, "success", result.error)
        refs = {entry.type: entry.id for entry in result.artifacts}
        self.assertTrue(context.images[refs["comparison_plot"]].startswith(b"\x89PNG\r\n\x1a\n"))
        tables = {
            ref.type: context.read_table(ref.id)
            for ref in result.artifacts if ref.format == "parquet"
        }
        prices = quotes.pivot(index="date", columns="symbol", values="adj_close")
        held_out = prices.pct_change(fill_method=None).loc[CUTOFF:]
        verify_ledgers(held_out, tables, result.metrics)

        for variant in ("min_variance", "equal_weight"):
            self.assertAlmostEqual(tables["daily_returns"].at[0, variant], -0.1)
            self.assertLessEqual(result.metrics[f"{variant}_max_drawdown"], -0.1 + 1e-12)

        tables["attribution"].loc[0, "risk_share"] += 0.05
        with self.assertRaises(AssertionError):
            verify_ledgers(held_out, tables, result.metrics)


    def test_invalid_boundaries_and_impossible_caps_fail_without_artifacts(self) -> None:
        """Fail closed on invalid splits, unsupported costs or unauthorized snapshots."""
        context = MemoryContext(_prices())
        for overrides, code in (
            ({"oos_start": "2024-02-30"}, "INVALID_INPUT"),
            ({"oos_start": "2023-01-01"}, "INSUFFICIENT_DATA"),
            ({"oos_start": DATES[-1].date().isoformat()}, "INSUFFICIENT_DATA"),
            ({"max_weight": 0.0}, "INVALID_INPUT"),
            ({"max_weight": 0.1}, "INVALID_DATA"),
            ({"commission": 0.001}, "INVALID_INPUT"),
            ({"dataset_id": "ungranted"}, "INVALID_DATA"),
        ):
            with self.subTest(overrides=overrides):
                result = _invoke(context, **overrides)
                self.assertEqual(result.status, "failed")
                self.assertEqual(result.error.code, code)
                self.assertFalse(result.artifacts)
        self.assertFalse(context.images)
