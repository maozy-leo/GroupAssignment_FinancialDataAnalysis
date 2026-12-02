"""Regression tests for explicit low/high-value selection and stable ties."""

import unittest

import numpy as np
import pandas as pd

from StockResearch.research_schema import ordered_nodes
from StockResearch.strategies import strategy_weights


def strategy_params(**overrides: str) -> dict:
    """Resolve engine defaults exactly as a persisted user graph would."""
    plan = {
        "name": "排序语义",
        "nodes": [
            {
                "id": "scores",
                "tool": "signal",
                "inputs": {"prices": "market"},
                "params": {"method": "momentum"},
            },
            {
                "id": "weights",
                "tool": "strategy",
                "inputs": {"prices": "market", "score": "scores"},
                "params": {"top_k": 2, "max_weight": 0.5, "frequency": "daily", **overrides},
            },
        ],
    }
    return ordered_nodes(plan)[-1]["params"]


class StrategyOrderTests(unittest.TestCase):
    def test_lowest_values_ties_and_missing_observations(self) -> None:
        dates = pd.date_range("2025-01-06", periods=3)
        symbols = ["600519.SH", "000333.SZ", "600036.SH", "000858.SZ"]
        scores = pd.DataFrame(
            [[1.0, 1.0, 0.9, 3.0], [np.nan, 2.0, 1.1, 0.5], [np.nan] * 4],
            index=dates,
            columns=symbols,
        )
        prices = pd.DataFrame(10.0, index=dates, columns=symbols)
        weights, details = strategy_weights(
            prices,
            scores,
            None,
            "2025-01-06",
            strategy_params(direction="ascending"),
        )
        np.testing.assert_array_equal(weights.iloc[0], [0.0, 0.5, 0.5, 0.0])
        np.testing.assert_array_equal(weights.iloc[1], [0.0, 0.0, 0.5, 0.5])
        self.assertEqual(weights.iloc[2].sum(), 0.0)
        first_day = details["decisions"].loc[lambda rows: rows.date == dates[0]].set_index("symbol")
        self.assertEqual(first_day.at["000333.SZ", "selection_rank"], 2)
        self.assertEqual(first_day.at["600519.SH", "selection_rank"], 3)
        # Incoming symbol order cannot change which tied stock gets the final slot.
        shuffled, _ = strategy_weights(
            prices[symbols[::-1]],
            scores[symbols[::-1]],
            None,
            "2025-01-06",
            strategy_params(direction="ascending"),
        )
        pd.testing.assert_frame_equal(shuffled[symbols], weights)

    def test_legacy_graph_still_chooses_highest_scores(self) -> None:
        legacy = strategy_params()
        self.assertEqual(legacy["direction"], "descending")
        dates = pd.date_range("2025-01-06", periods=2)
        scores = pd.DataFrame([[0.9, 2.2, 3.3]] * 2, index=dates, columns=["a", "b", "c"])
        prices = pd.DataFrame(10.0, index=dates, columns=scores.columns)
        weights, _ = strategy_weights(
            prices,
            scores,
            None,
            "2025-01-06",
            legacy,
        )
        np.testing.assert_array_equal(weights.iloc[0], [0.0, 0.5, 0.5])

    def test_ascending_raw_multiple_cannot_raise_expensive_stock_weights(self) -> None:
        with self.assertRaises(ValueError):
            strategy_params(direction="ascending", mode="proportional")
