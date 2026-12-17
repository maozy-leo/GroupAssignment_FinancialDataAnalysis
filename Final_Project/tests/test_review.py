"""Reject internally inconsistent evidence even when the workflow completed."""

import unittest

import numpy as np
import pandas as pd

from financial_core import BacktestConfig, backtest, predict
from financial_core.events import _summarize
from orchestration.review import report, review
from research_tools import Plan, Variant


def _quotes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=200),
            "symbol": "600519.SH",
            "adj_close": 12 + np.sin(np.arange(200) / 4),
            "tradable": True,
            "volume": 5000,
        }
    )


class ReviewTests(unittest.TestCase):
    """Validate report provenance and reject tampered inputs from each domain."""

    def test_backtest_and_report(self) -> None:
        prices = _quotes()
        plan = Plan(
            mode="backtest",
            symbol="600519.SH",
            start="2024-05-01",
            end="2024-09-01",
            variants=[Variant(fast=2, slow=5)],
        )
        tables = backtest(
            prices,
            plan.start,
            plan.end,
            BacktestConfig(fast=2, slow=5),
        )
        results = {"data": {"prices": prices}, "ma_2_5": tables}
        record = {
            "run_id": "review_test",
            "plan_mode": "表单",
            "params": plan.model_dump(),
            "tasks": {"ma_2_5": {"metrics": tables["metrics"].iloc[0].to_dict()}},
            "review": review(plan, results),
        }
        text = report(record)
        self.assertIn("ma_2_5/metrics", text)
        self.assertIn(f"{tables['metrics']['total_return'].iloc[0]:.2%}", text)
        with self.assertRaisesRegex(ValueError, "核验"):
            report({**record, "review": []})

        for column in ("cost", "equity", "signal_date", "segment"):
            corrupted = tables["equity"].copy()
            if column == "signal_date":
                corrupted.loc[0, column] = corrupted.loc[0, "date"]
            elif column == "segment":
                corrupted.loc[0, column] = "OOS"
            else:
                corrupted.loc[0, column] += 0.1
            invalid = {**results, "ma_2_5": {**tables, "equity": corrupted}}
            with self.subTest(column=column), self.assertRaises(ValueError):
                review(plan, invalid)

    def test_leaking_forecast(self) -> None:
        plan = Plan(
            mode="predict",
            symbol="600519.SH",
            start="2024-01-02",
            end="2024-09-01",
        )
        prices = _quotes()
        output = predict(prices, plan.start, plan.end)
        results = {"data": {"prices": prices}, "predict": output}
        self.assertTrue(review(plan, results))
        folds = output["folds"]
        folds.loc[0, "train_label_end"] = folds.loc[0, "test_start_date"]
        with self.assertRaisesRegex(ValueError, "训练标签"):
            review(plan, results)

    def test_incomplete_event(self) -> None:
        plan = Plan(
            mode="st_enter",
            start="2024-01-02",
            end="2024-01-03",
            window=1,
        )
        daily = pd.DataFrame(
            {
                "event_date": pd.Timestamp(plan.start),
                "symbol": "600519.SH",
                "industry": "A",
                "date": pd.to_datetime([plan.start, plan.end]),
                "relative_day": [0, 1],
                "stock_return": [-0.03, 0.01],
                "peer_count": [2, 3],
                "peer_sum": [0.02, -0.01],
            }
        )
        event = _summarize(daily, plan.window)
        self.assertTrue(review(plan, {"event": event}))
        event["observations"] = event["observations"].iloc[:1]
        with self.assertRaisesRegex(ValueError, "观察窗"):
            review(plan, {"event": event})
