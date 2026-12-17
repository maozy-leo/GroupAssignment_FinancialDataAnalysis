"""Reject inconsistent evidence produced during an otherwise successful experiment."""

import unittest

import numpy as np
import pandas as pd

from financial_core import predict
from financial_core.events import _summarize
from orchestration.assessment import _check_ledger, _check_trades
from orchestration.design import Scope
from orchestration.validation import (
    check_event,
    check_forecast_labels,
    check_prediction,
    check_prediction_splits,
)
from research_tools import RESEARCH_REGISTRY, MemoryContext, ToolRequest


def _quotes() -> pd.DataFrame:
    """Produce synthetic quotes for a strategy and a prediction study.

    Returns:
        A single stock's daily prices and volume with shape [200 sessions, fields].
    """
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
    """Validate the same ledger, prediction and event evidence as the Reviewer Agent."""

    def test_trade_and_equity_reconciliation(self) -> None:
        """Check the full ledger against trade receipts before rejecting altered rows."""
        prices = _quotes()
        prices["is_evaluation"] = prices["date"].ge("2024-05-01")
        context = MemoryContext(prices)
        request = ToolRequest(
            tool="backtest_strategy",
            run_id="review",
            task_id="study",
            inputs={
                "dataset_id": "prices",
                "parameters": {"fast": 2, "slow": 5},
                "oos_start": "2024-08-01",
            },
        )
        result = RESEARCH_REGISTRY.invoke(request, context)
        self.assertEqual(result.status, "success", result.error)
        references = {ref.type: ref.id for ref in result.artifacts}
        ledger = context.read_table(references["equity_curve"])
        trades = context.read_table(references["trades"])
        receipt = result.model_dump(mode="json")
        _check_ledger(ledger, result.metrics)
        _check_trades(trades, receipt, ledger)

        for column, value, message in (
            ("cost", ledger.loc[0, "cost"] + 0.1, "逐日费用"),
            ("turnover", ledger.loc[0, "turnover"] + 0.1, "逐日换手"),
            ("segment", "OOS", "样本分段"),
        ):
            corrupted = ledger.copy()
            corrupted.loc[0, column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, message):
                _check_trades(trades, receipt, corrupted)

        for column, value in (("equity", 2.0), ("signal_date", ledger.loc[0, "date"])):
            corrupted = ledger.copy()
            corrupted.loc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                _check_ledger(corrupted, result.metrics)


    def test_custom_forecast_uses_real_trading_sessions(self) -> None:
        """Require every requested horizon and reject maturity on the first test day."""
        scope = Scope(start="2024-01-08", end="2024-01-31", horizons=[1, 2])
        header = b"horizon,train_end_date,test_start_date\n"
        first = b"1,2024-01-04,2024-01-08\n"
        second = b"2,2024-01-03,2024-01-08\n"
        check_prediction_splits(scope, _quotes(), header + first + second)
        with self.assertRaisesRegex(ValueError, "期限"):
            check_prediction_splits(scope, _quotes(), header + first)
        for last_day in (b"2024-01-04", b"2024-01-05", b"2024-01-06"):
            with self.subTest(date=last_day), self.assertRaises(ValueError):
                invalid = second.replace(b"2024-01-03", last_day)
                check_prediction_splits(scope, _quotes(), header + first + invalid)


    def test_custom_forecast_labels_have_matured_at_scoring_time(self) -> None:
        """Allow realization at the sample cutoff and reject missing or altered outcomes."""
        prices = _quotes()
        scope = Scope(start="2024-01-02", end="2024-01-08", horizon=2)
        header = b"date,y_true\n"
        valid = header + b"2024-01-04,1\n"
        note = check_forecast_labels(scope, prices, valid)
        self.assertIn("最晚兑现日 2024-01-08", note)
        for record in (b"2024-01-04,0", b"2024-01-05,1", b"2024-01-06,1"):
            with self.subTest(row=record), self.assertRaises(ValueError):
                check_forecast_labels(scope, prices, header + record)


    def test_leaking_forecast(self) -> None:
        """Require training labels to mature strictly before each test block."""
        scope = Scope(
            universe=["600519.SH"],
            start="2024-01-02",
            end="2024-09-01",
        )
        prices = _quotes()
        output = predict(prices, scope.start, scope.end)
        self.assertTrue(check_prediction(scope, prices, output))
        folds = output["folds"]
        folds.loc[0, "train_label_end"] = folds.loc[0, "test_start_date"]
        with self.assertRaisesRegex(ValueError, "训练标签"):
            check_prediction(scope, prices, output)


    def test_incomplete_event(self) -> None:
        """Reject missing sessions in an accepted event observation window."""
        scope = Scope(
            start="2024-01-02",
            end="2024-01-03",
            window=1,
        )
        daily = pd.DataFrame(
            {
                "event_date": pd.Timestamp(scope.start),
                "symbol": "600519.SH",
                "industry": "A",
                "date": pd.to_datetime([scope.start, scope.end]),
                "relative_day": [0, 1],
                "stock_return": [-0.03, 0.01],
                "peer_count": [2, 3],
                "peer_sum": [0.02, -0.01],
            }
        )
        event = _summarize(daily, scope.window)
        self.assertTrue(check_event(scope, event))
        event["observations"] = event["observations"].iloc[:1]
        with self.assertRaisesRegex(ValueError, "观察窗"):
            check_event(scope, event)
