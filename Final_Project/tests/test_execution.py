"""Check the signal grammar and the boundary of the worker process."""

import subprocess
import sys
import unittest
from unittest.mock import patch

import pandas as pd

from execution import evaluate_signal, lookback
from financial_core import BacktestConfig, backtest


def _history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=8),
            "symbol": "600519.SH",
            "close": 99,
            "adj_close": [1, 2, 3, 1, 1, 2, 2, 3],
            "volume": [10, 10, 12, 11, 8, 12, 4, 7],
            "tradable": True,
        }
    )


class FormulaTests(unittest.TestCase):
    """Prevent unregistered functions and future operators reaching execution."""

    def test_window_requirements(self) -> None:
        self.assertEqual(lookback("mean(close, 20) > mean(close, 120)"), 120)
        self.assertEqual(lookback("lag(mean(volume, 7), 2) < 1.5 * volume"), 9)
        self.assertEqual(lookback("vol(close, 20) < 0.05 and ret(close, 5) > -0.2"), 21)
        self.assertEqual(lookback("ret(lag(close, 3), 10) > 0"), 14)

    def test_invalid_grammar(self) -> None:
        for expression in (
            "close",
            "close.__class__ > 1",
            "close[1] > 0",
            "read_file('prices') > 0",
            "close ** 2 > 0",
            "vol(close, 1) > 0",
            "lag(close, -1) > 0",
            "ret(close, 1000) > 0",
            "lag(close, True) > 0",
            "mean(close, volume) > 0",
            "close > 1e200",
            "close and volume",
            "close > 0 or 1",
            "2 > 1",
            "0 < close < 20",
            "mean(close, 21) > 0\nclose = 3",
        ):
            with self.subTest(formula=expression), self.assertRaises(ValueError):
                lookback(expression)


@unittest.skipIf(sys.platform == "win32", "Worker requires POSIX resource limits.")
class WorkerTests(unittest.TestCase):
    """Run representative signal calculations and reject invalid worker replies."""

    def test_rolling_signal_reproduces_builtin_strategy(self) -> None:
        prices = _history()
        formula = "mean(close, 2) > mean(close, 3)"
        signal = evaluate_signal(prices, formula)
        self.assertEqual(signal["value"].tolist(), [1, 0, 0, 1, 1, 1])
        config = BacktestConfig(fast=2, slow=3)
        result = backtest(
            prices,
            "2024-01-04",
            "2024-01-10",
            config,
            signal,
        )
        reference = backtest(
            prices,
            "2024-01-04",
            "2024-01-10",
            config,
        )
        pd.testing.assert_frame_equal(result["equity"], reference["equity"])

    def test_trailing_and_logical_operators(self) -> None:
        formula = (
            "(ret(close, 2) > 0 and volume > lag(volume, 1)) "
            "or not (vol(close,2) >= 0.01)"
        )
        prices = _history()
        signal = evaluate_signal(prices, formula)
        daily = prices["adj_close"].pct_change()
        mask = (prices["adj_close"].pct_change(2) > 0) & prices["volume"].diff().gt(0)
        expected = mask | daily.rolling(2).std().lt(0.01)
        self.assertEqual(signal["value"].tolist(), expected.iloc[2:].tolist())
        with self.assertRaisesRegex(ValueError, "除零"):
            evaluate_signal(prices, "close / 0 < 10")

    def test_no_raw_code_or_credentials_and_no_false_prefix(self) -> None:
        reply = subprocess.CompletedProcess([], 0, stdout='{"values":[1,1],"prefix":[0]}')
        with patch("execution.subprocess.run", return_value=reply) as process:
            with self.assertRaisesRegex(ValueError, "历史信号"):
                evaluate_signal(_history(), "mean(close, 7) > 0")
        options = process.call_args.kwargs
        self.assertNotIn("600519.SH", options["input"])
        self.assertNotIn("mean(close, 7)", options["input"])
        self.assertEqual(set(options["env"]), {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"})

    def test_timeout_terminates_study(self) -> None:
        with patch("execution.subprocess.run", side_effect=subprocess.TimeoutExpired([], 10)):
            with self.assertRaises(TimeoutError):
                evaluate_signal(_history(), "close > 0")
