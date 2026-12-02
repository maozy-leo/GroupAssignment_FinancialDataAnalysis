"""Financial protocol, accounting and time-integrity regressions."""

from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np
import pandas as pd

from StockResearch.allocation import _solve
from StockResearch.engine import execute_plan, tool_catalog, validate_plan
from StockResearch.examples import example_plan
from StockResearch.execution import ExecutionMarket, backtest
from StockResearch.research_schema import TOOLS
from StockResearch.signals import transform_panel
from StockResearch.strategies import strategy_weights


def defaults(tool: str) -> dict:
    return {k: v["default"] for k, v in TOOLS[tool]["parameters"]["properties"].items()}


def price_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct repeatable numerical input for unit tests of dates and cash arithmetic."""
    dates = pd.bdate_range("2022-01-03", periods=240)
    symbols = ["600036.SH", "000651.SZ", "600276.SH", "601318.SH"]
    rng = np.random.default_rng(44)
    returns = rng.normal(0.0003, 0.012, size=(len(dates), len(symbols)))
    close = pd.DataFrame(40 * np.exp(returns.cumsum(axis=0)), index=dates, columns=symbols)
    previous = close.shift(1).fillna(40)
    opening = previous * np.exp(returns / 4)
    frames = []
    for symbol in symbols:
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "symbol": symbol,
                    "close": close[symbol],
                    "adj_close": close[symbol],
                    "open": opening[symbol],
                    "adj_open": opening[symbol],
                    "preclose": previous[symbol],
                    "tradable": True,
                    "is_st": False,
                    "volume": 2_000_000,
                    "adj_factor": 1.0,
                }
            ).reset_index(drop=True)
        )
    return close, pd.concat(frames, ignore_index=True)


class ResearchEngineTest(unittest.TestCase):
    def test_graph_typecheck_and_reordering(self) -> None:
        plan = example_plan()
        validate_plan({**plan, "nodes": plan["nodes"][::-1]})
        broken = deepcopy(plan)
        broken["nodes"][0]["inputs"]["prices"] = "portfolio"
        with self.assertRaisesRegex(ValueError, "类型"):
            validate_plan(broken)
        cycle = {
            "name": "cycle",
            "nodes": [
                {"id": "x", "tool": "transform", "inputs": {"signal": "y"}},
                {"id": "y", "tool": "transform", "inputs": {"signal": "x"}},
            ],
        }
        with self.assertRaisesRegex(ValueError, "循环"):
            validate_plan(cycle)
        wrong = deepcopy(plan)
        wrong["nodes"][0]["params"]["window"] = -2
        with self.assertRaisesRegex(ValueError, "参数"):
            validate_plan(wrong)
        independent = tool_catalog()
        independent[0]["description"] = "altered"
        self.assertNotEqual(tool_catalog()[0]["description"], "altered")

    def test_typed_dag_forecast_weights_books_and_ic(self) -> None:
        close, bars = price_fixture()
        plan = example_plan(4)
        result = execute_plan(
            plan,
            close,
            "2022-06-01",
            "2022-11-30",
            bars,
        )
        opt = result["portfolio"]
        self.assertTrue(np.allclose(opt["weights"].groupby("date")["risk_contribution"].sum(), 1))
        self.assertTrue((opt["weights"]["weight"] <= 0.25 + 1e-8).all())
        self.assertTrue((opt["frontier"]["volatility"].diff().dropna() >= -1e-6).all())
        ledger = result["strategy"]
        nav = ledger["nav"].set_index("date")
        invested = ledger["positions"].groupby("date")["market_value"].sum()
        np.testing.assert_allclose(nav["equity"], nav["cash"] + invested)
        self.assertTrue((nav["cash"] >= -1e-6).all())
        trades = ledger["trades"]
        self.assertTrue((trades["signal_date"] < trades["date"]).all())
        self.assertAlmostEqual(trades["fee"].sum(), nav["cost"].sum(), places=7)
        self.assertTrue(
            np.allclose(
                trades["fee"],
                trades[["commission", "stamp_tax", "other_fee", "slippage"]].sum(axis=1),
            )
        )
        self.assertTrue(
            (result["quality"]["ic"]["target_date"] > result["quality"]["ic"]["date"]).all()
        )
        self.assertEqual(len(result["comparison"]["comparison"]), 2)

    def test_model_labels_and_prefix_invariance(self) -> None:
        close, bars = price_fixture()
        plan = example_plan(4)
        plan["nodes"][0]["params"] = {
            "method": "ridge",
            "window": 52,
            "horizon": 5,
            "refit_every": 11,
        }
        cutoff = "2022-09-06"
        short = execute_plan(
            plan,
            close,
            "2022-06-01",
            cutoff,
            bars,
        )
        full = execute_plan(
            plan,
            close,
            "2022-06-01",
            "2022-11-30",
            bars,
        )
        audit = full["forecast"]["fits"]
        self.assertTrue((audit["last_label_date"] <= audit["date"]).all())
        for node, key in (("forecast", "signals"), ("portfolio", "weights"), ("strategy", "nav")):
            actual = full[node][key]
            expected = short[node][key]
            pd.testing.assert_frame_equal(
                expected.reset_index(drop=True),
                actual[actual["date"] <= cutoff].reset_index(drop=True),
            )

    def test_capm_and_garch_are_dated_and_reproducible(self) -> None:
        close, bars = price_fixture()
        nodes = [
            {
                "id": method,
                "tool": "signal",
                "inputs": {"prices": "market"},
                "params": {"method": method, "window": 40, "horizon": 1},
            }
            for method in ("capm", "garch")
        ]
        plan = {"name": "rolling forecasts", "nodes": nodes}
        result = execute_plan(
            plan,
            close,
            "2022-06-01",
            "2022-09-30",
            bars,
        )
        symbol = close.columns[0]
        first = result["capm"]["signals"].query("symbol == @symbol").iloc[0]
        returns = close.pct_change().loc[: first.date].tail(40)
        market = returns.mean(axis=1)
        beta = market.cov(returns[symbol]) / market.var()
        self.assertAlmostEqual(first.value, 0.02 + 0.06 * beta)
        garch = result["garch"]
        fit = garch["fits"].query("symbol == @symbol and date >= '2022-06-01'").iloc[0]
        history = np.log(close[symbol]).diff().loc[: fit.date].tail(40)
        variance = np.mean(history.to_numpy() ** 2)
        for observed in history:
            variance = fit.omega + fit.alpha * observed**2 + fit.beta * variance
        measured = (
            garch["signals"]
            .loc[
                (garch["signals"]["date"] == fit.date) & (garch["signals"]["symbol"] == symbol),
                "value",
            ]
            .iloc[0]
        )
        self.assertAlmostEqual(measured, np.sqrt(252 * variance))

    def test_halt_and_capacity_preserve_cash(self) -> None:
        close, bars = price_fixture()
        symbol = close.columns[0]
        closes = close[[symbol]]
        raw = bars[bars["symbol"] == symbol].copy()
        day = closes.index[21]
        raw.loc[raw["date"] == closes.index[20], "volume"] = 2000
        raw.loc[raw["date"] == closes.index[22], "tradable"] = False
        targets = pd.DataFrame({symbol: [1.0, 0.0]}, index=closes.index[20:22])
        ledger = backtest(
            closes,
            targets,
            ExecutionMarket.from_bars(closes, raw),
            str(day.date()),
            defaults("backtest"),
        )
        self.assertEqual(ledger["trades"]["quantity"].tolist(), [100.0])
        self.assertEqual(
            ledger["orders"]["reason"].tolist(), ["volume_capacity", "suspended_or_missing"]
        )
        self.assertTrue((ledger["nav"]["cash"] > 0).all())

    def test_raw_open_fees_split_and_opening_limit(self) -> None:
        dates = pd.bdate_range("2024-01-02", periods=14)
        symbol = "600036.SH"
        prices = pd.DataFrame({symbol: 10.0}, index=dates)
        raw = pd.DataFrame(
            {
                "date": dates,
                "symbol": symbol,
                "open": 10.0,
                "close": 10.0,
                "preclose": 10.0,
                "adj_factor": 1.0,
                "volume": 1_000_000,
                "is_st": False,
                "tradable": True,
            }
        )
        raw.loc[6, "open"] = 11.0
        raw.loc[9:, ["open", "close", "preclose"]] = 5.0
        raw.loc[9:, "adj_factor"] = 2.0
        targets = pd.DataFrame({symbol: [1.0, 1.0, 0.0]}, index=dates[[5, 6, 10]])
        settings = {
            **defaults("backtest"),
            "initial_capital": 10_000,
            "commission_bps": 0.0,
            "minimum_commission": 0.0,
            "other_fee_bps": 0.0,
            "slippage_bps": 0.0,
        }
        market = ExecutionMarket.from_bars(prices, raw)
        ledger = backtest(
            prices,
            targets,
            market,
            str(dates[6].date()),
            settings,
        )
        traded = ledger["trades"]
        self.assertEqual(traded["date"].tolist(), dates[[7, 11]].tolist())
        self.assertEqual(traded["quantity"].tolist(), [1000, -2000])
        self.assertEqual(traded["fee"].tolist(), [0.0, 5.0])
        self.assertAlmostEqual(ledger["nav"]["equity"].iloc[-1], 9995.0)
        self.assertIn("opening_price_limit", ledger["orders"]["reason"].tolist())

    def test_missing_held_stock_cannot_be_valued_indefinitely(self) -> None:
        prices, bars = price_fixture()
        symbol = prices.columns[0]
        days = prices.index[:27]
        prices = prices.loc[days, [symbol]]
        bars = bars.loc[(bars["symbol"] == symbol) & bars["date"].isin(days[:25])]
        prices.loc[days[25] :, symbol] = np.nan
        market = ExecutionMarket.from_bars(prices, bars)
        targets = pd.DataFrame({symbol: [0.7]}, index=days[[10]])
        with self.assertRaisesRegex(ValueError, f"{days[25].date()}.*{symbol}.*退市"):
            backtest(
                prices,
                targets,
                market,
                str(days[11].date()),
                defaults("backtest"),
            )

        targets.loc[days[23], symbol] = 0
        ledger = backtest(
            prices,
            targets,
            market,
            str(days[11].date()),
            defaults("backtest"),
        )
        self.assertEqual(ledger["nav"]["cash_weight"].iloc[-1], 1)

    def test_minimum_risk_and_equal_risk_reference(self) -> None:
        mean = np.array([0.1, 0.1])
        covariance = np.diag([0.1**2, 0.2**2])
        params = {**defaults("allocate"), "max_weight": 1.0}
        result = _solve(mean, covariance, {**params, "method": "min_variance"})
        np.testing.assert_allclose(result, [0.8, 0.2], atol=1e-4)
        result = _solve(mean, covariance, {**params, "method": "risk_parity"})
        np.testing.assert_allclose(result, [2 / 3, 1 / 3], atol=1e-4)

    def test_rule_weights_caps_cash_gates_and_ties(self) -> None:
        dates = pd.bdate_range("2024-01-02", periods=4)
        symbols = ["600036.SH", "000651.SZ", "600276.SH", "601318.SH"]
        prices = pd.DataFrame(10.0, index=dates, columns=symbols)
        scores = pd.DataFrame(
            [[1, 1, 8, 0], [1, 1, 8, 2], [-1, -1, -2, -1], [1, np.nan, 4, 0]],
            index=dates,
            columns=symbols,
        )
        gate = pd.DataFrame(
            [[1, 1, 1, 1], [np.nan, -1, 0, 0.01], [1, 1, 1, 1], [1, 1, 1, 1]],
            index=dates,
            columns=symbols,
        )
        params = {**defaults("strategy"), "mode": "proportional", "max_weight": 0.5}
        targets, tables = strategy_weights(
            prices,
            scores,
            gate,
            str(dates[1].date()),
            params,
        )
        expected = [
            [0.25, 0.25, 0.5, 0.0],
            [0.0, 0.0, 0.0, 0.5],
            [0.0, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.5, 0.0],
        ]
        np.testing.assert_allclose(targets.to_numpy(), expected)
        np.testing.assert_allclose(tables["diagnostics"]["target_turnover"], [1, 1.5, 0.5, 1])
        np.testing.assert_allclose(tables["diagnostics"]["cash_weight"], [0, 0.5, 1, 0])
        self.assertNotIn("risk_contribution", tables["weights"])
        day_three = tables["decisions"].loc[tables["decisions"]["date"] == dates[2]]
        self.assertFalse(day_three["is_eligible"].any())
        targets, _ = strategy_weights(
            prices,
            scores,
            None,
            str(dates[1].date()),
            {**defaults("strategy"), "top_k": 1},
        )
        self.assertEqual(targets.loc[dates[2], "000651.SZ"], 1)
        isolated = scores.iloc[:, [0]]
        np.testing.assert_allclose(transform_panel(isolated, {"method": "rank"}), 0)

    def test_crossover_trades_after_signal_and_warms_up_in_cash(self) -> None:
        dates = pd.bdate_range("2024-01-02", periods=11)
        symbol = "600036.SH"
        close = pd.DataFrame(
            {symbol: [10.0] * 6 + [10.2, 10.3, 10.1, 10.0, 10.0]},
            index=dates,
        )
        prices = close[symbol]
        opening = prices.shift(1).fillna(10)
        bars = pd.DataFrame(
            {
                "date": dates,
                "symbol": symbol,
                "open": opening,
                "adj_open": opening,
                "close": prices,
                "adj_close": prices,
                "preclose": opening,
                "adj_factor": 1.0,
                "volume": 5_000_000,
                "tradable": True,
                "is_st": False,
            }
        ).reset_index(drop=True)
        score = {
            "id": "cross",
            "tool": "expression",
            "inputs": {"prices": "market"},
            "params": {"formula": "mean(close, 2) - mean(close, 3)"},
        }
        rule = {
            "id": "rules",
            "tool": "strategy",
            "inputs": {"prices": "market", "score": "cross", "gate": "cross"},
            "params": {"frequency": "daily", "top_k": 1},
        }
        ledger = {
            "id": "ledger",
            "tool": "backtest",
            "inputs": {"prices": "market", "weights": "rules"},
        }
        plan = {"name": "均线择时", "nodes": [score, rule, ledger]}
        result = execute_plan(
            plan,
            close,
            str(dates[0].date()),
            str(dates[-1].date()),
            bars,
        )
        weights = result["rules"]["weights"]["weight"].to_list()
        self.assertEqual(weights, [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0])
        trades = result["ledger"]["trades"]
        self.assertEqual(trades["date"].to_list(), [dates[7], dates[9]])
        self.assertEqual(trades["signal_date"].to_list(), [dates[6], dates[8]])
        self.assertEqual(trades["quantity"].sum(), 0)
        self.assertEqual(result["ledger"]["nav"].iloc[-1]["cash_weight"], 1)
        score["params"]["formula"] = "mean(close, 100)"
        cold = execute_plan(
            plan,
            close,
            str(dates[0].date()),
            str(dates[-1].date()),
            bars,
        )
        self.assertTrue(cold["cross"]["signals"].empty)
        self.assertTrue(cold["ledger"]["trades"].empty)
        self.assertTrue(cold["rules"]["weights"]["weight"].eq(0).all())

    def test_panel_vintage_mismatch_rejected(self) -> None:
        close, bars = price_fixture()
        bars.loc[0, "adj_close"] += 2
        with self.assertRaisesRegex(ValueError, "版本"):
            execute_plan(
                example_plan(4),
                close,
                "2022-06-01",
                "2022-10-31",
                bars,
            )
