"""Check the public callable tool protocol, schema validation and real calculation chains."""

import unittest

import numpy as np
import pandas as pd

from FinalProject.agents.tools import ToolContext, execute_tool, list_financial_tools
from FinalProject.contracts import ResearchError, preset, validate_result


def artifact(result: dict, schema: str) -> str:
    """Find the registered artifact ID by its declared versioned schema."""
    return next(item["artifact_id"] for item in result["artifacts"] if item["schema"] == schema)


class RegisteredToolTests(unittest.TestCase):
    """Exercise registered single-tool calls, independent of task presets' orchestration."""

    def setUp(self) -> None:
        generator = np.random.default_rng(23)
        self.dates = pd.bdate_range("2024-01-02", periods=250)
        self.assets = ["510050.SH", "511520.SH", "600036.SH"]
        changes = generator.normal(0.0003, 0.01, size=(len(self.dates), len(self.assets)))
        self.prices = pd.DataFrame(
            100 * np.exp(changes.cumsum(axis=0)),
            columns=self.assets,
            index=self.dates,
        )
        self.request = preset("strategy_backtest")
        self.request.update(start=str(self.dates[160].date()), end=str(self.dates[-1].date()))
        self.ctx = ToolContext(self.request, {"px": self.prices.iloc[:, :1]})

    def call(self, name: str, arguments: dict) -> dict:
        result = execute_tool(name, arguments, self.ctx)
        validate_result(result)
        for item in result["artifacts"]:
            self.assertIn(item["artifact_id"], self.ctx.artifacts)
        return result

    def test_rule_signal_to_performance_and_comparison(self) -> None:
        names = {entry["name"] for entry in list_financial_tools()}
        self.assertEqual(len(names), 13)
        first = self.call("market_summary", {"prices_artifact_id": "px"})
        self.assertIn("annual_vol", first["metrics"])
        ledgers = []
        for fast in [5, 15]:
            rule = self.call(
                "generate_rule_signals", {"prices_artifact_id": "px", "fast_window": fast}
            )
            weights = self.call(
                "build_target_weights", {"signals_artifact_id": artifact(rule, "signals.v1")}
            )
            simulation = self.call(
                "run_backtest",
                {
                    "prices_artifact_id": "px",
                    "strategy_id": f"ma_{fast}",
                    "targets_artifact_id": artifact(weights, "target_matrix.v1"),
                },
            )
            ledgers.append(artifact(simulation, "nav.v1"))
        comparison = self.call("compare_backtests", {"nav_artifact_ids": ledgers})
        self.assertEqual(comparison["metrics"]["strategies"], 2)
        self.assertTrue(ledgers[0] != ledgers[1])

    def test_point_in_time_and_validation(self) -> None:
        with self.assertRaises(ResearchError):
            self.call("generate_rule_signals", {"prices_artifact_id": "other_run"})
        with self.assertRaises(ResearchError):
            self.call("market_summary", {"prices_artifact_id": "px", "unregistered": True})
        with self.assertRaises(ResearchError):
            self.call("market_summary", {"prices_artifact_id": "px", "as_of": "2099-01-01"})

        signal = self.call(
            "generate_rule_signals",
            {
                "prices_artifact_id": "px",
                "as_of": str(self.dates[182].date()),
            },
        )
        table = self.ctx.table(artifact(signal, "signals.v1"))
        self.assertEqual(table.date.max(), self.dates[182])

    def test_forecast_pipeline_and_ml(self) -> None:
        diagnosis = self.call("diagnose_series", {"prices_artifact_id": "px"})
        self.assertIn("return_adf_p", diagnosis["metrics"])
        forecasts = self.call("forecast_series", {"prices_artifact_id": "px"})
        evaluated = self.call(
            "evaluate_forecast", {"forecasts_artifact_id": artifact(forecasts, "forecasts.v1")}
        )
        self.assertTrue(0 <= evaluated["metrics"]["garch_coverage"] <= 1)
        model = self.call("train_predict_walk_forward", {"prices_artifact_id": "px"})
        self.assertIn("auc", model["metrics"])
        weights = self.call(
            "build_target_weights", {"signals_artifact_id": artifact(model, "predictions.v1")}
        )
        matrix = self.ctx.table(artifact(weights, "target_matrix.v1"))
        self.assertEqual(set(matrix.iloc[:, 0].unique()), {0.0, 1.0})

    def test_rate_forecast_causality_and_random_walk(self) -> None:
        # A negative level remains a valid rate. Each test observation is a decimal yield.
        changes = np.random.default_rng(3).normal(0, 0.00015, len(self.dates))
        series = pd.DataFrame({"CN_GOV_10Y": -0.004 + changes.cumsum()}, index=self.dates)
        self.ctx.artifacts["gov10"] = series
        args = {
            "model_family": "rate_levels",
            "series_artifact_id": "gov10",
            "forecast_horizon": 5,
            "lookback_bars": 40,
            "interval_level": 0.9,
        }
        result = self.call("forecast_series", args)
        paths = self.ctx.table(artifact(result, "forecasts.v1"))
        scores = self.ctx.table(artifact(result, "coverage.v1"))
        forecast_date = self.dates[185]
        sample = paths[(paths["as_of"] == forecast_date) & (paths["model"] == "random_walk")].iloc[
            0
        ]
        self.assertEqual(sample.date, self.dates[190])
        self.assertAlmostEqual(sample.point_forecast, series.iloc[185, 0])
        self.assertAlmostEqual(sample.actual, series.iloc[190, 0])
        self.assertTrue((scores.observations == 90).all())
        np.testing.assert_allclose(scores.rmse_bps, scores.rmse * 10000)
        rw = scores.set_index("model").loc["random_walk"]
        actual_returns = series.iloc[160:250, 0].to_numpy() - series.iloc[155:245, 0].to_numpy()
        self.assertAlmostEqual(rw.rmse_bps, np.sqrt(np.mean(actual_returns**2)) * 10000)

        series.iloc[186:, 0] += 0.1
        changed = self.call("forecast_series", args)
        revised = self.ctx.table(artifact(changed, "forecasts.v1"))
        before = paths.loc[paths.as_of <= forecast_date, ["point_forecast", "lower", "upper"]]
        after = revised.loc[revised.as_of <= forecast_date, ["point_forecast", "lower", "upper"]]
        np.testing.assert_allclose(before, after)
        with self.assertRaises(ResearchError):
            self.call(
                "forecast_series", {"model_family": "rate_levels", "prices_artifact_id": "px"}
            )

    def test_portfolio_and_factor_tools(self) -> None:
        request = preset("portfolio_comparison")
        request.update(
            {
                "start": self.request["start"],
                "end": self.request["end"],
                "instruments": self.assets,
                "frequency": "daily",
            }
        )
        request["parameters"]["max_weight"] = 0.6
        self.ctx = ToolContext(
            request,
            {
                "panel": self.prices,
                "returns": self.prices.pct_change().dropna(),
                "market": self.prices.mean(axis=1).to_frame("market"),
            },
        )
        optimized = self.call("optimize_portfolio", {"returns_artifact_id": "returns"})
        risk = self.call(
            "analyze_portfolio_risk",
            {
                "prices_artifact_id": "panel",
                "benchmark_artifact_id": "market",
                "weights_artifact_id": artifact(optimized, "portfolio_weights.v1"),
            },
        )
        components = self.ctx.table(artifact(risk, "risk_contributions.v1"))
        self.assertAlmostEqual(components.risk_share.sum(), 1)
        targets = self.call("generate_allocation_targets", {"prices_artifact_id": "panel"})
        matrix = self.ctx.table(artifact(targets, "target_matrix.v1"))
        np.testing.assert_allclose(matrix.sum(axis=1), 1)
        rank = self.call("evaluate_factor", {"prices_artifact_id": "panel", "groups": 3})
        self.assertGreater(rank["metrics"]["observations"], 0)
        self.assertTrue(-1 <= rank["metrics"]["mean_rank_ic"] <= 1)


if __name__ == "__main__":
    unittest.main()
