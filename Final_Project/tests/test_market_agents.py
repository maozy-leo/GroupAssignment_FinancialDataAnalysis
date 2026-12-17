"""Offline regression coverage for Agent routing, evidence checks and report labels."""

from unittest import TestCase
from unittest.mock import patch

from notebooks.offline import Study, etf_prices
from orchestration.design import PlannerAgent, Scope, Step, _bind_scope, _study_options
from orchestration.market_plans import MARKET_METHODS, market_steps
from orchestration.market_validation import check_market_study
from orchestration.model import Model
from orchestration.operators import _capability, _expand_route
from orchestration.report_tables import comparison_note, method_label
from research_tools import RESEARCH_REGISTRY


class MethodRoutingTests(TestCase):
    """Verify that session windows, horizons, and weight restrictions are separate."""

    def setUp(self) -> None:
        self.scope = Scope(
            universe=["600519.SH"],
            start="2021-01-01",
            end="2026-12-11",
            oos_start="2024-01-01",
        )


    def test_method_bindings(self) -> None:
        """The model controls estimation windows but never the frozen price grant."""
        manifest = {item["name"]: _capability(item) for item in RESEARCH_REGISTRY.catalog()}
        self.assertTrue(MARKET_METHODS <= manifest.keys())
        for tool in MARKET_METHODS:
            self.assertTrue({"start", "end", "dataset_id", "universe"} <= set(manifest[tool]["automatic"]))
        self.assertIn("window", manifest["forecast_ar"]["inputs"])
        self.assertIn("oos_start", manifest["forecast_ar"]["automatic"])
        self.assertIn("max_weight", manifest["efficient_frontier"]["automatic"])
        self.assertIn("GroupCap", manifest["efficient_frontier"]["definitions"])
        with self.assertRaisesRegex(ValueError, "冻结"):
            _expand_route(self.scope, [Step(tool="forecast_ar", inputs={"dataset_id": "outside"})])


    def test_forecast_window_is_not_event_window(self) -> None:
        """504 sessions must not overflow the event or factor settings."""
        question = "做时序诊断、AR(3) 和 GARCH 预测，回看504日，每42日重估，99% VaR"
        settings = _study_options(question)
        self.assertNotIn("lookback", settings)
        self.assertNotIn("horizons", settings)
        scope = _bind_scope(question, self.scope, {"window": 504, "lookback": 504})
        methods = market_steps(question, scope.universe)
        route = [Step(tool=name, inputs=inputs) for name, inputs in methods]
        _, ar, volatility = _expand_route(scope, route)
        self.assertEqual(ar.inputs, {"lags": 3, "window": 504})
        self.assertEqual(volatility.inputs, {"window": 504, "refit_every": 42, "confidence": 0.99})


    def test_rolling_scenarios(self) -> None:
        """Arbitrary trading intervals do not overwrite the legacy weekly schedule."""
        question = "滚动配置，回看252日，每21日调仓成本10bp，每63日调仓成本30bp"
        scope = _bind_scope(question, self.scope, {"rebalance": "every_21_days"})
        self.assertEqual(scope.rebalance, self.scope.rebalance)
        calls = market_steps(question, [])
        intervals = [(p["rebalance_days"], p["cost_bps"]) for _, p in calls]
        self.assertEqual(intervals, [(21, 10), (63, 30)])
        self.assertNotEqual(method_label(*calls[0]), method_label(*calls[1]))


    def test_group_limits_and_dual_regression(self) -> None:
        """Both regression directions and named basket constraints survive routing."""
        codes = ["600036.SH", "601318.SH"]
        legs = market_steps("双向协整", codes)
        self.assertEqual([p["dependent"] for _, p in legs], codes)
        question = (
            "均值方差优化，单股下限2%，600036.SH 与 601318.SH 合计上限25%，"
            "同时计算无门槛方案、年化收益下限8%的方案和11点有效前沿"
        )
        grid, minimum, target = market_steps(question, codes + ["600519.SH", "000858.SZ"])
        self.assertEqual(grid[1]["points"], 11)
        self.assertNotIn("target_return", minimum[1])
        self.assertEqual(target[1]["target_return"], 0.08)
        for _, params in (grid, minimum, target):
            self.assertEqual(params["min_weight"], 0.02)
            self.assertEqual(params["group_caps"], [{"symbols": codes, "cap": 0.25}])


    def test_tree_followup_and_horizon_grid(self) -> None:
        """Change classifiers without silently selecting custom Python or a different target."""
        planner = PlannerAgent(Model())
        previous = planner.compose(self.scope, ["prediction"], "逻辑回归")
        with (
            patch("orchestration.design._symbols", return_value=[]),
            patch("orchestration.design.MarketDataStore.inspect", return_value={"end": self.scope.end}),
        ):
            revised = planner.plan("模型改用随机森林，预测未来1、10日涨跌", previous.model_dump())
        node = revised.tasks[-1]
        self.assertIsNone(node.custom_predictor)
        steps = _expand_route(revised.scope, node.route)
        self.assertEqual([step.inputs["horizon"] for step in steps], [1, 10])
        self.assertTrue(all(step.inputs["models"] == ["random_forest"] for step in steps))


class MarketEvidenceTests(TestCase):
    """Test local rejection of altered evidence before a model can approve it."""

    def test_calibration_review(self) -> None:
        """Confirm label checks and reject incorrect calibration summaries."""
        prices = etf_prices().head(435).copy()
        prices["is_evaluation"] = prices.index >= 260
        lab = Study(prices)
        call = lab.run("tree_probability_calibration", dataset_id="prices", n_estimators=4)
        record = call.model_dump()
        refs = {item.type: item.id for item in call.artifacts}
        self.assertIn("标签", check_market_study(record, refs, lab))
        record["metrics"]["calibrated_ece"] += 0.01
        with self.assertRaisesRegex(ValueError, "校准误差"):
            check_market_study(record, refs, lab)


    def test_opposing_directions(self) -> None:
        """Report the independent differences against both training controls."""
        note = comparison_note("tree_probability_calibration", {
            "calibrated_brier": 0.26,
            "full_brier": 0.25,
            "raw_brier": 0.28,
            "calibrated_ece": 0.11,
            "raw_ece": 0.08,
        })
        for gap in ("-0.02000", "+0.01000", "+0.03000"):
            self.assertIn(gap, note)
