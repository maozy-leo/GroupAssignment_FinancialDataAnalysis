"""Protect controlled reruns from silent changes in dates, methods and tool inputs."""

from unittest import TestCase
from unittest.mock import Mock, patch

from orchestration.design import Design, PlannerAgent, Scope
from orchestration.operators import Assignment, Composition, Step, ToolAgent, _inputs
from research_tools import RESEARCH_REGISTRY
from workspace.artifacts import ArtifactContext


BASE = Scope(
    universe=["600519.SH", "000858.SZ", "600036.SH", "601318.SH"],
    start="2023-01-03",
    end="2025-12-31",
)


class ParameterRevisionTests(TestCase):
    """Pass short follow-ups through the planner, tool selector and L2 schema."""

    def setUp(self) -> None:
        """Freeze market coverage and isolate parameter revisions from external models."""
        self.enterContext(patch("orchestration.design._symbols", return_value=[]))
        market = self.enterContext(patch("orchestration.design.MarketDataStore"))
        market.return_value.inspect.return_value = {"end": "2026-12-16"}
        self.model = Mock()
        self.model.decide.return_value = None
        self.planner = PlannerAgent(self.model)


    def _revise(self, previous: Design, text: str, **changes: object) -> Design:
        """Check that only requested fields change and no research branch is lost.

        Args:
            previous: Completed initial plan.
            text: Subsequent research question.
            changes: Expected replacement fields on the original scope.

        Returns:
            Updated, validated design.
        """
        original = previous.model_dump()
        design, _ = self.planner.plan(text, original)
        self.assertEqual(design.scope, previous.scope.model_copy(update=changes))
        self.assertEqual(design.tasks, previous.tasks)
        self.assertEqual(previous.model_dump(), original)
        return design


    def _requests(self, design: Design, method: str) -> list[dict]:
        """Resolve the requested method against a frozen input reference.

        Args:
            design: Revised graph with the expected analysis task.
            method: Name of the registered L2 operation to inspect.

        Returns:
            All matching calls validated against the registered tool schema.
        """
        context = Mock(spec=ArtifactContext)
        context.refs = {"prices": {"id": "frozen", "type": "prices"}}
        agent = ToolAgent(self.model)
        requests = []
        for task in design.tasks:
            if task.agent != "Tool":
                continue
            job = Assignment(
                run_id="run",
                task_id=task.id,
                task=task,
                question="按修订后的条件重新运行",
                design=design,
                context=context,
            )
            for step in agent.select(job):
                if step.tool == method:
                    params = _inputs(job, step)
                    RESEARCH_REGISTRY[method].model.model_validate(params)
                    requests.append(params)
        self.assertTrue(requests, method)
        return requests


    def test_allocation_cap_and_cutoff_are_independent(self) -> None:
        """Reject a stale planner proposal that would silently drop the holdout."""
        scope = BASE.model_copy(update={"max_weight": 0.25, "oos_start": "2025-01-02"})
        first = self.planner.compose(scope, ["allocation"], "组合配置")
        self.model.decide.return_value = self.planner.compose(BASE, ["allocation"], "组合配置")
        capped = self._revise(first, "仅把单股上限改为 35%，其他条件不变，重新评估", max_weight=0.35)
        for text in ("把样本外起点改为 2024-07-01", "从 2024-07-01 开始作为样本外"):
            with self.subTest(text=text):
                split = self._revise(capped, text, oos_start="2024-07-01")
                params = self._requests(split, "evaluate_allocation")[0]
                self.assertEqual(params["max_weight"], 0.35)
                self.assertEqual(params["oos_start"], "2024-07-01")


    def test_did_intervention_date_preserves_training_interval(self) -> None:
        """The new intervention date cannot consume either experiment boundary."""
        scope = BASE.model_copy(update={
            "treated_symbols": BASE.universe[:2],
            "intervention_date": "2024-07-01",
        })
        first = self.planner.compose(scope, ["did"], "模拟双重差分")
        revised = self._revise(
            first,
            "把干预日改为 2024-09-02，其他条件不变，重新运行。处理组、对照组和样本期均沿用原设定。",
            intervention_date="2024-09-02",
        )
        params = self._requests(revised, "estimate_did")[0]
        self.assertEqual(params["intervention_date"], "2024-09-02")
        self.assertEqual(params["treated_symbols"], BASE.universe[:2])


    def test_prediction_grid_replaced_by_single_period(self) -> None:
        """Ensure each requested horizon is trained exactly once on every revision."""
        scope = BASE.model_copy(update={
            "universe": BASE.universe[:1],
            "horizon": 1,
            "horizons": [1, 5, 10],
        })
        first = self.planner.compose(scope, ["prediction"], "量价预测")
        grid = self._revise(
            first,
            "保持其他条件不变，把预测期改为 3、10、20 个交易日，重新预测",
            horizon=3,
            horizons=[3, 10, 20],
        )
        single = self._revise(
            grid,
            "把预测期改成 7 个交易日",
            horizon=7,
            horizons=[7],
        )
        for plan in (grid, single):
            inputs = self._requests(plan, "train_predictor")
            self.assertEqual([item["horizon"] for item in inputs], plan.scope.horizons)


    def test_replacing_classifier_and_horizon_survives_later_reruns(self) -> None:
        """Disallow a silent logistic regression fallback after a method change."""
        scope = BASE.model_copy(update={"universe": BASE.universe[:1], "horizons": [5]})
        first = self.planner.compose(scope, ["prediction"], "量价逻辑回归预测")
        original = first.model_dump()
        text = "把预测期改为未来10个交易日，模型改用随机森林，其他条件不变。"
        for proposal in (None, first, self.planner.compose(scope, ["custom"], text)):
            with self.subTest(proposal=proposal):
                self.model.decide.return_value = proposal
                plan, _ = self.planner.plan(text, original)
                self.assertEqual(plan.scope.horizons, [10])
                self.assertEqual(plan.tasks[-1].objective, "custom")
                self.assertEqual(plan.tasks[-1].custom_predictor, "随机森林")
                self.assertEqual(original, first.model_dump())

        self.model.decide.return_value = first
        revised = self._revise(plan, "预测期改为7个交易日", horizon=7, horizons=[7])
        self.model.decide.return_value = None
        restored, _ = self.planner.plan("模型换成逻辑回归", revised.model_dump())
        self.assertIsNone(restored.tasks[-1].custom_predictor)
        self.assertEqual(self._requests(restored, "train_predictor")[0]["horizon"], 7)


    def test_custom_classifier_excludes_incompatible_builtin(self) -> None:
        """A missing tool decision cannot authorize code or a different classifier."""
        scope = BASE.model_copy(update={"universe": BASE.universe[:1]})
        first = self.planner.compose(scope, ["prediction"], "量价逻辑回归预测")
        text = "模型改用随机森林"
        plan, _ = self.planner.plan(text, first.model_dump())
        job = Assignment(
            run_id="run",
            task_id=plan.tasks[-1].id,
            task=plan.tasks[-1],
            question=text,
            design=plan,
            context=Mock(spec=ArtifactContext),
        )
        agent = ToolAgent(self.model)
        with self.assertRaisesRegex(ValueError, "随机森林"):
            agent.select(job)
        catalog = self.model.decide.call_args.args[2]["tools"]
        self.assertNotIn("train_predictor", {item["name"] for item in catalog})
        self.model.decide.return_value = Composition(steps=[Step(tool="train_predictor")])
        with self.assertRaisesRegex(ValueError, "超出当前研究范围"):
            agent.select(job)
        self.model.decide.return_value = Composition(steps=[])
        self.assertEqual(agent.select(job), [])


    def test_factor_history_and_forecast_are_distinct(self) -> None:
        """A changed factor window must not replace attribution with a classifier."""
        scope = BASE.model_copy(update={
            "factor": "momentum",
            "horizon": 1,
            "horizons": [1, 5, 10],
            "include_composite": True,
        })
        first = self.planner.compose(scope, ["factors", "attribution"], "因子研究和风险归因")
        self.model.decide.return_value = self.planner.compose(BASE, ["prediction"], "训练分类器")
        revised = self._revise(first, "因子回看窗口改为 60 个交易日，重新预测", lookback=60)
        params = self._requests(revised, "compare_factors")[0]
        self.assertEqual(params["lookback"], 60)
        self.assertEqual(params["horizons"], [1, 5, 10])


    def test_strategy_settings_reach_every_branch(self) -> None:
        """Apply the same holdout date and exposure cap to every comparison arm."""
        initial = self.planner.compose(BASE, ["backtest", "comparison", "costs"], "比较策略")
        revised = self._revise(
            initial,
            "样本外起始日改为 2024-09-02，单股上限改为 35%，其余不变",
            oos_start="2024-09-02",
            max_weight=0.35,
        )
        for method in ("backtest_strategy", "compare_strategies", "transaction_cost_test"):
            for params in self._requests(revised, method):
                self.assertEqual(params["oos_start"], "2024-09-02")
                self.assertEqual(params["execution"]["max_weight"], 0.35)
