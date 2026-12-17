"""Protect dynamic graph expansion, numerical grids and cross-turn data grants."""

from unittest import TestCase, skipUnless
from unittest.mock import Mock

from financial_core.data import DATABASE
from orchestration.design import (
    Design,
    PlannerAgent,
    Scope,
    Task,
    _expand_industries,
    _local_scope,
    _scope_methods,
)
from orchestration.operators import Assignment, ToolAgent, _inputs
from tests.complex_live import DID, FACTORS, INDUSTRY, PORTFOLIO, PREDICT, REPRICE
from workspace.artifacts import ArtifactContext


class GraphTests(TestCase):
    """Exercise the model's industry template without disk or provider requests."""

    def test_predictive_factor_is_not_a_classifier(self) -> None:
        """Remove an invented prediction branch without suppressing requested training."""
        scope = Scope(
            universe=["600519.SH", "000858.SZ"],
            start="2023-01-03",
            end="2025-12-31",
        )
        plan = PlannerAgent.compose(scope, ["factors", "prediction"], FACTORS)
        plan.tasks.append(Task(
            id="risk",
            objective="risk",
            parents=["data"],
            goal="独立进行等权组合风险归因",
        ))
        corrected = _scope_methods(FACTORS, plan)
        objectives = [node.objective for node in corrected.tasks]
        self.assertEqual(objectives, ["prepare", "factors", "attribution"])
        explicit = _scope_methods(FACTORS + "另做机器学习分类", plan)
        self.assertIn("prediction", [node.objective for node in explicit.tasks])


    def test_industry_graph_and_isolation(self) -> None:
        """Replicate dependencies within each industry while forbidding mixed grants."""
        scope = Scope(
            start="2023-01-03",
            end="2025-12-31",
            industries=["银行", "科技"],
        )
        template = scope.model_copy(update={"industries": [], "universe": ["600519.SH"]})
        base = PlannerAgent.compose(template, ["comparison", "costs"], INDUSTRY)
        base.tasks[-1].parents = [base.tasks[1].id]
        graph = _expand_industries(Design(scope=scope, tasks=base.tasks))
        self.assertEqual(len(graph.tasks), 6)
        self.assertEqual(graph.tasks[5].parents, [graph.tasks[4].id])
        graph.tasks[5].parents.append(graph.tasks[1].id)
        with self.assertRaisesRegex(ValueError, "其他行业"):
            Design.model_validate(graph.model_dump())


    def test_invalid_grids(self) -> None:
        """Refuse ambiguous cost grids, excessive horizons and impossible date splits."""
        for extra in (
            {"cost_multipliers": [1, 1]},
            {"horizons": [1, 5, 5]},
            {"horizons": [0]},
            {"max_weight": 1.5},
            {"oos_start": "2023-01-03"},
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                Scope(start="2023-01-03", end="2025-12-31", **extra)


@skipUnless(DATABASE.is_file(), "需要本地证券名称索引")
class ExplicitRequestTests(TestCase):
    """Verify constraints at the boundary between planning and tool selection."""

    def test_held_scope(self) -> None:
        """Changing slippage should leave every other primary assumption unchanged."""
        first = _local_scope(INDUSTRY, {}, "2026-12-16")
        self.assertEqual(first.industries, ["银行", "医药", "科技"])
        self.assertEqual(first.sample_size, 4)
        self.assertEqual(first.sell_tax, 0.0005)
        self.assertEqual(first.cost_multipliers, [1, 1.5, 2])
        self.assertEqual(first.rebalance, "weekly")
        second = _local_scope(REPRICE, first.model_dump(), "2026-12-16")
        self.assertEqual(second, first.model_copy(update={"slippage": 0.0008}))


    def test_complex_questions(self) -> None:
        """Confirm each numerical and temporal option survives L2 request binding."""
        for query, goal, method in (
            (PORTFOLIO, "allocation", "evaluate_allocation"),
            (DID, "did", "estimate_did"),
            (FACTORS, "factors", "compare_factors"),
            (PREDICT, "prediction", "train_predictor"),
        ):
            with self.subTest(goal=goal):
                scope = _local_scope(query, {}, "2026-12-16")
                design = PlannerAgent.compose(scope, [goal], query)
                context = Mock(spec=ArtifactContext)
                context.refs = {"prices": {"id": "frozen", "type": "prices"}}
                grant = Assignment(
                    run_id="run",
                    task_id="task",
                    task=design.tasks[-1],
                    question=query,
                    design=design,
                    context=context,
                )
                steps = ToolAgent(Mock()).select(grant)
                self.assertEqual(steps[0].tool, method)
                params = _inputs(grant, steps[0])
                self.assertEqual(params["dataset_id"], "frozen")
                if query == FACTORS:
                    self.assertEqual(params["horizons"], [1, 5, 10])
                    self.assertEqual(params["groups"], 3)
                    self.assertTrue(params["include_composite"])
                    self.assertNotIn("horizon", params)
                elif query == PORTFOLIO:
                    self.assertEqual(params["max_weight"], 0.25)
                    self.assertEqual(params["oos_start"], "2025-01-02")
                elif query == DID:
                    self.assertEqual(params["treated_symbols"], ["600519.SH", "000858.SZ"])
                    self.assertEqual(params["intervention_date"], "2024-07-01")
                else:
                    self.assertEqual([step.tool for step in steps], [method, "evaluate_predictor"] * 3)
                    horizons = [_inputs(grant, step)["horizon"] for step in steps[::2]]
                    self.assertEqual(horizons, [1, 5, 10])
