"""Small regression checks for the offline studies, independent of market.duckdb."""

import unittest
from unittest.mock import Mock, patch

import pandas as pd

from financial_core.econometrics import matched_panel_did
from financial_core.events import summarize_windows
from notebooks.offline import Study
from research_tools import RESEARCH_REGISTRY, ToolRequest


class OfflineTests(unittest.TestCase):
    """Exercise references, common samples, clustered estimates and agent routing."""

    def test_common_events(self) -> None:
        """Missing required days exclude a whole event, not just that window."""
        observations = pd.DataFrame({
            "event_date": ["2026-01-05"] * 5,
            "symbol": ["A", "A", "B", "B", "C"],
            "relative_day": [0, 1, 0, 1, 0],
            "ar": [0.04, -0.01, 0.02, -0.03, 0.90],
        })
        lab = Study()
        result = lab.run(
            "summarize_event_windows",
            artifact_id=lab.save_table("observations", observations),
            windows=[[0, 1], [1, 1]],
        )
        summary = lab.table(result, "window_summary")
        self.assertEqual(result.metrics["n_candidates"], 3)
        self.assertEqual(result.metrics["n_events"], 2)
        self.assertAlmostEqual(summary.mean_car.iloc[0], 0.01)
        self.assertAlmostEqual(summary.cluster_se.iloc[0], 0.02)
        self.assertAlmostEqual(summary.mean_car.iloc[1], -0.02)
        with self.assertRaisesRegex(ValueError, "重复"):
            summarize_windows(pd.concat([observations, observations]), [[0, 1]])


    def test_invalid_window(self) -> None:
        """Reject reversed bounds before publishing any artifacts."""
        lab = Study()
        rows = pd.DataFrame({
            "event_date": ["2026-01-05"],
            "symbol": ["A"],
            "relative_day": [0],
            "ar": [0.10],
        })
        reference = lab.save_table("observations", rows)
        request = ToolRequest(
            tool="summarize_event_windows",
            run_id="test",
            task_id="bad_window",
            inputs={"artifact_id": reference, "windows": [[1, 0]]},
        )
        result = RESEARCH_REGISTRY.invoke(request, lab)
        self.assertEqual(result.status, "failed")
        self.assertFalse(result.artifacts)


    def test_matched_did(self) -> None:
        """Removing stock levels and common calendar shocks recovers the effect."""
        records: list[dict] = []
        for symbol in ["A", "B"]:
            for member in [symbol, "C", "D"]:
                for day in [-1, 0, 1]:
                    treated = int(member == symbol)
                    post = int(day >= 0)
                    records.append({
                        "symbol": symbol,
                        "member": member,
                        "date": pd.Timestamp("2026-01-06") + pd.Timedelta(days=day),
                        "treated": treated,
                        "post": post,
                        "weight": 1.0 if treated else 0.5,
                        "outcome": 0.02 * treated + day * 0.01 + 0.03 * treated * post,
                    })

        panel = pd.DataFrame(records)
        result = matched_panel_did(panel)
        self.assertAlmostEqual(result.did.iloc[0], 0.03)
        self.assertAlmostEqual(result.cluster_se.iloc[0], 0.0)
        with self.assertRaisesRegex(ValueError, "权重"):
            matched_panel_did(panel.assign(weight=0))


    def test_full_market_planning(self) -> None:
        """An event DID should not request an unrelated fixed intervention date."""
        from orchestration.design import Experiment, ExperimentPlan, PlannerAgent, Scope
        from orchestration.event_plans import event_options, event_steps

        question = "全市场 ST 摘帽，仍 ST 对照，做匹配、DID 和安慰剂"
        scope = Scope(
            start="2021-01-01",
            end="2026-12-11",
            events=event_options(question),
        )
        proposal = ExperimentPlan(experiments=[
            Experiment(
                id="removal",
                goal=question,
                validation="核验日期、分组和累计收益",
                source="market_events",
            )
        ])
        graph = PlannerAgent._graph(question, scope, proposal)
        self.assertEqual([task.objective for task in graph.tasks], ["event"])
        route = dict(event_steps(graph.scope.events, 20))
        self.assertEqual(route["detect_events"]["event_type"], "st_exit")
        self.assertEqual(route["get_event_features"]["control_pool"], "still_st")
        self.assertEqual(route["match_controls"]["k"], 1)
        self.assertIn([-40, -20], route["summarize_event_windows"]["windows"])
        self.assertIn("estimate_matched_did", route)

        restricted = scope.model_copy(update={"universe": ["600519.SH"]})
        with self.assertRaisesRegex(ValueError, "全市场"):
            PlannerAgent._graph(question, restricted, proposal)


    def test_legacy_event_source(self) -> None:
        """Unmatched ST studies keep the existing daily peer benchmark."""
        from orchestration.event_plans import event_options, event_steps

        plan = event_options("比较全市场 ST 戴帽与摘帽")
        self.assertEqual(event_steps(plan, 5), [
            ("event_study", {"direction": "enter"}),
            ("event_study", {"direction": "exit"}),
        ])


    def test_comparable_horizons(self) -> None:
        """Take follow-up days from the question, independently of the halt length."""
        from orchestration.design import _study_options
        from orchestration.event_plans import event_options, event_steps

        question = "停牌 5 天以上复牌后 10 日和 20 日的收益，抽取 30 个事件"
        options = _study_options(question)
        self.assertEqual(options["window"], 20)
        self.assertEqual(options["event_windows"], [10, 20])
        route = dict(event_steps(event_options(question), 20, options["event_windows"]))
        self.assertEqual(route["detect_events"]["max_events"], 30)
        self.assertEqual(route["matched_event_study"]["last_day"], 20)
        self.assertEqual(
            route["summarize_event_windows"]["windows"],
            [[0, 10], [0, 20], [0, 0], [1, 10], [1, 20]],
        )


    def test_two_control_designs(self) -> None:
        """Reuse the same event sample when comparing the two ST exit designs."""
        from orchestration.event_plans import event_options, event_steps

        plan = event_options("比较 ST 摘帽，非 ST 和持续 ST 两种对照，做 DID")
        steps = event_steps(plan, 10)
        self.assertEqual(sum(tool == "detect_events" for tool, _ in steps), 1)
        self.assertEqual(steps[0][1]["min_post"], 20)
        self.assertEqual(
            [params["control_pool"] for tool, params in steps if tool == "get_event_features"],
            ["non_st", "still_st"],
        )
        self.assertEqual([params["k"] for tool, params in steps if tool == "match_controls"], [3, 1])
        self.assertEqual(sum(tool == "estimate_matched_did" for tool, _ in steps), 2)


    def test_explicit_universe(self) -> None:
        """Never replace an explicit industry or stock selection with the market."""
        from orchestration.design import PlannerAgent

        planner = PlannerAgent(Mock())
        with (
            patch("orchestration.design.MarketDataStore.inspect", return_value={"end": "2026-12-11"}),
            patch("orchestration.design._symbols", return_value=["600030.SH"]),
        ):
            graph = planner.plan("分析 600030.SH 的涨停次数", {})
        self.assertEqual([task.objective for task in graph.tasks], ["prepare", "limits"])
        self.assertIsNone(graph.scope.events)
        with (
            patch("orchestration.design.MarketDataStore.inspect", return_value={"end": "2026-12-11"}),
            patch("orchestration.design._symbols", return_value=[]),
            self.assertRaisesRegex(ValueError, "全市场事件研究"),
        ):
            planner.plan("比较全市场银行行业戴帽后 20 日收益", {})


    def test_event_citation(self) -> None:
        """Keep the event family and consistent return units in a matched DID citation."""
        from orchestration.report_tables import metric_text

        item = {
            "tool": "estimate_matched_did",
            "parameters": {"event_label": "ST 摘帽 · 持续 ST 对照"},
            "metrics": {"did": 0.005, "cluster_se": 0.001},
        }
        self.assertIn("持续 ST 对照", metric_text(item, "did"))
        self.assertIn("0.50%", metric_text(item, "did"))
        self.assertIn("0.10%", metric_text(item, "cluster_se"))
