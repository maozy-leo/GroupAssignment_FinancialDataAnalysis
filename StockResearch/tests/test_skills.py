"""Verify runnable research skills and concrete evidence in conversational agent turns."""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from StockResearch import agent, engine
from StockResearch.research_skills import compose_skill, load_skill, skill_catalog


class SkillPackageTests(unittest.TestCase):
    """Prove independent packages can be discovered, combined, and consumed by fixed modules."""

    def test_cross_package_graph_has_valid_typed_ports(self) -> None:
        forecast = compose_skill(
            "time-series",
            "returns",
            {},
            {"method": "ar1", "window": 100},
        )
        gates = compose_skill(
            "time-series",
            "trend",
            {},
            {"method": "trend"},
        )
        weights = compose_skill(
            "timed-selection",
            "positions",
            {"score": forecast["output"], "gate": gates["output"]},
            {"top_k": 2},
        )
        result = compose_skill(
            "portfolio-comparison",
            "against_equal",
            {"weights": weights["output"]},
            {},
        )
        nodes = [
            node for fragment in (forecast, gates, weights, result) for node in fragment["nodes"]
        ]
        engine.validate_plan({"name": "技能组合", "nodes": nodes})
        self.assertEqual(nodes[-1]["id"], "against_equal")
        self.assertEqual(nodes[0]["params"]["window"], 100)
        self.assertEqual(forecast["sha256"], load_skill("time-series")["sha256"])
        self.assertGreaterEqual(len(skill_catalog()), 6)
        self.assertNotIn("instructions", skill_catalog()[0])

    def test_compiler_rejects_bad_parameters_and_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "参数"):
            compose_skill(
                "time-series",
                "signal",
                {},
                {"window": -2},
            )
        with self.assertRaisesRegex(ValueError, "绑定"):
            compose_skill(
                "timed-selection",
                "weights",
                {"score": "a"},
                {},
            )
        with self.assertRaisesRegex(ValueError, "标识"):
            compose_skill(
                "factor-blend",
                "a" * 64,
                {"left": "a", "right": "b"},
                {},
            )
        with self.assertRaisesRegex(ValueError, "未知"):
            load_skill("../not-a-skill")
        with self.assertRaisesRegex(ValueError, "参数"):
            compose_skill(
                "factor-library",
                "factor",
                {},
                {},
            )


def _reply(name: str, args: dict) -> MagicMock:
    call = MagicMock()
    call.id = name
    call.function.name = name
    call.function.arguments = json.dumps(args)
    result = MagicMock()
    result.choices[0].message.tool_calls = [call]
    return result


class ConversationTests(unittest.TestCase):
    """Drive the online tool protocol with a deterministic transport stub."""

    def test_empty_scope_repair_and_skill_fingerprints(self) -> None:
        plan = {
            "name": "预测",
            "nodes": [
                {
                    "id": "model",
                    "tool": "signal",
                    "inputs": {"prices": "market"},
                    "params": {"method": "ar1", "window": 40},
                }
            ],
        }
        proposal = {
            "plan": {"name": "预测", "nodes": [{"use": "model"}]},
            "message": "准备行情后计算。",
            "brief": {
                "objective": "滚动预测",
                "steps": ["读取日线", "估计模型"],
                "assumptions": ["40日预热"],
                "factor_preferences": [],
            },
        }
        market = {
            "symbols": ["600036.SH"],
            "start": "2023-01-01",
            "end": "2024-12-31",
            "warmup_start": "2022-01-01",
        }
        client = MagicMock()
        client.chat.completions.create.side_effect = [
            _reply(
                "compose_skill",
                {
                    "name": "time-series",
                    "alias": "model",
                    "bindings": {},
                    "options": {"method": "ar1", "window": 40},
                },
            ),
            _reply("submit_research", proposal),
            _reply("submit_research", proposal | {"market_request": market}),
        ]
        with patch.object(agent, "_connection", return_value=(client, "test-model")):
            turn = agent.converse(
                "只把窗口改成40天",
                {"history": [{"role": "user", "content": "研究招商银行的短期预测。"}]},
                engine.tool_catalog(),
                engine.validate_plan,
            )
        self.assertEqual(turn.kind, "plan")
        self.assertEqual(turn.plan, plan)
        self.assertEqual(turn.market_request, market)
        self.assertEqual(turn.skills[0]["sha256"], load_skill("time-series")["sha256"])
        self.assertEqual([entry["status"] for entry in turn.trace], ["ok", "invalid", "ok"])
        self.assertIn(
            "招商银行", client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
        )

    def test_answer_cannot_cite_unread_rows(self) -> None:
        client = MagicMock()
        client.chat.completions.create.side_effect = [
            _reply("answer_question", {"message": "胜出。", "evidence_ids": ["E9"]}),
            _reply("inspect_artifact", {"node_id": "ledger", "table": "metrics", "rows": 1}),
            _reply(
                "answer_question", {"message": "账本累计回报为 -2% [E1]。", "evidence_ids": ["E1"]}
            ),
        ]
        observed = {"rows": [{"total_return": -0.02}], "total": 1}
        reader = MagicMock(return_value=observed)
        with patch.object(agent, "_connection", return_value=(client, "test-model")):
            turn = agent.converse(
                "收益多少？",
                {"parent": {"run_id": "rid"}},
                [],
                engine.validate_plan,
                reader,
            )
        self.assertEqual(turn.kind, "answer")
        self.assertIsNone(turn.plan)
        self.assertEqual(turn.evidence[0]["run_id"], "rid")
        self.assertEqual(turn.evidence[0]["table"], "metrics")
        self.assertEqual(turn.evidence[0]["rows"], observed["rows"])
        self.assertEqual(turn.trace[0]["status"], "invalid")
        reader.assert_called_once_with("ledger", "metrics", 1)

    def test_general_method_question_in_existing_experiment(self) -> None:
        client = MagicMock()
        client.chat.completions.create.return_value = _reply(
            "answer_question",
            {"scope": "method", "message": "Rank IC 是截面秩相关。", "evidence_ids": []},
        )
        with patch.object(agent, "_connection", return_value=(client, "test-model")):
            turn = agent.converse(
                "什么是 Rank IC？",
                {"parent": {"run_id": "rid"}},
                [],
                engine.validate_plan,
            )
        self.assertEqual(turn.kind, "answer")
        self.assertEqual(turn.evidence, [])
