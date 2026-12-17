"""Exercise the Dash research route and callbacks without live data or model calls."""

from __future__ import annotations

from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

from data_center.app import create_app
from data_center.research import FIELDS, _values, form_params, research_page

DEFAULTS = {
    "mode": "compare",
    "symbol": "600519.SH",
    "start": "2024-01-02",
    "end": "2026-12-16",
    "fast": 20,
    "slow": 120,
    "fast2": 10,
    "slow2": 60,
    "commission_bps": 3,
    "slippage_bps": 2,
    "sell_tax_bps": 10,
    "annual_risk_free_rate": 0.02,
}


class ResearchUITests(TestCase):
    """Drive server-side callbacks through the same JSON contract as Dash."""

    def setUp(self) -> None:
        self.service = self.enterContext(patch("data_center.research._service")).return_value
        self.service.history.return_value = []
        self.app = create_app()
        self.client = self.app.server.test_client()


    def _invoke(
        self,
        prefix: str,
        trigger: str,
        values: dict,
    ) -> dict:
        """Submit one Dash callback to the Flask test client.

        Args:
            prefix: First output identifier.
            trigger: Component and property that changed.
            values: Current values keyed by component ID.

        Returns:
            Resulting property updates keyed by component ID.
        """
        key = next(name for name in self.app.callback_map if name.lstrip(".").startswith(prefix))
        spec = self.app.callback_map[key]
        output = spec["output"]
        if isinstance(output, list):
            outputs = [
                {"id": prop.component_id, "property": prop.component_property}
                for prop in output
            ]
        else:
            outputs = {"id": output.component_id, "property": output.component_property}
        payload = {
            "output": key,
            "outputs": outputs,
            "changedPropIds": [trigger],
        }
        for group in ("inputs", "state"):
            payload[group] = [
                {**field, "value": values.get(field["id"])} for field in spec[group]
            ]
        response = self.client.post("/_dash-update-component", json=payload)
        self.assertEqual(response.status_code, 200, response.data)
        return response.get_json()["response"]


    def test_dated_link_and_variants(self) -> None:
        """Preserve stock links and round-trip extra parameter pairs."""
        reader = Mock()
        reader.stock_options.return_value = {"600000.SH": "浦发银行"}
        page = research_page(
            reader,
            ["2026-12-16", "2026-10-13"],
            {"item": "600000.SH", "date": "2026-10-13", "start": "2025-08-04"},
        )
        self.assertEqual(page[0].data["symbol"], "600000.SH")
        self.assertEqual(page[0].data["start"], "2025-08-04")
        self.assertEqual(page[0].data["end"], "2026-10-13")
        params = form_params({**DEFAULTS, "extra": "5/10，15/30"})
        restored = dict(zip(FIELDS, _values(DEFAULTS, params)))
        self.assertEqual(form_params(restored), params)
        self.assertEqual(len(params["variants"]), 4)
        with self.assertRaises(ValueError):
            form_params({**DEFAULTS, "extra": "bad"})


    def test_mode_switch_drops_hidden_controls(self) -> None:
        """Prevent inactive form fields from changing a different study."""
        params = form_params({**DEFAULTS, "mode": "st_enter", "window": 20})
        self.assertEqual(set(params), {"mode", "start", "end", "window"})
        custom = form_params({**DEFAULTS, "mode": "backtest", "formula": "close > 0"})
        self.assertNotIn("variants", custom)


    def test_edit_submit_poll_and_review(self) -> None:
        """Ensure a plan cannot submit implicitly and a finished run stops polling."""
        self.service.plan.return_value = {
            "mode": "baseline", "symbol": "600000.SH", "plan_mode": "本地规则",
        }
        values = {
            **{f"rs-{key}": value for key, value in DEFAULTS.items()},
            "rs-defaults": DEFAULTS,
            "rs-query": "600000.SH 表现",
            "rs-plan": 1,
        }
        edited = self._invoke("rs-mode.value", "rs-plan.n_clicks", values)
        self.assertEqual(edited["rs-symbol"]["value"], "600000.SH")
        self.service.submit.assert_not_called()

        self.service.submit.return_value = "example"
        values.update({"rs-mode": "baseline", "rs-run": 1, "rs-origin": "表单"})
        submitted = self._invoke("rs-history.options", "rs-run.n_clicks", values)
        self.assertEqual(submitted["rs-history"]["value"], "example")
        self.assertEqual(self.service.submit.call_args.args[1]["mode"], "baseline")

        record = {
            "params": {**DEFAULTS, "mode": "baseline"},
            "status": "running",
            "log": ["读取数据"],
            "run_id": "example",
        }
        self.service.get.return_value = record
        active = self._invoke("rs-result.children", "rs-history.value", {"rs-history": "example"})
        self.assertFalse(active["rs-tick"]["disabled"])
        self.assertTrue(active["rs-run"]["disabled"])
        self.assertNotIn("核对结果", str(active["rs-result"]))

        record.update({
            "status": "succeeded",
            "report": "研究完成",
            "tasks": {"baseline": {"metrics": {}, "tables": ["equity"]}},
        })
        self.service.table.return_value = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-02", "2025-01-03"]),
            "equity": [1, 0.99],
            "drawdown": [0, -0.01],
        })
        done = self._invoke("rs-result.children", "rs-tick.n_intervals", {"rs-history": "example"})
        self.assertTrue(done["rs-tick"]["disabled"])
        self.assertIn("净值走势", str(done["rs-result"]))
        self.assertIn("研究报告", str(done["rs-result"]))
        self.assertIn("核对结果", str(done["rs-result"]))


    def test_read_only_evidence_lookup(self) -> None:
        """Check supported questions without creating a new run or planning call."""
        values = {"rs-check": 1, "rs-run-ref": "saved", "rs-history": "saved"}
        for question in ("最大回撤", "样本外累计费用", "交易次数", "预测准确率", "ST 样本与 CAR"):
            values["rs-question"] = question
            self.service.answer.return_value = f"证据 · {question}"
            response = self._invoke("rs-answer.children", "rs-check.n_clicks", values)
            self.service.answer.assert_called_with("saved", question)
            self.assertIn(f"证据 · {question}", str(response))
        self.service.submit.assert_not_called()
        self.service.plan.assert_not_called()


    def test_evidence_lookup_handles_empty_or_unsupported_questions(self) -> None:
        """Handle errors inline, preserving the stored experiment and charts."""
        values = {"rs-question": "   ", "rs-run-ref": "saved", "rs-history": "saved"}
        self.service.answer.side_effect = ValueError("不支持该问题")
        values["rs-check"] = 1
        response = self._invoke("rs-answer.children", "rs-check.n_clicks", values)
        self.assertIn("请输入", str(response))
        self.service.answer.assert_not_called()
        values["rs-question"] = "更换参数并运行"
        response = self._invoke("rs-answer.children", "rs-check.n_clicks", values)
        self.assertIn("不支持该问题", str(response))
        self.service.submit.assert_not_called()


    def test_only_completed_runs_can_be_parents(self) -> None:
        """Keep rejected or cancelled studies out of the experiment lineage."""
        values = {
            **{f"rs-{key}": value for key, value in DEFAULTS.items()},
            "rs-run": 1,
            "rs-origin": "表单",
            "rs-history": "earlier",
        }
        self.service.submit.return_value = "new"
        for status in ("failed", "cancelled", "blocked", "succeeded"):
            self.service.get.return_value = {"status": status}
            self._invoke("rs-history.options", "rs-run.n_clicks", values)
            expected = "earlier" if status == "succeeded" else None
            self.assertEqual(self.service.submit.call_args.args[2], expected)
