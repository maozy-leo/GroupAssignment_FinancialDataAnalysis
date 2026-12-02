"""Regression tests for point-in-time industry baskets and exact factor release selection."""

from __future__ import annotations

from unittest import TestCase
from unittest.mock import Mock

import pandas as pd
from dash import Dash, html, no_update

from StockResearch.backtesting.lab import sector_pools, validate_request
from StockResearch.backtesting.ui import layout, register
from StockResearch.market import DEFAULT_SYMBOLS


class BacktestSelectionTest(TestCase):
    """Exercise the full form state against known historical memberships and immutable releases."""

    def setUp(self) -> None:
        self.service = Mock()
        self.start = "2024-01-02"
        self.end = "2024-06-28"
        self.codes = ["000001.SZ", "000002.SZ", "000004.SZ", "000005.SZ"]
        self.industry = "J66货币金融服务"
        definition = {
            "factor_key": "baostock.pb_mrq",
            "label": "市净率",
            "description": "最新定义",
            "availability": "收盘后",
            "unit": "倍",
            "formula": "BaoStock.query_history_k_data_plus: pbMRQ",
        }
        self.release = {
            "revision": "fl_" + "a" * 64,
            "start": self.start,
            "end": self.end,
            "symbol_count": 3,
            "definition": {**definition, "description": "已固定版本的定义"},
        }
        self.service.factor_catalog.return_value = [definition]
        self.service.factors.library.revisions.return_value = [self.release]
        self.service.factors.library.describe.return_value = self.release
        self.service.warehouse_status.return_value = {"start": "2020-01-01"}
        self.service.universe.return_value = [{"symbol": code, "name": code} for code in self.codes]
        self.service.hub.day.return_value = {"date": self.start}
        self.service.hub.sessions.return_value = [self.start, self.end]
        self.service.jobs.latest.return_value = None
        self.service.hub.sector_history.return_value = pd.DataFrame(
            {"symbol": self.codes, "as_of": ["2023-12-29"] * 4, "industry": [self.industry] * 4}
        )
        # The first code stops trading mid-period, the third lacks a complete partition,
        # and the last code first lists after evaluation begins.
        self.service.hub.symbols.side_effect = lambda day: pd.DataFrame(
            {"symbol": self.codes[:3] if day == self.start else self.codes[1:]}
        )
        self.service.hub.completed_symbols.return_value = {
            "total": 3,
            "items": [{"symbol": self.codes[i]} for i in (0, 1, 3)],
        }
        self.app = Dash(__name__, suppress_callback_exceptions=True)
        self.app.layout = html.Div()
        register(self.app, self.service)
        self.callbacks = {
            item["callback"].__wrapped__.__name__: item["callback"].__wrapped__
            for item in self.app.callback_map.values()
        }

    def test_industry_uses_start_members_preserves_delist_and_reports_gaps(self) -> None:
        data = sector_pools(self.service, self.start, self.end)
        self.service.hub.sector_history.assert_called_once_with(self.start, self.start)
        self.service.hub.symbols.assert_called_once_with(self.start)
        self.service.hub.completed_symbols.assert_called_once_with("2023-08-05", self.end, limit=4)
        stocks, note, _ = self.callbacks["select_industry"](data, self.industry, "industry")
        self.assertEqual(stocks, self.codes[:2])
        self.assertIn("应有 3 只", note)
        self.assertIn("选入 2 只", note)
        self.assertIn("2023-12-29", note)

    def test_holiday_excludes_last_session_delisting_from_runnable_sample(self) -> None:
        self.service.hub.sessions.return_value = ["2024-01-04", self.end]
        data = sector_pools(self.service, "2024-01-03", self.end)
        self.assertEqual(data["pools"][self.industry], {"expected": 3, "symbols": self.codes[1:2]})

    def test_manual_mode_preserves_user_edits_and_freezes_concrete_codes(self) -> None:
        result, _, applied = self.callbacks["select_industry"]({}, None, "manual")
        self.assertIs(result, no_update)
        self.assertIsNone(applied)
        payload = validate_request(
            self.service,
            {
                "factor_key": "baostock.pb_mrq",
                "start": self.start,
                "end": self.end,
                "symbols": list(reversed(self.codes[:2])),
            },
        )
        self.assertEqual(payload["symbols"], self.codes[:2])
        self.service.hub.completed_symbols.assert_not_called()
        components = html.Div(layout(self.service, {}))
        self.assertEqual(components["bt-symbols"].value, list(DEFAULT_SYMBOLS))
        self.assertEqual(components["bt-pool-mode"].value, "manual")

    def test_deep_link_pins_published_definition_and_switch_drops_foreign_release(self) -> None:
        revision = self.release["revision"]
        page = html.Div(layout(self.service, {"factor": "baostock.pb_mrq", "revision": revision}))
        self.assertEqual(page["bt-version"].value, revision)
        self.assertTrue(page["bt-version"].searchable)
        self.assertIn(revision, page["bt-version"].options[1]["search"])
        self.assertIn("已固定版本的定义", str(page["bt-factor-definition"].children))
        self.assertIn("由研究者设定", str(page["bt-factor-definition"].children))
        self.service.factors.library.revisions.return_value = []
        _, selected = self.callbacks["versions"]("ta.rsi14", revision)
        self.assertEqual(selected, "")

    def test_dash_submission_freezes_the_edited_industry_members(self) -> None:
        page = html.Div(layout(self.service, {}))
        output, callback = next(
            (key, value) for key, value in self.app.callback_map.items() if "bt-job.data" in key
        )
        data = sector_pools(self.service, self.start, self.end)
        _, _, applied = self.callbacks["select_industry"](data, self.industry, "industry")
        edited = [self.codes[1], self.codes[3]]
        changed = {
            "bt-pool-mode": "industry",
            "bt-sector": self.industry,
            "bt-sector-applied": applied,
            "bt-symbols": edited,
            "bt-k": 1,
            "bt-groups": 2,
            "bt-start": self.start,
            "bt-end": self.end,
        }
        state = []
        for item in callback["state"]:
            name = item["id"]
            value = changed[name] if name in changed else getattr(page[name], item["property"])
            state.append({**item, "value": value})
        self.service.jobs.submit.return_value = {"id": "accepted"}
        response = self.app.server.test_client().post(
            "/_dash-update-component",
            json={
                "output": output,
                "outputs": [
                    {"id": item.component_id, "property": item.component_property}
                    for item in callback["output"]
                ],
                "inputs": [{"id": "bt-start-job", "property": "n_clicks", "value": 1}],
                "state": state,
                "changedPropIds": ["bt-start-job.n_clicks"],
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["response"]["bt-job"]["data"], "accepted")
        kind, request = self.service.jobs.submit.call_args.args
        self.assertEqual(kind, "factor_backtest")
        self.assertEqual(request["symbols"], edited)

    def test_unknown_pin_fails_at_page_entry_and_request_validation(self) -> None:
        self.assertIn("无法载入指定因子版本", str(layout(self.service, {"revision": "missing"})))
        self.service.factors.library.describe.side_effect = ValueError("无对应发布数据")
        with self.assertRaisesRegex(ValueError, "无对应发布数据"):
            validate_request(
                self.service,
                {
                    "factor_key": "baostock.pb_mrq",
                    "library_revision": "missing",
                    "symbols": self.codes[:2],
                    "start": self.start,
                    "end": self.end,
                },
            )
        self.service.jobs.submit.assert_not_called()
