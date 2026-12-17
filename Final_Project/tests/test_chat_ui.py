"""Chat UI integration without a model, market database or user workspace."""

from __future__ import annotations

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from data_center.app import create_app, render
from data_center.chat import chat_page
from data_center.runtime import DATABASE, DataCenter

THREAD = {
    "id": "thread_1",
    "title": "检验策略",
    "status": "running",
    "updated_at": "2026-12-17T15:02:00+08:00",
}
QUESTION = {"role": "user", "content": "研究 600519.SH 的双均线策略", "run_id": "study_1"}
REPLY = {
    "role": "assistant",
    "content": "## 研究报告\n\n**示例** $r_t$\n\n![外部图](https://example.org/pixel)",
    "run_id": "study_1",
    "review": ["已核对区间"],
    "artifacts": [
        {"id": "image_1", "format": "png", "type": "equity_plot"},
        {"id": "table_1", "format": "parquet", "type": "returns"},
    ],
    "tasks": [{
        "id": "task_1",
        "agent": "Tool",
        "goal": "检验策略收益",
        "status": "SUCCEEDED",
        "round": 1,
        "results": [{
            "tool": "backtest_strategy",
            "summary": "回测完成",
            "metrics": {"return": 0.1},
        }],
    }],
}


class ChatUITests(TestCase):
    """Exercise the actual Dash callback routes and Flask file responses."""

    def setUp(self) -> None:
        self.service = self.enterContext(patch("data_center.chat._chat")).return_value
        self.service.history.return_value = []
        self.app = create_app()
        self.client = self.app.server.test_client()


    def _invoke(self, trigger: str, values: dict) -> dict:
        """Send a Dash event to the matching UI callback.

        Args:
            trigger: Input component and property that changed.
            values: Current values by component ID.

        Returns:
            Component property updates as JSON.
        """
        key = next(
            name for name in self.app.callback_map
            if "chat-" in name and trigger.split(".")[0] in {
                field["id"] for field in self.app.callback_map[name]["inputs"]
            }
        )
        spec = self.app.callback_map[key]
        payload = {
            "output": key,
            "outputs": [
                {"id": item.component_id, "property": item.component_property}
                for item in spec["output"]
            ],
            "changedPropIds": [trigger],
        }
        for group in ("inputs", "state"):
            payload[group] = [
                {**field, "value": values.get(field["id"])} for field in spec[group]
            ]
        response = self.client.post("/_dash-update-component", json=payload)
        self.assertEqual(response.status_code, 200, response.data)
        return response.get_json()["response"]


    def test_stock_selection_is_an_editable_draft(self) -> None:
        """Visiting a stock link or sending blank text must not create a study."""
        page = chat_page(
            {"item": "600519.SH", "date": "2026-10-13", "start": "2025-08-04"},
            "2026-12-16",
        )
        self.assertIn("分析 600519.SH 在 2025-08-04 至 2026-10-13", str(page))
        self.assertNotIn("mode=form", str(page))
        response = self._invoke("chat-send.n_clicks", {"chat-send": 1, "chat-question": "   "})
        self.assertIn("请输入", response["chat-error"]["children"])
        self.service.create.assert_not_called()
        self.service.submit.assert_not_called()


    def test_old_bookmark_opens_chat_without_submitting(self) -> None:
        """Preserve the stock and dates from old bookmarks as an editable draft."""
        center = DataCenter(DATABASE)
        search = "?view=research&mode=form&item=600000.SH&start=2025-08-04&date=2026-10-13"
        with patch.object(center, "reader") as reader:
            reader.return_value.__enter__.return_value.sessions.return_value = [
                "2026-12-16", "2026-10-13",
            ]
            page, _, _ = render(center, search)

        self.assertIn("chat-question", str(page))
        self.assertIn("分析 600000.SH 在 2025-08-04 至 2026-10-13", str(page))
        self.assertNotIn("参数研究", str(page))
        self.assertFalse(any(name.lstrip(".").startswith("rs-") for name in self.app.callback_map))
        self.service.create.assert_not_called()
        self.service.submit.assert_not_called()


    def test_navigation_submission_followup_and_cancellation(self) -> None:
        """A follow-up must use the thread selected in this tab and keep its URL."""
        self.service.create.return_value = THREAD["id"]
        self.service.submit.return_value = "study_1"
        values = {"chat-send": 1, "chat-question": QUESTION["content"]}
        submitted = self._invoke("chat-send.n_clicks", values)
        self.assertEqual(submitted["route"]["search"], "?view=research&conversation=thread_1")
        self.assertEqual(submitted["chat-question"]["value"], "")
        self.service.submit.assert_called_with(THREAD["id"], QUESTION["content"])

        self.service.history.return_value = [THREAD]
        self.service.get.return_value = {**THREAD, "messages": [QUESTION, REPLY]}
        page = chat_page({"conversation": THREAD["id"]}, "2026-12-16")
        self.assertIn("研究报告", str(page))
        self.service.get.assert_called_once_with(THREAD["id"])

        values.update({"chat-current": "thread_2", "chat-question": "滑点改为 5 个基点"})
        reply = self._invoke("chat-send.n_clicks", values)
        self.assertNotIn("route", reply)
        self.service.create.assert_called_once()
        self.service.submit.assert_called_with("thread_2", values["chat-question"])
        self._invoke("chat-stop.n_clicks", {**values, "chat-stop": 1})
        self.service.cancel.assert_called_once_with("thread_2")


    def test_poll_markdown_and_attachments(self) -> None:
        """Poll active tasks, then display safe Markdown and scoped evidence only."""
        self.service.history.return_value = [THREAD]
        self.service.get.return_value = {**THREAD, "messages": [QUESTION]}
        values = {"chat-current": THREAD["id"], "chat-revision": "study_1"}
        running = self._invoke("chat-revision.data", values)
        self.assertFalse(running["chat-tick"]["disabled"])
        self.assertTrue(running["chat-send"]["disabled"])
        self.assertFalse(running["chat-stop"]["hidden"])

        done = {**THREAD, "status": "succeeded"}
        self.service.get.return_value = {**done, "messages": [QUESTION, REPLY]}
        self.service.history.return_value = [done]
        response = self._invoke("chat-tick.n_intervals", {**values, "chat-tick": 2})
        self.assertTrue(response["chat-tick"]["disabled"])
        self.assertTrue(response["chat-stop"]["hidden"])
        self.assertFalse(response["chat-send"]["hidden"])

        messages = response["chat-thread"]["children"]
        self.assertEqual(messages[0]["props"]["data-turn"], QUESTION["run_id"])
        parts = messages[-1]["props"]["children"]
        markdown = next(part for part in parts if part["type"] == "Markdown")
        self.assertFalse(markdown["props"]["dangerously_allow_html"])
        self.assertTrue(markdown["props"]["mathjax"])
        self.assertIn(r"\![外部图]", markdown["props"]["children"])
        for label in ("backtest_strategy", "已核对区间", "检验策略收益"):
            self.assertIn(label, str(parts))
        for identifier in ("image_1", "table_1"):
            self.assertIn(f"/research/artifacts/thread_1/{identifier}", str(parts))
        self.assertIn("累计净值走势", str(parts))


    def test_background_poll_keeps_current_scroll_and_disclosures(self) -> None:
        """Skip unchanged content while other conversations run in the background."""
        current = {**THREAD, "status": "succeeded"}
        background = {**THREAD, "id": "thread_2"}
        self.service.history.return_value = [current, background]
        values = {"chat-current": THREAD["id"], "chat-rendered": THREAD["updated_at"]}
        response = self._invoke("chat-tick.n_intervals", values)
        self.assertIn("chat-history", response)
        self.assertNotIn("chat-thread", response)
        self.assertFalse(response["chat-tick"]["disabled"])
        self.service.get.assert_not_called()

        self.service.history.return_value = [current]
        terminal = self._invoke("chat-tick.n_intervals", values)
        self.assertTrue(terminal["chat-tick"]["disabled"])
        self.assertNotIn("chat-thread", terminal)


    def test_invalid_selection_and_other_market_database(self) -> None:
        """Reject malformed client state and hide research APIs for other databases."""
        values = {"chat-current": ["thread_1"], "chat-send": 1, "chat-question": "研究"}
        rejected = self._invoke("chat-send.n_clicks", values)
        self.assertIn("重新选择", rejected["chat-error"]["children"])
        self.service.submit.assert_not_called()
        dashboard = create_app(Path("another.duckdb"))
        self.assertFalse(any("chat-" in name for name in dashboard.callback_map))
        self.assertNotIn("_serve_artifact", dashboard.server.view_functions)


    def test_artifacts_are_authorized_typed_and_not_cached(self) -> None:
        """Serve only PNG inline, forbid HTML and check grants before delivery."""
        path = "/research/artifacts/thread_1/image_1"
        self.service.artifact.return_value = (b"\x89PNG\r\n\x1a\n", "png")
        response = self.client.get(path)
        self.service.artifact.assert_called_once_with("thread_1", "image_1")
        self.assertEqual(response.mimetype, "image/png")
        self.assertIn("no-store", response.headers["Cache-Control"])
        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        self.assertIn("inline", response.headers["Content-Disposition"])

        self.service.artifact.return_value = (b"print('hello')", "py")
        download = self.client.get("/research/artifacts/thread_1/source_1")
        self.assertEqual(download.mimetype, "application/octet-stream")
        self.assertIn("attachment", download.headers["Content-Disposition"])
        for extension in ("html", "png"):
            self.service.artifact.return_value = (b"<script>alert(1)</script>", extension)
            self.assertEqual(self.client.get(path).status_code, 404)
        self.service.artifact.side_effect = ValueError("out of scope")
        denied = self.client.get("/research/artifacts/thread_2/image_1")
        self.assertEqual(denied.status_code, 404)
        self.assertNotIn(b"out of scope", denied.data)
        self.assertIn("img-src 'self'", self.client.get("/").headers["Content-Security-Policy"])
