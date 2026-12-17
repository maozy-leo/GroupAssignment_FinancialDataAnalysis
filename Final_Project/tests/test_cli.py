"""Verify the public research commands without opening the user's workspace."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from unittest import TestCase
from unittest.mock import patch

from research import main
from research_tools import RESEARCH_REGISTRY, ToolRequest, ToolResult


class ResearchCommandTests(TestCase):
    """Check argument parsing, conversation dispatch and JSON output together."""

    def setUp(self) -> None:
        self.service = self.enterContext(patch("research.ChatService"))
        self.chat = self.service.return_value


    def _invoke(self, *arguments: str) -> dict | list:
        """Run a successful CLI command through its public entry point.

        Args:
            arguments: Command flags and values in shell argument order.

        Returns:
            The parsed JSON response from stdout.
        """
        output = StringIO()
        with patch("sys.argv", ["research.py", *arguments]), redirect_stdout(output):
            self.assertEqual(main(), 0)
        return json.loads(output.getvalue())


    def test_catalog_exposes_only_the_chat_tool_protocol(self) -> None:
        """Inspect registered tools and schemas without creating a conversation."""
        catalog = self._invoke("--catalog")
        self.assertEqual(set(catalog), {"tools", "request_schema", "result_schema"})
        self.assertEqual(catalog["tools"], RESEARCH_REGISTRY.catalog())
        self.assertEqual(catalog["request_schema"], ToolRequest.model_json_schema())
        self.assertEqual(catalog["result_schema"], ToolResult.model_json_schema())
        self.service.assert_not_called()


    def test_create_continue_and_list(self) -> None:
        """Reuse a given conversation and leave history queries read-only."""
        self.chat.create.return_value = "study"
        self.chat.run.return_value = {"status": "succeeded", "content": "已完成"}
        first = self._invoke("--chat", "回测 600519.SH")
        self.assertEqual(first["conversation_id"], "study")
        self.chat.run.assert_called_once_with("study", "回测 600519.SH")

        reply = self._invoke(
            "--chat",
            "滑点改为 5bp",
            "--conversation",
            "prior",
        )
        self.assertEqual(reply["conversation_id"], "prior")
        self.chat.run.assert_called_with("prior", "滑点改为 5bp")
        self.chat.history.return_value = [{"id": "study"}, {"id": "prior"}]
        self.assertEqual(self._invoke("--conversations"), self.chat.history.return_value)
        self.chat.create.assert_called_once_with()
        self.assertEqual(self.chat.run.call_count, 2)


    def test_reject_retired_or_ambiguous_arguments(self) -> None:
        """Reject retired commands and incomplete requests before dispatch."""
        for arguments in (
            ["--plan", "回测"],
            ["--request", "study.json"],
            ["--show", "study"],
            ["--history"],
            ["--chat", "  "],
            ["--catalog", "--conversation", "study"],
        ):
            with self.subTest(arguments=arguments), patch("sys.argv", ["research.py", *arguments]):
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as failure:
                    main()
                self.assertEqual(failure.exception.code, 2)
        self.service.assert_not_called()
