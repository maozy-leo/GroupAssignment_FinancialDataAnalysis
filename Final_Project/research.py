"""Run the same multi-agent research conversations as the local dashboard."""

import argparse
import json

from orchestration import ChatService
from research_tools import RESEARCH_REGISTRY, ToolRequest, ToolResult


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="多 Agent 智能研究",
        allow_abbrev=False,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--chat", metavar="问题", help="发起研究或在指定对话中追问")
    group.add_argument("--conversations", action="store_true", help="查看研究对话列表")
    group.add_argument("--catalog", action="store_true", help="查看 Agent 工具目录和协议")
    parser.add_argument("--conversation", metavar="ID", help="在 --chat 中继续指定对话")
    args = parser.parse_args()
    if args.conversation is not None and args.chat is None:
        parser.error("--conversation 需要同时使用 --chat")
    if args.chat is not None and not args.chat.strip():
        parser.error("--chat 需要非空研究问题")
    return args


def _command(args: argparse.Namespace) -> dict | list:
    """Inspect available tools or use the dashboard's conversation service.

    Args:
        args: A validated catalog, history or chat command.

    Returns:
        Tool schemas, conversation summaries or a reply with its conversation ID.
    """
    if args.catalog:
        return {
            "tools": RESEARCH_REGISTRY.catalog(),
            "request_schema": ToolRequest.model_json_schema(),
            "result_schema": ToolResult.model_json_schema(),
        }

    chat = ChatService()
    if args.conversations:
        return chat.history()

    conversation_id = chat.create() if args.conversation is None else args.conversation
    reply = chat.run(conversation_id, args.chat)
    return {"conversation_id": conversation_id, **reply}


def main() -> int:
    """Print one command's JSON response.

    Returns:
        Zero for a successful command or one for a failed exchange.
    """
    try:
        value = _command(_arguments())
    except (OSError, ValueError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=False))
        return 1

    output = json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    print(output)
    return int(isinstance(value, dict) and value.get("status") in {"failed", "cancelled"})


if __name__ == "__main__":
    raise SystemExit(main())
