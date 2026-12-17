"""Command-line entry point. Run from Final_Project with Python 3.11."""

import argparse
import json
from pathlib import Path

from orchestration import ChatService, ResearchService
from research_tools import RESEARCH_REGISTRY, Plan, ToolRequest, ToolResult
from research_tools.protocol import Request
from workspace.artifacts import ArtifactContext


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="本地金融研究工作台")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--catalog", action="store_true", help="查看工具及输入协议")
    group.add_argument("--plan", metavar="问题", help="仅规划，输出可编辑的 JSON 请求")
    group.add_argument("--request", type=Path, help="执行本地 JSON 研究请求")
    group.add_argument("--history", action="store_true", help="最近 20 次研究")
    group.add_argument("--show", metavar="ID", help="读取研究记录")
    group.add_argument("--chat", metavar="问题", help="在研究对话中规划、实验和审查")
    group.add_argument("--conversations", action="store_true", help="查看研究对话列表")
    parser.add_argument("--conversation", metavar="ID", help="在 --chat 中继续指定对话")
    parser.add_argument("--question", help="配合 --show 从已存结果核对数字")
    args = parser.parse_args()
    if args.conversation and not args.chat:
        parser.error("--conversation 需要同时使用 --chat")
    return args


def _command(args: argparse.Namespace) -> dict | list | str:
    """Dispatch an explicit CLI operation.

    Args:
        args: Parsed CLI arguments.

    Returns:
        JSON-compatible local results or a short evidence response.
    """
    if args.catalog:
        return {
            "tools": RESEARCH_REGISTRY.catalog(),
            "request_schema": ToolRequest.model_json_schema(),
            "result_schema": ToolResult.model_json_schema(),
            "forms": ResearchService.catalog(),
        }
    if getattr(args, "conversations", False):
        return ChatService().history()
    if getattr(args, "chat", None):
        chat = ChatService()
        conversation_id = args.conversation or chat.create()
        reply = chat.run(conversation_id, args.chat)
        return {"conversation_id": conversation_id, **reply}
    service = ResearchService()
    if args.plan:
        plan = Plan.model_validate(service.plan(args.plan, {}))
        return Request.from_plan(plan).model_dump(
            exclude_none=True,
            exclude={"params": {"plan_mode"}},
        )
    if args.history:
        return [
            {key: record[key] for key in ("run_id", "status", "query", "created_at")}
            for record in service.history()
        ]
    if args.show:
        if args.question:
            return service.answer(args.show, args.question)
        return service.get(args.show)
    request = json.loads(args.request.read_text(encoding="utf-8"))
    if isinstance(request, dict) and "inputs" in request:
        result = RESEARCH_REGISTRY.invoke(
            ToolRequest.model_validate(request),
            ArtifactContext(service.workspace, []),
        )
        return result.model_dump(mode="json")
    return service.execute(request)


def main() -> int:
    """Run one CLI operation and return a process exit status."""
    try:
        value = _command(_arguments())
    except (OSError, ValueError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=False))
        return 1
    if isinstance(value, str):
        print(value)
    else:
        output = json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        print(output)
    return int(isinstance(value, dict) and value.get("status") in {"failed", "blocked"})


if __name__ == "__main__":
    raise SystemExit(main())
