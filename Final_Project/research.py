"""Command-line entry point. Run from Final_Project with Python 3.11."""

import argparse
import json
from pathlib import Path

from orchestration import ResearchService
from research_tools import Plan
from research_tools.protocol import Request


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="本地金融研究工作台")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--catalog", action="store_true", help="查看工具及输入协议")
    group.add_argument("--plan", metavar="问题", help="仅规划，输出可编辑的 JSON 请求")
    group.add_argument("--request", type=Path, help="执行本地 JSON 研究请求")
    group.add_argument("--history", action="store_true", help="最近 20 次研究")
    group.add_argument("--show", metavar="ID", help="读取研究记录")
    parser.add_argument("--question", help="配合 --show 从已存结果核对数字")
    return parser.parse_args()


def _command(args: argparse.Namespace) -> dict | list | str:
    """Dispatch an explicit CLI operation.

    Args:
        args: Parsed CLI arguments.

    Returns:
        JSON-compatible local results or a short evidence response.
    """
    if args.catalog:
        return ResearchService.catalog()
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
    return service.execute(args.request.read_text(encoding="utf-8"))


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
