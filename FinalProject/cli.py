"""Submit, review and export quantitative research from the command line."""

import argparse
import json
import uuid
from pathlib import Path

from .agents.language import LanguageClient
from .agents.registry import list_tools
from .contracts import TASK_LABELS, preset
from .workflow import DEFAULT_RUNS, ResearchService


def main() -> None:
    """Execute the requested study and print its portable run summary."""
    parser = argparse.ArgumentParser(description="量化研究工作台")
    parser.add_argument("--task", choices=list(TASK_LABELS), default="portfolio_comparison")
    parser.add_argument("--request", type=Path, help="完整的 JSON 研究请求")
    parser.add_argument("--query", help="解析自然语言问题")
    parser.add_argument("--llm", action="store_true", help="调用 DeepSeek，失败时自动使用模板")
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--confirm", action="store_true", help="确认本次生成的报告")
    parser.add_argument("--report", type=Path, help="导出已确认的 Markdown 报告")
    parser.add_argument("--list-tools", action="store_true")
    args = parser.parse_args()
    if args.list_tools:
        from .agents.tools import list_financial_tools

        catalog = {"research_tasks": list_tools(), "financial_tools": list_financial_tools()}
        print(json.dumps(catalog, ensure_ascii=False, indent=2))
        return
    if args.report and not args.confirm:
        parser.error("--report 需要明确指定 --confirm")
    request = json.loads(args.request.read_text()) if args.request else preset(args.task)
    mode = "Fallback"
    if args.query:
        request, mode, note = LanguageClient(args.llm).parse(args.query, request)
        print(note)
    service = ResearchService(args.runs)
    try:
        run_id = service.submit_run(
            request,
            uuid.uuid4().hex,
            use_llm=args.llm,
            parser_mode=mode,
        )
        state = service.wait(run_id)
        if state["status"] == "failed":
            parser.exit(1, json.dumps(state["error"], ensure_ascii=False) + "\n")
        if args.confirm:
            state = service.confirm_run(run_id, state["report_version"], "confirmed")
        if args.report:
            args.report.write_text(state["report"], encoding="utf-8")
        print(
            json.dumps(
                {
                    key: state[key]
                    for key in (
                        "run_id",
                        "status",
                        "task",
                        "parser_mode",
                        "report_mode",
                        "report_detail",
                        "artifacts",
                    )
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        service.close()


if __name__ == "__main__":
    main()
