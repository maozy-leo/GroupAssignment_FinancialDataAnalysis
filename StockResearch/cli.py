"""Command-line entry points for live data ingestion and research agent studies."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .service import ResearchService
from .research_skills import skill_catalog


def _write(data: object, output: Path | None = None) -> None:
    serialized = json.dumps(
        data,
        ensure_ascii=False,
        indent=2,
        default=str,
        allow_nan=False,
    )
    if output:
        output.write_text(serialized + "\n", encoding="utf-8")
    else:
        print(serialized)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quant Lab · A 股研究")
    parser.add_argument("--home", type=Path, help="行情与实验目录")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="发现基础工具、端口类型与参数范围")
    commands.add_parser("history", help="查看实验")
    commands.add_parser("snapshots", help="查看真实行情版本")
    commands.add_parser("universe", help="查看股票池目录")
    commands.add_parser("skills", help="查看版本化研究技能")
    commands.add_parser("factor-catalog", help="查看因子来源、定义和单位")
    factors = commands.add_parser("factors", help="查询已存因子版本")
    factors.add_argument("--snapshot")
    fetch = commands.add_parser("fetch-factors", help="联网获取或计算一组开源因子")
    fetch.add_argument("--snapshot", required=True)
    fetch.add_argument("--provider", required=True)
    fetch.add_argument("names", nargs="+")
    commands.add_parser("sessions", help="列出研究会话")
    new = commands.add_parser("new", help="新建研究会话，或从已完成实验继续")
    new.add_argument("--title")
    new.add_argument("--run-id")
    ask = commands.add_parser("ask", help="生成方案、修改假设或追问观测结果")
    ask.add_argument("session_id")
    ask.add_argument("prompt")
    ask.add_argument("--snapshot")
    ask.add_argument("--start")
    ask.add_argument("--end")
    execute = commands.add_parser("execute", help="执行会话中已确认的当前方案")
    execute.add_argument("session_id")
    session = commands.add_parser("session", help="读取完整会话记录和历次结果")
    session.add_argument("session_id")
    holdout = commands.add_parser("holdout", help="锁定父实验的计划与数据版本进行后续样本检验")
    holdout.add_argument("run_id")
    holdout.add_argument("--start", required=True)
    holdout.add_argument("--end", required=True)
    refresh = commands.add_parser("refresh", help="从 BaoStock 抓取真实 A 股日线")
    refresh.add_argument("--symbols", nargs="+", required=True)
    refresh.add_argument("--start", required=True)
    refresh.add_argument(
        "--end", default=datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    )
    for name in ("plan", "run"):
        command = commands.add_parser(name, help="生成研究图" if name == "plan" else "执行研究图")
        command.add_argument("--snapshot", required=True)
        command.add_argument("--start", required=True)
        command.add_argument("--end", required=True)
        command.add_argument("--prompt", help="由在线 DeepSeek 构建或修改研究图")
        command.add_argument("--graph", type=Path, help="已编辑或保存的 JSON 研究图")
        command.add_argument("--parent", help="派生研究的父实验 ID")
        command.add_argument("--output", type=Path, help="保存计划或实验摘要")
    export = commands.add_parser("export", help="导出选定节点表")
    export.add_argument("run_id")
    export.add_argument("node_id")
    export.add_argument("table")
    export.add_argument("destination", type=Path)
    return parser.parse_args()


def main() -> None:
    """Run a requested market or research action and emit machine-readable results."""
    args = _arguments()
    service = ResearchService(args.home)
    if args.command == "catalog":
        _write(service.catalog())
    elif args.command == "history":
        _write(
            [
                {k: row.get(k) for k in ("run_id", "name", "status", "snapshot_id", "start", "end")}
                for row in service.history()
            ]
        )
    elif args.command == "snapshots":
        _write(service.snapshots())
    elif args.command == "universe":
        _write(service.universe())
    elif args.command == "skills":
        _write(skill_catalog())
    elif args.command == "factor-catalog":
        _write(service.factor_catalog())
    elif args.command == "factors":
        _write(service.factor_snapshots(args.snapshot))
    elif args.command == "fetch-factors":
        _write(service.acquire_factors(args.snapshot, args.provider, args.names))
    elif args.command == "new":
        _write(service.new_session(args.title, args.run_id))
    elif args.command == "sessions":
        _write(service.sessions())
    elif args.command == "session":
        _write(service.session(args.session_id))
    elif args.command == "ask":
        _write(
            service.respond(
                args.session_id,
                args.prompt,
                args.snapshot,
                args.start,
                args.end,
            )
        )
    elif args.command == "execute":
        _write(service.execute_session(args.session_id))
    elif args.command == "holdout":
        run_id = service.holdout(args.run_id, args.start, args.end)
        state = service.get_run(run_id)
        _write({key: state[key] for key in ("run_id", "parent_run_id", "plan_sha256", "metrics")})
    elif args.command == "refresh":
        snapshot = service.refresh(args.symbols, args.start, args.end)
        _write(service.snapshot(snapshot))
    elif args.command == "export":
        service.table(args.run_id, args.node_id, args.table).to_csv(args.destination, index=False)
    else:
        plan = json.loads(args.graph.read_text(encoding="utf-8")) if args.graph else None
        if plan is None and args.parent:
            plan = service.fork(args.parent)["plan"]
        if args.prompt:
            plan = service.suggest(
                args.prompt,
                args.snapshot,
                args.start,
                args.end,
                current_plan=plan,
                parent_run_id=args.parent,
            )
        if plan is None:
            raise ValueError("请提供 --prompt、--graph 或 --parent。")
        if args.command == "plan":
            _write(plan, args.output)
            return
        run_id = service.run(
            plan,
            args.snapshot,
            args.start,
            args.end,
            parent_run_id=args.parent,
        )
        run = service.get_run(run_id)
        _write(
            {k: run[k] for k in ("run_id", "name", "snapshot_id", "status", "metrics")}, args.output
        )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        raise SystemExit(str(error)) from None
