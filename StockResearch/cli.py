"""Command-line entry points for live data ingestion and research agent studies."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .service import ResearchService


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
    parser = argparse.ArgumentParser(description="股票研究工作台")
    parser.add_argument("--home", type=Path, help="行情与实验目录")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="发现基础工具、端口类型与参数范围")
    commands.add_parser("history", help="查看实验")
    commands.add_parser("snapshots", help="查看真实行情版本")
    commands.add_parser("universe", help="查看股票池目录")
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
