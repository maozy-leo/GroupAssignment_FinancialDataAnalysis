"""Synchronize and inspect the local stock data hub using the shared provider connection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .hub import DataHub


def main() -> None:
    """Run a local daily or sector update, or read the current verified state."""
    parser = argparse.ArgumentParser(description="获取沪深普通股增量截面与历史行业分类")
    parser.add_argument(
        "operation",
        choices=("status", "sync", "sectors", "sector-history", "sector-audit", "coverage"),
    )
    parser.add_argument(
        "--directory", type=Path, default=Path(__file__).resolve().parents[1] / "runtime"
    )
    parser.add_argument("--date")
    parser.add_argument("--start")
    parser.add_argument(
        "--background", action="store_true", help="让固定日期的行业归档独立运行并写入日志"
    )
    args = parser.parse_args()
    hub = DataHub(args.directory)
    if args.background:
        if args.operation != "sector-history" or not args.start or not args.date:
            parser.error("--background 需要 sector-history、--start 和 --date")
        log = hub.side.directory / "sector-history.log"
        with log.open("a", encoding="utf-8") as output:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "StockResearch.datahub",
                    "sector-history",
                    "--directory",
                    str(args.directory.resolve()),
                    "--start",
                    args.start,
                    "--date",
                    args.date,
                ],
                cwd=Path(__file__).resolve().parents[2],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        print(
            json.dumps(
                {"pid": process.pid, "start": args.start, "end": args.date, "log": str(log)},
                ensure_ascii=False,
            )
        )
        return
    if args.operation in {"sector-history", "sector-audit"}:
        if not args.start or not args.date:
            parser.error(f"{args.operation} 需要 --start 和 --date")
        action = (
            hub.sync_sector_history if args.operation == "sector-history" else hub.sector_coverage
        )
        result = action(args.start, args.date)
    else:
        choices = {
            "status": hub.status,
            "sync": hub.sync_latest,
            "sectors": hub.sync_sectors,
            "coverage": hub.factor_coverage,
        }
        result = (
            choices[args.operation]()
            if args.operation == "status"
            else choices[args.operation](args.date)
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
