"""Fetch exchange-day capital partitions, resuming from the last committed transaction."""

from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import requests

from .source import SourceDenied
from .store import EquityStore


def backfill(
    store: EquityStore,
    start: str,
    end: str,
    *,
    retry_partial: bool = False,
) -> None:
    """Read missing market days, newest first, bounded by the local verified trading calendar.

    Args:
        store: Durable data workspace.
        start: Inclusive first requested date.
        end: Inclusive final requested date.
        retry_partial: Revisit partial dates and add newly available records.
    """
    with (store.directory / "backfill.lock").open("ab") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not store.hub.covers_calendar(start, end):
            raise ValueError("请求的日期超出已核实交易日历。")
        days = list(reversed(store.hub.sessions(start, end)))
        with store.connect(write=True) as db:
            db.execute(
                "INSERT OR REPLACE INTO backfill_target VALUES(1,?,?,?)",
                [start, end, len(days)],
            )
            clause = " WHERE expected=observed" if retry_partial else ""
            known = {
                row[0]
                for row in db.execute(
                    "SELECT date::VARCHAR FROM days" + clause
                ).fetchall()
            }
        pending = [day for day in days if day not in known]
        # Baseline and last session are independently useful for coverage checks.
        if len(pending) >= 2:
            pending.insert(1, pending.pop())
        for index, day in enumerate(pending):
            for attempt in range(6):
                try:
                    result = store.sync_day(day, retry_partial=retry_partial)
                    break
                except SourceDenied:
                    raise
                except (
                    requests.ConnectionError,
                    requests.Timeout,
                    requests.HTTPError,
                    ValueError,
                ):
                    if attempt == 5:
                        raise
                    time.sleep(min(120, 3 * 2**attempt))
            if result["state"] == "unpublished":
                print(f"{day} 无上游记录，保留缺口。", flush=True)
            if index % 10 == 0 or index == len(pending) - 1:
                print(json.dumps(store.status(), ensure_ascii=False), flush=True)
            time.sleep(0.25)


def main() -> None:
    """Parse local CLI commands for on-demand daily updates or resumable history."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "backfill",
            "sync",
            "status",
            "disclosures",
            "audit",
            "coverage",
            "gap-prices",
            "baostock-prices",
        ],
    )
    parser.add_argument(
        "--retry-partial",
        action="store_true",
        help="Revisit partial days as well as unpublished days.",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=os.environ.get("STOCK_RESEARCH_HOME")
        or Path(__file__).resolve().parents[1] / "runtime",
    )
    parser.add_argument(
        "--lease-seconds",
        type=float,
        default=5,
        help="BaoStock session slice, 2 to 30 seconds (default 5).",
    )
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument(
        "--end", default=datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    )
    args = parser.parse_args()
    store = EquityStore(args.workspace)
    if args.action == "backfill":
        backfill(
            store,
            args.start,
            args.end,
            retry_partial=args.retry_partial,
        )
    elif args.action == "disclosures":
        from .disclosures import fetch_disclosures

        print(json.dumps(fetch_disclosures(store), ensure_ascii=False))
    elif args.action == "gap-prices":
        from .gap_prices import fill_gap_prices

        print(
            json.dumps(fill_gap_prices(store, args.start, args.end), ensure_ascii=False)
        )
    elif args.action == "baostock-prices":
        from .baostock_prices import fill_baostock_prices

        print(
            json.dumps(
                fill_baostock_prices(
                    store,
                    args.start,
                    args.end,
                    lease_seconds=args.lease_seconds,
                ),
                ensure_ascii=False,
            )
        )
    elif args.action == "coverage":
        from .coverage import coverage

        print(json.dumps(coverage(store, args.start, args.end), ensure_ascii=False))
    elif args.action == "audit":
        from .audit import AuditLog

        print(json.dumps(AuditLog(store).run(args.end), ensure_ascii=False))
    elif args.action == "sync":
        from . import sync_latest

        print(json.dumps(sync_latest(args.workspace, args.end), ensure_ascii=False))
    else:
        print(json.dumps(store.status(), ensure_ascii=False))


if __name__ == "__main__":
    main()
