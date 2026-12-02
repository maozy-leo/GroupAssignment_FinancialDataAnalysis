"""Reconstruct the historical Shanghai/Shenzhen ordinary-share universe from BaoStock."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
from tempfile import NamedTemporaryFile

import baostock as bs
import pandas as pd

from StockResearch.feeds.baostock_feed import FeedError, _rows
from StockResearch.storage.market import _requested_range
from StockResearch.feeds.provider_session import provider_session_lock


EQUITY_CODE = re.compile(r"sh\.(?:60\d{4}|688\d{3})|sz\.(?:00[0-3]\d{3}|30[012]\d{3})")
# The provider backfills the successor's price history and reports the company's
# original listing date. Historical stock counts must use the effective code date.
CODE_CHANGES = {
    "sz.302132": {
        "first_date": "2025-02-17",
        "previous_code": "sz.300114",
        "source": "https://disc.static.szse.cn/disc/disk03/finalpage/2025-02-15/cedb693a-f5ee-4463-9682-ea33d406b569.PDF",
    },
}


def _canonical(code: str) -> str:
    venue, number = code.split(".")
    return f"{number}.{venue.upper()}"


def _usable_code(code: str, day: str) -> bool:
    change = CODE_CHANGES.get(code)
    return bool(EQUITY_CODE.fullmatch(code)) and (not change or change["first_date"] <= day)


def _listing_windows(basic: pd.DataFrame, sessions: list[str]) -> list[dict]:
    """Intersect vendor listing intervals with the requested trading calendar.

    Args:
        basic: All securities, including deceased firms, as returned by BaoStock.
        sessions: Sorted ISO session dates.

    Returns:
        Canonical symbols and their inclusive download bounds, in security code order.
    """
    shares = basic.loc[basic["type"].eq("1") & basic["code"].str.fullmatch(EQUITY_CODE)]
    if shares.empty or shares["code"].duplicated().any():
        raise FeedError("沪深普通股基础资料为空或代码重复。")

    listings = []
    for row in shares.itertuples(index=False):
        if not row.ipoDate or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row.ipoDate):
            raise FeedError(f"{row.code} 上市日期缺失或无效。")
        if row.status not in {"0", "1"} or (row.status == "0" and not row.outDate):
            raise FeedError(f"{row.code} 证券状态或终止日期缺失。")
        change = CODE_CHANGES.get(row.code, {})
        valid_from = max(row.ipoDate, change.get("first_date", row.ipoDate))
        left = bisect_left(sessions, valid_from)
        right = bisect_left(sessions, row.outDate) if row.outDate else len(sessions)
        if right <= left:
            continue
        listings.append(
            {
                "symbol": _canonical(row.code),
                "name": row.code_name,
                "ipo_date": row.ipoDate,
                "delist_date": row.outDate or None,
                "listing_status": row.status,
                "first_session": sessions[left],
                "last_session": sessions[right - 1],
                "expected_rows": right - left,
            }
        )
    return sorted(listings, key=lambda row: row["symbol"])


def _verify_endpoints(
    listings: list[dict],
    sessions: list[str],
    endpoints: dict[str, pd.DataFrame],
) -> dict[str, int]:
    """Compare reconstructed counts and identifiers with dated provider universes.

    Args:
        listings: Canonical download bounds for each qualifying security.
        sessions: Sorted ISO session dates.
        endpoints: Complete first- and last-session provider responses keyed by date.

    Returns:
        Verified stock count at both endpoints.
    """
    endpoint_counts = {}
    for day in {sessions[0], sessions[-1]}:
        expected = {s["symbol"] for s in listings if s["first_session"] <= day <= s["last_session"]}
        natives = endpoints[day]["code"]
        observed = {_canonical(code) for code in natives if _usable_code(code, day)}
        if expected != observed or natives.duplicated().any():
            raise FeedError(
                f"{day} 证券清单校验不符，缺少 {len(expected - observed)} 个，多出 {len(observed - expected)} 个。"
            )
        endpoint_counts[day] = len(expected)

    return endpoint_counts


def _build_manifest(
    basic: pd.DataFrame,
    calendar: pd.DataFrame,
    endpoints: dict[str, pd.DataFrame],
    start: str,
    end: str,
) -> dict:
    """Derive security-date bounds and verify them against independently queried endpoint lists.

    Args:
        basic: Complete query_stock_basic table, including expired securities.
        calendar: Every calendar day in the requested range with is_trading_day.
        endpoints: query_all_stock tables keyed by first and last trading date.
        start: Inclusive requested calendar start.
        end: Inclusive closed-calendar cutoff.

    Returns:
        Serializable reference manifest. expected_rows counts listed exchange sessions
        including halts, not yet downloaded price observations.
    """
    days = pd.date_range(start, end).strftime("%Y-%m-%d").tolist()
    if (
        calendar["calendar_date"].tolist() != days
        or not calendar["is_trading_day"].isin(["0", "1"]).all()
    ):
        raise FeedError("全市场证券池查询未取得完整交易日历。")
    sessions = calendar.loc[calendar["is_trading_day"].eq("1"), "calendar_date"].tolist()
    if not sessions:
        raise FeedError("请求范围内没有交易日。")

    listings = _listing_windows(basic, sessions)
    endpoint_counts = _verify_endpoints(listings, sessions, endpoints)

    markets = Counter(item["symbol"][-2:] for item in listings)
    manifest = {
        "source": "BaoStock query_stock_basic + query_trade_dates + query_all_stock",
        "scope": "SH/SZ ordinary A shares, including delisted stocks; excludes Beijing, B shares and CDRs",
        "start": start,
        "end": end,
        "sessions": sessions,
        "listings": listings,
        "session_count": len(sessions),
        "symbol_count": len(listings),
        "expected_rows": sum(item["expected_rows"] for item in listings),
        "active_at_start": endpoint_counts[sessions[0]],
        "active_at_end": endpoint_counts[sessions[-1]],
        "exchange_counts": dict(sorted(markets.items())),
        "code_changes": CODE_CHANGES,
    }
    canonical = json.dumps(
        manifest,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    manifest["content_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    manifest["created_at"] = datetime.now(timezone.utc).isoformat()
    return manifest


@provider_session_lock()
def discover_universe(start: str, end: str) -> dict:
    """Fetch a historical ordinary-share universe and an exchange-session row budget.

    Args:
        start: Inclusive start, YYYY-MM-DD.
        end: Inclusive end, YYYY-MM-DD in the Shanghai timezone.

    Returns:
        Verified manifest with per-security first/last sessions and counts by exchange.
        The driver should run in a dedicated process, as the SDK uses one global session.
    """
    start, end = _requested_range(start, end)
    login = bs.login()
    if login.error_code != "0":
        raise FeedError(f"BaoStock 登录失败 {login.error_code}: {login.error_msg}")
    try:
        basic = _rows(bs.query_stock_basic())
        calendar = _rows(bs.query_trade_dates(start_date=start, end_date=end))
        sessions = calendar.loc[calendar["is_trading_day"].eq("1"), "calendar_date"]
        if sessions.empty:
            raise FeedError("请求范围内没有交易日。")
        endpoints = {
            day: _rows(bs.query_all_stock(day)) for day in {sessions.iloc[0], sessions.iloc[-1]}
        }
        return _build_manifest(
            basic,
            calendar,
            endpoints,
            start,
            end,
        )
    finally:
        bs.logout()


def write_universe(manifest: dict, path: Path) -> None:
    """Atomically publish the verified reference without replacing an older file on failure.

    Args:
        manifest: Output from discover_universe.
        path: Local JSON destination.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(
                manifest,
                stream,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="核对沪深历史普通股清单")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    socket.setdefaulttimeout(30)
    with redirect_stdout(sys.stderr):
        inventory = discover_universe(args.start, args.end)
    write_universe(inventory, args.output)
    print(
        json.dumps(
            {
                k: v
                for k, v in inventory.items()
                if k not in {"listings", "sessions", "code_changes"}
            },
            ensure_ascii=False,
        )
    )
