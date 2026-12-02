"""Isolated BaoStock calls for dated whole-market observations and classifications."""

from __future__ import annotations

import contextlib
import json
import os
import re
import socket
import subprocess
import sys
from time import sleep
from datetime import date, timedelta
from pathlib import Path

import baostock as bs
import pandas as pd

from ..baostock_feed import _login, _query_rows
from ..provider_session import ProviderError, provider_session_lock
from ..universe import _canonical, _usable_code


def _frame(frame: pd.DataFrame) -> dict:
    return {"columns": frame.columns.tolist(), "rows": frame.values.tolist()}


def _collect(request: dict) -> dict:
    """Read all network tables in a single already serialized SDK session.

    Args:
        request: Provider operation, ISO date and optional scope controls.

    Returns:
        Source tables used by a daily, calendar or historical classification update.
    """
    socket.setdefaulttimeout(90)
    day = request["as_of"]
    _login()
    try:
        if request["operation"] == "sectors":
            return {"sectors": _frame(_query_rows(bs.query_stock_industry, date=day))}
        start = (
            request.get("calendar_start")
            or (date.fromisoformat(day) - timedelta(days=35)).isoformat()
        )
        calendar = _query_rows(bs.query_trade_dates, start_date=start, end_date=day)
        open_days = calendar.loc[calendar.is_trading_day.eq("1"), "calendar_date"]
        result = {"calendar": _frame(calendar)}
        if open_days.empty or request["operation"] == "calendar":
            return result
        latest = open_days.iloc[-1]
        result["date"] = latest
        result["raw"] = _frame(_query_rows(bs.query_daily_history_k_AStock, date=latest))
        if not result["raw"]["rows"]:
            return result
        members = _query_rows(bs.query_all_stock, latest)
        result["members"] = _frame(members)
        known = set(request.get("known_symbols", []))
        new_codes = {
            code
            for code in members.code
            if _usable_code(code, latest) and _canonical(code) not in known
        }
        if new_codes:
            basic = _query_rows(bs.query_stock_basic)
            new_listings = basic.loc[basic.code.isin(new_codes)]
            if set(new_listings.code) != new_codes or new_listings.code.duplicated().any():
                raise ValueError("新股上市资料与真实在市清单不一致。")
            result["new_listings"] = _frame(new_listings)

        result["events"] = _frame(_query_rows(bs.query_daily_adjust_factor, date=latest))
        if request.get("include_sectors", True):
            result["sectors"] = _frame(_query_rows(bs.query_stock_industry, date=latest))
        return result
    finally:
        bs.logout()


def is_transient_error(detail: str) -> bool:
    """Identify transient network/session errors while honoring explicit access denials."""
    if re.search(
        r"100010(?:0[2-9]|11)|黑名单|权限不足|登录数.*上限|forbidden|access denied", detail, re.I
    ):
        return False
    return bool(
        re.search(
            r"1000200[1-8]|10001001|超时|网络接收错误|timed out|connection (?:reset|refused|aborted)"
            r"|network is (?:down|unreachable)|no route to host|broken pipe",
            detail,
            re.I,
        )
    )


def fetch_provider(request: dict) -> dict:
    """Serialize a bounded, process-isolated request to the whole-market API.

    Args:
        request: ISO as_of, operation (daily, calendar or sectors), optional calendar start.

    Returns:
        Dated source tables with the original provider field names.
    """
    if request.get("operation") not in {"daily", "calendar", "sectors"}:
        raise ValueError("未知的全市场数据操作。")
    date.fromisoformat(request["as_of"])
    for attempt in range(4):
        try:
            return _fetch_once(request)
        except ProviderError as error:
            detail = str(error)
            if attempt == 3 or not is_transient_error(detail):
                raise
            sleep(15 * 2**attempt)
    raise AssertionError("unreachable")


def _fetch_once(request: dict) -> dict:
    """Hold the shared SDK slot for one operation, releasing it during any backoff."""
    with provider_session_lock() as descriptor:
        try:
            result = subprocess.run(
                [sys.executable, "-m", "StockResearch.datahub.provider"],
                cwd=Path(__file__).resolve().parents[2],
                input=json.dumps(request),
                text=True,
                capture_output=True,
                timeout=240,
                pass_fds=(descriptor,),
                env={**os.environ, "STOCKRESEARCH_BAOSTOCK_LOCK_FD": str(descriptor)},
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise ProviderError("BaoStock 全市场按日请求超时，可重新同步。") from error
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        raise ProviderError(
            detail[-1] if detail else f"全市场数据进程退出，状态 {result.returncode}。"
        )
    return json.loads(result.stdout)


if __name__ == "__main__":
    with provider_session_lock(), contextlib.redirect_stdout(sys.stderr):
        packet = _collect(json.load(sys.stdin))
    print(json.dumps(packet, ensure_ascii=False))
