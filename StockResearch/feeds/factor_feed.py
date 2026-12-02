"""Fetch provider-published daily stock factor observations in an isolated BaoStock session."""

from __future__ import annotations

import contextlib
import json
import socket
import sys

import baostock as bs
import pandas as pd

from StockResearch.feeds.baostock_feed import FeedError, _date_chunks, _rows
from StockResearch.feeds.provider_session import provider_session_lock


def _stock_fields(
    symbol: str,
    start: str,
    end: str,
    fields: list[str],
) -> pd.DataFrame:
    """Retrieve dated raw-close and requested provider fields for one canonical stock.

    Args:
        symbol: Canonical Shanghai/Shenzhen symbol, e.g. 600036.SH.
        start: First calendar date, ISO format.
        end: Last calendar date, ISO format.
        fields: Native daily valuation/turnover column names.

    Returns:
        Long table of vendor values with date and canonical symbol keys.
    """
    digits, exchange = symbol.split(".")
    code = f"{exchange.lower()}.{digits}"
    columns = ",".join(["date", "code", "close", *fields])
    pages = []
    for left, right in _date_chunks(start, end):
        response = bs.query_history_k_data_plus(
            code,
            columns,
            start_date=left,
            end_date=right,
            frequency="d",
            adjustflag="3",
        )
        pages.append(_rows(response))
    frame = pd.concat(pages, ignore_index=True)
    if frame.empty or not frame.pop("code").eq(code).all():
        raise FeedError(f"{symbol} 因子接口没有返回正确的股票记录。")
    if frame["date"].duplicated().any() or not frame["date"].between(start, end).all():
        raise FeedError(f"{symbol} 因子接口返回重复日期或范围外记录。")
    return frame.assign(symbol=symbol)


@provider_session_lock()
def fetch(request: dict) -> dict:
    """Fetch all requested remote fields in one isolated provider login.

    Args:
        request: JSON object with symbols, start, end and native field names.

    Returns:
        SDK version and all raw records including missing provider cells.
    """
    login = bs.login()
    if login.error_code != "0":
        raise FeedError(f"BaoStock 因子登录失败 {login.error_code}: {login.error_msg}")
    try:
        frames = [
            _stock_fields(
                symbol,
                request["start"],
                request["end"],
                request["fields"],
            )
            for symbol in request["symbols"]
        ]
        return {"sdk_version": bs.__version__, "rows": pd.concat(frames).to_dict("records")}
    finally:
        bs.logout()


if __name__ == "__main__":
    socket.setdefaulttimeout(20)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = fetch(json.load(sys.stdin))
        json.dump(result, sys.stdout, allow_nan=False)
    except Exception as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1) from error
