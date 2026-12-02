"""Read the Eastmoney F10 daily equity-capital report in its native shares and yuan."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import requests


URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
DAILY_REPORT = "RPT_VALUEANALYSIS_DET"
FIELDS = {
    "SECUCODE": "symbol",
    "TRADE_DATE": "date",
    "TOTAL_SHARES": "total_shares",
    "FREE_SHARES_A": "circulating_a_shares",
    "TOTAL_MARKET_CAP": "total_market_cap",
    "NOTLIMITED_MARKETCAP_A": "circulating_a_market_cap",
    "CLOSE_PRICE": "source_close",
    "PB_MRQ": "source_pb",
}
PAGE_SIZE = 8000


class SourceDenied(RuntimeError):
    """The upstream publisher explicitly denied the request or applied a rate limit."""


def fetch_report(
    report: str,
    columns: list[str],
    filters: str,
    sort_columns: list[str],
) -> list[dict]:
    """Read an entire sorted report with bounded pages and stable row counts.

    Args:
        report: Eastmoney report identifier.
        columns: Original provider column names.
        filters: Validated upstream filter expression.
        sort_columns: Stable sort keys for page traversal.

    Returns:
        Provider records, with missing values and original numeric units preserved.
    """
    output = []
    page = 1
    expected = None
    while True:
        response = requests.get(
            URL,
            params={
                "reportName": report,
                "columns": ",".join(columns),
                "sortColumns": ",".join(sort_columns),
                "sortTypes": ",".join("1" for _ in sort_columns),
                "pageSize": PAGE_SIZE,
                "pageNumber": page,
                "filter": filters,
            },
            timeout=(10, 45),
        )
        if response.status_code in {401, 403, 429}:
            raise SourceDenied(
                f"东方财富返回 HTTP {response.status_code}，停止本次同步。"
            )
        response.raise_for_status()
        body = response.json()
        result = body.get("result")
        if not result:
            if page == 1 and body.get("message") in {"返回数据为空", "暂无数据"}:
                return []
            raise ValueError(
                f"东方财富未返回有效数据：{str(body.get('message'))[:120]}"
            )
        count = int(result["count"])
        if expected is not None and expected != count:
            raise ValueError("同一次请求的分页记录数发生变动，未发布。")
        expected = count
        output.extend(result["data"])
        if page >= int(result["pages"]):
            break
        page += 1
    if len(output) != expected:
        raise ValueError("东方财富分页未覆盖其报告的全部记录。")
    return output


def normalize_day(
    rows: list[dict[str, Any]], day: str, symbols: set[str]
) -> pd.DataFrame:
    """Validate one raw date partition and select that day's eligible Shanghai/Shenzhen stocks.

    Args:
        rows: Original provider records for exactly one session.
        day: ISO trading date.
        symbols: Eligible point-in-time equity roster.

    Returns:
        Frame [observed stocks, normalized fields]; missing observations remain missing.
    """
    if not rows:
        return pd.DataFrame(columns=list(FIELDS.values()))
    raw = pd.DataFrame(rows)
    frame = raw.loc[:, list(FIELDS)].rename(columns=FIELDS)
    dates = pd.to_datetime(frame.date, errors="raise").dt.strftime("%Y-%m-%d")
    if not dates.eq(day).all():
        raise ValueError("返回日期不匹配。")
    frame = frame.loc[frame.symbol.isin(symbols)].copy()
    if frame.symbol.duplicated().any():
        raise ValueError("存在重复的股票日记录。")
    frame["date"] = day
    for field in list(FIELDS.values())[2:]:
        series = pd.to_numeric(frame[field], errors="raise")
        if not np.isfinite(series.dropna()).all() or (
            field != "source_pb" and (series < 0).any()
        ):
            raise ValueError(f"字段 {field} 含无效数值。")
        frame[field] = series
    for field in ("total_shares", "circulating_a_shares"):
        if (frame[field].dropna() % 1 != 0).any():
            raise ValueError(f"字段 {field} 不是整数股。")
    return frame.sort_values("symbol").reset_index(drop=True)


def daily_report(day: str, symbols: set[str]) -> pd.DataFrame:
    """Read one market day, returning [eligible reported securities, normalized daily fields].

    Args:
        day: ISO exchange date.
        symbols: Actual dated roster in the local stock warehouse.

    Returns:
        Source measurements in shares, RMB yuan and unadjusted yuan/share.
    """
    iso = date.fromisoformat(day).isoformat()
    rows = fetch_report(
        DAILY_REPORT,
        list(FIELDS),
        f"(TRADE_DATE='{iso}')",
        ["SECUCODE"],
    )
    return normalize_day(rows, iso, symbols)
