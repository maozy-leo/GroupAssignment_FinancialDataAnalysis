"""Download raw and adjusted A-share bars in a bounded, isolated BaoStock session."""

from __future__ import annotations

import contextlib
import json
import socket
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Iterator

import baostock as bs
import pandas as pd


PRICE_FIELDS = ("open", "high", "low", "close")
RAW_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,tradestatus,isST,adjustflag"
ADJUSTED_FIELDS = "date,code,open,high,low,close,adjustflag"


class FeedError(ValueError):
    """The online source did not deliver a complete, internally consistent response."""


def _rows(result: Any) -> pd.DataFrame:
    """Read every provider page and surface errors from the final page as well."""
    records = []
    while result.error_code == "0" and result.next():
        records.append(result.get_row_data())
    if result.error_code != "0":
        raise FeedError(f"BaoStock {result.error_code}: {result.error_msg}")
    return pd.DataFrame.from_records(records, columns=result.fields)


def _date_chunks(start: str, end: str) -> Iterator[tuple[str, str]]:
    """Keep each query below the provider's 2,000-row daily page size."""
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    while first <= last:
        right = min(last, date(first.year + 5, 12, 31))
        yield first.isoformat(), right.isoformat()
        first = right + timedelta(days=1)


def _bars(
    code: str,
    start: str,
    end: str,
    adjustment: str,
) -> pd.DataFrame:
    """Fetch a consistent series in the explicitly requested adjustment convention.

    Args:
        code: BaoStock identifier with exchange prefix.
        start: First requested calendar date, ISO format.
        end: Final closed calendar date, ISO format.
        adjustment: Provider code 3 for raw or 2 for pre-adjusted data.

    Returns:
        Native observations with unique date and code keys.
    """
    fields = RAW_FIELDS if adjustment == "3" else ADJUSTED_FIELDS
    frames = []
    for first, last in _date_chunks(start, end):
        result = bs.query_history_k_data_plus(
            code,
            fields,
            start_date=first,
            end_date=last,
            frequency="d",
            adjustflag=adjustment,
        )
        frames.append(_rows(result))
    series = pd.concat(frames, ignore_index=True)
    if series.empty or series["date"].duplicated().any():
        raise FeedError(f"{code} 日期为空或包含重复观测。")
    if not series["code"].eq(code).all() or not series["adjustflag"].eq(adjustment).all():
        raise FeedError(f"{code} 行情代码或复权标记与请求不一致。")
    if not series["date"].between(start, end).all():
        raise FeedError(f"{code} 收到范围外观测。")
    return series.drop(columns=["code", "adjustflag"])


@dataclass
class StockBatch:
    """Decoded reference information and daily price records for one stock."""

    listing: dict[str, str]
    bars: pd.DataFrame


def _fetch_stock(symbol: str, start: str, end: str) -> StockBatch:
    """Check the instrument type and pair adjusted with actual exchange prices.

    Args:
        symbol: Canonical A-share stock identifier.
        start: Requested start date.
        end: Requested end date.

    Returns:
        Reference data and one row per native stock session.
    """
    number, exchange = symbol.split(".")
    code = f"{exchange.lower()}.{number}"
    basic = _rows(bs.query_stock_basic(code=code))
    if len(basic) != 1 or basic.iloc[0]["type"] != "1" or basic.iloc[0]["code"] != code:
        raise FeedError(f"{symbol} 未经 BaoStock 确认为沪深 A 股普通股票。")
    listing = basic.iloc[0]
    metadata = {
        "symbol": symbol,
        "name": listing["code_name"],
        "ipo_date": listing["ipoDate"],
        "delist_date": listing["outDate"],
        "listing_status": listing["status"],
    }
    raw = _bars(
        code,
        start,
        end,
        "3",
    )
    adjusted = _bars(
        code,
        start,
        end,
        "2",
    ).rename(columns={field: f"adj_{field}" for field in PRICE_FIELDS})
    paired = raw.merge(
        adjusted,
        how="outer",
        on="date",
        validate="one_to_one",
        indicator=True,
    )
    if not paired["_merge"].eq("both").all():
        raise FeedError(f"{symbol} 实际价格与复权行情存在日期缺口。")
    paired = paired.drop(columns="_merge").sort_values("date")
    if (
        not paired["tradestatus"].isin(["0", "1"]).all()
        or not paired["isST"].isin(["0", "1"]).all()
    ):
        raise FeedError(f"{symbol} 交易状态或 ST 标记无效。")
    paired["tradable"] = paired.pop("tradestatus").eq("1")
    paired["is_st"] = paired.pop("isST").eq("1")
    paired["symbol"] = symbol
    numeric = [*PRICE_FIELDS, "preclose", "volume", "amount", *[f"adj_{k}" for k in PRICE_FIELDS]]
    paired[numeric] = paired[numeric].apply(pd.to_numeric, errors="coerce")
    # BaoStock can leave suspended-session turnover empty. Preserve the reported
    # price and status, treating only that session's activity as zero.
    for col in ("volume", "amount"):
        paused = ~paired["tradable"]
        paired.loc[paused, col] = paired.loc[paused, col].fillna(0)
    if paired[numeric].isna().any().any():
        raise FeedError(f"{symbol} 必需的行情数字缺失。")
    if not paired["volume"].mod(1).eq(0).all():
        raise FeedError(f"{symbol} 成交量应为整数股。")
    paired["volume"] = paired["volume"].astype("int64")
    paired["adj_factor"] = paired["adj_close"] / paired["close"]
    return StockBatch(metadata, paired)


def fetch(symbols: list[str], start: str, end: str) -> dict[str, Any]:
    """Fetch securities and the exchange session calendar in a single login.

    Args:
        symbols: Unique canonical A-share identifiers.
        start: Inclusive first date, YYYY-MM-DD.
        end: Inclusive closed-session cutoff, YYYY-MM-DD.

    Returns:
        Provider version, trade dates, listings and paired raw/qfq bars.
    """
    login = bs.login()
    if login.error_code != "0":
        raise FeedError(f"BaoStock 登录失败 {login.error_code}: {login.error_msg}")
    try:
        calendar = _rows(bs.query_trade_dates(start_date=start, end_date=end))
        if calendar.empty or not calendar["is_trading_day"].isin(["0", "1"]).all():
            raise FeedError("交易日历缺失或状态无效。")
        if (
            not calendar["calendar_date"].tolist()
            == pd.date_range(start, end).strftime("%Y-%m-%d").tolist()
        ):
            raise FeedError("交易日历未覆盖请求的完整日历范围。")
        sessions = calendar.loc[calendar["is_trading_day"] == "1", "calendar_date"].tolist()
        if not sessions:
            raise FeedError("请求区间没有沪深交易日。")
        batches = [_fetch_stock(s, start, end) for s in symbols]
        records = pd.concat([batch.bars for batch in batches], ignore_index=True)
        return {
            "sdk_version": bs.__version__,
            "sessions": sessions,
            "listings": [batch.listing for batch in batches],
            "bars": records.to_dict(orient="records"),
        }
    finally:
        bs.logout()


def main() -> None:
    """Exchange one JSON request/response with the parent research process."""
    request = json.load(sys.stdin)
    socket.setdefaulttimeout(15)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            payload = fetch(request["symbols"], request["start"], request["end"])
        json.dump(
            payload,
            sys.stdout,
            ensure_ascii=False,
            allow_nan=False,
        )
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
