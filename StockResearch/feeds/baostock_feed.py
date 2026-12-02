"""Download raw and adjusted A-share bars in a bounded, isolated BaoStock session."""

from __future__ import annotations

import contextlib
import json
import socket
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from time import sleep
from typing import Any, Callable, Iterator

import baostock as bs
from baostock.common import context as sdk_context
import pandas as pd

from StockResearch.storage.factor_sources import NATIVE_FIELDS
from StockResearch.feeds.provider_session import provider_session_lock


PRICE_FIELDS = ("open", "high", "low", "close")
RAW_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,tradestatus,isST,adjustflag"
ADJUSTED_FIELDS = "date,code,open,high,low,close,adjustflag"


class FeedError(ValueError):
    """The online source did not deliver a complete, internally consistent response."""


class _SessionExpired(FeedError):
    """BaoStock explicitly invalidated the active session."""


class _AdjustmentMismatch(FeedError):
    """A price row has a different adjustment basis from the requested one."""


def _login() -> None:
    """Start a BaoStock session or raise with the provider's diagnostic."""
    login = bs.login()
    if login.error_code != "0":
        raise FeedError(f"BaoStock 登录失败 {login.error_code}: {login.error_msg}")


def _query_rows(query: Callable[..., Any], *args: Any, **kwargs: Any) -> pd.DataFrame:
    """Retry the current read once after a provider-declared session expiry.

    Args:
        query: Read-only BaoStock SDK query.
        args: Positional query parameters.
        kwargs: Named query parameters.

    Returns:
        Complete observations from one successful query, across all its pages.
    """
    try:
        return _rows(query(*args, **kwargs))
    except _SessionExpired:
        # login() creates a socket before releasing the previous one in SDK 0.9.30.
        expired_socket = getattr(sdk_context, "default_socket", None)
        if expired_socket is not None:
            expired_socket.close()
        sleep(1)
        _login()
        return _rows(query(*args, **kwargs))


def _rows(result: Any) -> pd.DataFrame:
    """Read every provider page and surface errors from the final page as well."""
    records = []
    while result.error_code == "0" and result.next():
        records.append(result.get_row_data())
    if result.error_code == "10001001":
        raise _SessionExpired(f"BaoStock {result.error_code}: {result.error_msg}")
    if result.error_code != "0":
        raise FeedError(f"BaoStock {result.error_code}: {result.error_msg}")
    return pd.DataFrame.from_records(records, columns=result.fields)


def _date_chunks(start: str, end: str) -> Iterator[tuple[str, str]]:
    """Keep each query below the provider's 2,000-row daily page size."""
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    while first <= last:
        right = min(last, date(first.year + 6, 12, 31))
        yield first.isoformat(), right.isoformat()
        first = right + timedelta(days=1)


def _bars(
    code: str,
    start: str,
    end: str,
    adjustment: str,
    include_fundamentals: bool = False,
    prefix_basis: tuple[pd.DataFrame, str, Decimal] | None = None,
) -> pd.DataFrame:
    """Fetch a consistent series in the explicitly requested adjustment convention.

    Args:
        code: BaoStock identifier with exchange prefix.
        start: First requested calendar date, ISO format.
        end: Final closed calendar date, ISO format.
        adjustment: Provider code 3 for raw or 2 for pre-adjusted data.
        include_fundamentals: Also request native valuation and turnover observations.
        prefix_basis: Independent raw bars, first neutral event date and its cumulative
            forward multiplier. Native event-day OHLC must verify the multiplier.

    Returns:
        Native observations with unique date and code keys.
    """
    fields = RAW_FIELDS if adjustment == "3" else ADJUSTED_FIELDS
    if adjustment == "3" and include_fundamentals:
        fields = ",".join([fields, *NATIVE_FIELDS.values()])
    frames = []
    for first, last in _date_chunks(start, end):
        result = _query_rows(
            bs.query_history_k_data_plus,
            code,
            fields,
            start_date=first,
            end_date=last,
            frequency="d",
            adjustflag=adjustment,
        )
        frames.append(result)
    series = pd.concat(frames, ignore_index=True)
    if series.empty or series["date"].duplicated().any():
        raise FeedError(f"{code} 日期为空或包含重复观测。")
    if not series["code"].eq(code).all():
        raise FeedError(f"{code} 行情代码与请求不一致。")
    unexpected = series.loc[series["adjustflag"].ne(adjustment)]
    if not unexpected.empty:
        if adjustment != "2" or prefix_basis is None or not unexpected.adjustflag.eq("3").all():
            raise _AdjustmentMismatch(f"{code} 的 {unexpected.date.iloc[0]} 复权标记与请求不一致。")
        raw, event_day, multiplier = prefix_basis
        expected = raw.set_index("date")
        observed = unexpected.set_index("date")
        if not observed.index.isin(expected.index).all() or max(observed.index) >= event_day:
            raise _AdjustmentMismatch(f"{code} 缺少可独立核查的首事件前原始行情。")
        event_quote = _bars(
            code,
            event_day,
            event_day,
            "2",
        ).iloc[0]
        for field in PRICE_FIELDS:
            reference = expected.loc[observed.index, field].map(Decimal)
            if not observed[field].map(Decimal).eq(reference).all():
                raise _AdjustmentMismatch(f"{code} 标错复权的 {field} 与独立原价不一致。")
            if Decimal(event_quote[field]) != Decimal(expected.at[event_day, field]) * multiplier:
                raise _AdjustmentMismatch(
                    f"{code} 的首个事件因子与供应商当日原生前复权 {field} 不符。"
                )
            series.loc[unexpected.index, field] = (reference * multiplier).map(str).to_numpy()
        series.attrs["adjustment_evidence"] = {
            "reconstructed_dates": sorted(observed.index),
            "first_neutral_event": event_day,
            "verified_forward_factor": str(multiplier),
            "checks": "raw OHLC, contiguous preclose, event back factor and four native adjusted event-day prices",
        }
    if not series["date"].between(start, end).all():
        raise FeedError(f"{code} 收到范围外观测。")
    return series.drop(columns=["code", "adjustflag"])


@dataclass
class StockBatch:
    """Decoded reference information and daily price records for one stock."""

    listing: dict[str, str]
    bars: pd.DataFrame


def _lookup_listing(symbol: str, code: str) -> dict:
    """Verify the provider stock type when the caller has not pinned a verified inventory."""
    basic = _query_rows(bs.query_stock_basic, code=code)
    if len(basic) != 1 or basic.iloc[0]["type"] != "1" or basic.iloc[0]["code"] != code:
        raise FeedError(f"{symbol} 未经 BaoStock 确认为沪深 A 股普通股票。")
    listing = basic.iloc[0]
    return {
        "symbol": symbol,
        "name": listing["code_name"],
        "ipo_date": listing["ipoDate"],
        "delist_date": listing["outDate"],
        "listing_status": listing["status"],
    }


def _event_adjusted_bars(code: str, raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the vendor's effective forward factors, with native prices before the first event.

    Args:
        code: BaoStock security key.
        raw: Provider raw bars with ISO dates and unrounded OHLC price strings.

    Returns:
        The same dates and four adjusted prices. A precedential event is required
        on each calculated date. Any leading interval without one uses native qfq.
    """
    first, last = raw["date"].min(), raw["date"].max()
    events = _query_rows(
        bs.query_adjust_factor,
        code,
        start_date="1990-01-01",
        end_date=last,
    )
    if events.empty:
        return _bars(
            code,
            first,
            last,
            "2",
        )
    event_dates = events["dividOperateDate"]
    if (
        not events["code"].eq(code).all()
        or event_dates.duplicated().any()
        or not event_dates.between("1990-01-01", last).all()
    ):
        raise FeedError(f"{code} 复权事件存在代码、日期或唯一性错误。")
    factors = events.set_index("dividOperateDate")["foreAdjustFactor"].map(Decimal).sort_index()
    if any(not value.is_finite() or value <= 0 for value in factors):
        raise FeedError(f"{code} 向前复权因子缺失或非正。")

    prices = raw.loc[:, ["date", *PRICE_FIELDS]].set_index("date")
    daily_factors = factors.reindex(prices.index, method="ffill")
    covered = prices.loc[daily_factors.notna()].copy()
    for field in PRICE_FIELDS:
        # Preserve every published decimal place when multiplying native prices.
        covered[field] = covered[field].map(Decimal).mul(daily_factors.loc[covered.index]).map(str)
    frames = [covered.reset_index()]
    missing_dates = daily_factors.index[daily_factors.isna()]
    if not missing_dates.empty:
        # The first recorded event can be a neutral initialization. In that case
        # its cumulative multiplier also applies to preceding IPO prices.
        first_event = factors.index[0]
        initial = raw.loc[raw.date.le(first_event)].sort_values("date")
        links_match = "preclose" in initial and (
            initial.preclose.iloc[1:].map(Decimal).tolist()
            == initial.close.iloc[:-1].map(Decimal).tolist()
        )
        neutral = (
            first_event in prices.index
            and links_match
            and "backAdjustFactor" in events
            and "adjustFactor" in events
            and Decimal(events.set_index("dividOperateDate").at[first_event, "backAdjustFactor"])
            == Decimal(1)
            and Decimal(events.set_index("dividOperateDate").at[first_event, "adjustFactor"])
            == Decimal(1)
        )
        evidence = {"prefix_basis": (raw, first_event, factors.loc[first_event])} if neutral else {}
        frames.append(
            _bars(
                code,
                missing_dates.min(),
                missing_dates.max(),
                "2",
                **evidence,
            )
        )
    combined = pd.concat(frames, ignore_index=True)
    if frames[-1].attrs.get("adjustment_evidence"):
        combined.attrs["adjustment_evidence"] = frames[-1].attrs["adjustment_evidence"]
    return combined


def _fetch_stock(
    symbol: str,
    start: str,
    end: str,
    include_fundamentals: bool = False,
    known_listing: dict | None = None,
    adjustment_method: str = "provider",
) -> StockBatch:
    """Check the instrument type and pair adjusted with actual exchange prices.

    Args:
        symbol: Canonical A-share stock identifier.
        start: Requested start date.
        end: Requested end date.
        include_fundamentals: Include the five source factors in the same raw-price query.
        known_listing: Previously verified inventory metadata for this exact symbol.
        adjustment_method: "provider" queries daily qfq, "events" uses BaoStock's event factors.

    Returns:
        Reference data and one row per native stock session.
    """
    number, exchange = symbol.split(".")
    code = f"{exchange.lower()}.{number}"
    metadata = known_listing or _lookup_listing(symbol, code)
    raw = _bars(
        code,
        start,
        end,
        "3",
        include_fundamentals=include_fundamentals,
    )
    if adjustment_method == "events":
        adjusted = _event_adjusted_bars(code, raw)
    else:
        try:
            adjusted = _bars(
                code,
                start,
                end,
                "2",
            )
        except _AdjustmentMismatch:
            adjusted = _event_adjusted_bars(code, raw)
    if known_listing is not None and adjusted.attrs.get("adjustment_evidence"):
        metadata = {**metadata, "adjustment_evidence": adjusted.attrs["adjustment_evidence"]}
    adjusted = adjusted.rename(columns={field: f"adj_{field}" for field in PRICE_FIELDS})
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
    numeric = [
        *PRICE_FIELDS,
        "preclose",
        "volume",
        "amount",
        *[f"adj_{k}" for k in PRICE_FIELDS],
    ]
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
    if include_fundamentals:
        for name, native in NATIVE_FIELDS.items():
            # A missing valuation is an observation with unknown value, distinct from zero.
            values = pd.to_numeric(paired.pop(native).replace("", None), errors="raise")
            paired[f"baostock.{name}"] = values.astype(object).where(values.notna(), None)
    return StockBatch(metadata, paired)


def _trade_dates(start: str, end: str) -> list[str]:
    """Return verified trading dates for the full requested calendar interval."""
    calendar = _query_rows(bs.query_trade_dates, start_date=start, end_date=end)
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
    return sessions


@provider_session_lock()
def fetch(
    symbols: list[str],
    start: str,
    end: str,
    include_fundamentals: bool = False,
    *,
    stock_ranges: dict[str, list[str]] | None = None,
    known_listings: list[dict] | None = None,
    known_sessions: list[str] | None = None,
    adjustment_method: str = "provider",
) -> dict[str, Any]:
    """Fetch securities and the exchange session calendar in a single login.

    Args:
        symbols: Unique canonical A-share identifiers.
        start: Inclusive first date, YYYY-MM-DD.
        end: Inclusive closed-session cutoff, YYYY-MM-DD.
        include_fundamentals: Add source valuations and turnover to daily observations.
        stock_ranges: Optional inclusive per-code windows, contained in the batch interval.
        known_listings: Verified universe entries with symbol, ipo_date and delist_date.
        known_sessions: The verified market trading calendar, including the batch dates.
        adjustment_method: "provider" for direct adjusted bars, "events" for verified
            effective-date factors and native qfq wherever no preceding event exists.

    Returns:
        Provider version, trade dates, listings and paired raw/qfq bars.
    """
    if not symbols or len(set(symbols)) != len(symbols):
        raise FeedError("行情批次应包含至少一只股票，且代码不得重复。")
    if adjustment_method not in {"provider", "events"}:
        raise FeedError(f"未知前复权来源 {adjustment_method!r}。")
    if start > end:
        raise FeedError("请求起始日期晚于结束日期。")
    references = {row["symbol"]: row for row in known_listings or []}
    if known_listings is not None and (
        len(known_listings) != len(references) or not set(symbols) <= references.keys()
    ):
        raise FeedError("已知证券清单重复或未覆盖整个批次。")
    windows = {}
    for symbol in symbols:
        listing = references.get(symbol, {})
        first = max(start, listing.get("first_session", start))
        last = min(end, listing.get("last_session", end))
        if stock_ranges is not None:
            bounds = stock_ranges.get(symbol, [])
            if len(bounds) != 2 or not first <= bounds[0] <= bounds[1] <= last:
                raise FeedError(f"{symbol} 的抓取日期缺失或越界。")
            first, last = bounds
        if first > last:
            raise FeedError(f"{symbol} 在请求区间内没有上市交易日。")
        windows[symbol] = (first, last)

    _login()
    try:
        if known_sessions is None:
            sessions = _trade_dates(start, end)
        else:
            sessions = [day for day in known_sessions if start <= day <= end]
            if not sessions or sessions != sorted(set(sessions)):
                raise FeedError("已知交易日历为空、重复或未排序。")
        batches = []
        for symbol in symbols:
            first, last = windows[symbol]
            batches.append(
                _fetch_stock(
                    symbol,
                    first,
                    last,
                    include_fundamentals=include_fundamentals,
                    known_listing=references.get(symbol),
                    adjustment_method=adjustment_method,
                )
            )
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
    socket.setdefaulttimeout(30)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            payload = fetch(
                request["symbols"],
                request["start"],
                request["end"],
                include_fundamentals=request.get("include_fundamentals", False),
                stock_ranges=request.get("stock_ranges"),
                known_listings=request.get("known_listings"),
                known_sessions=request.get("known_sessions"),
                adjustment_method=request.get("adjustment_method", "provider"),
            )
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
