"""Obtain explicitly unadjusted Tencent closing prices for dated retired-stock disclosures."""

from __future__ import annotations

from datetime import date
import math
import time

import pandas as pd
import requests

from .source import SourceDenied
from .store import EquityStore


def raw_closes(
    symbol: str,
    start: str,
    end: str,
    sessions: set[str],
) -> pd.DataFrame:
    """Read one bounded unadjusted price range, enforcing the issuer, dates, and trading calendar.

    Args:
        symbol: Canonical stock code from a verified disclosure interval.
        start: Inclusive ISO first date of a window shorter than 640 exchange sessions.
        end: Inclusive ISO last date of the window.
        sessions: Complete local exchange calendar in the requested reporting period.

    Returns:
        Frame [observed stock-days, symbol/date/close], retaining only actual quotes.
    """
    code = symbol[-2:].lower() + symbol[:6]
    response = requests.get(
        "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
        params={"param": f"{code},day,{start},{end},640,"},
        timeout=(8, 25),
    )
    if response.status_code in {401, 403, 429} or (
        response.status_code == 501 and "waf.tencent.com" in response.text[:2000]
    ):
        raise SourceDenied(
            f"腾讯历史收盘价返回 HTTP {response.status_code}，停止本轮补价。"
        )
    response.raise_for_status()
    body = response.json()
    if body.get("code") != 0:
        raise ValueError(f"腾讯历史收盘价请求失败：{str(body.get('msg'))[:120]}")
    data = body.get("data") or {}
    series = data.get(code) if isinstance(data, dict) else None
    if series and ("qfqday" in series or "hfqday" in series) and "day" not in series:
        raise ValueError(f"{symbol} 上游只返回复权价格，未用于计算市值。")
    records = []
    for row in (series or {}).get("day", []):
        day = date.fromisoformat(row[0]).isoformat()
        price = float(row[2])
        if (
            not start <= day <= end
            or day not in sessions
            or not math.isfinite(price)
            or price <= 0
        ):
            raise ValueError(f"{symbol} 原始行情存在日期或价格异常。")
        records.append({"symbol": symbol, "date": day, "close": price})
    frame = pd.DataFrame(records, columns=["date", "symbol", "close"])
    if frame.date.duplicated().any():
        raise ValueError(f"{symbol} 的腾讯收盘价记录重复。")
    return frame


def _download_window(
    symbol: str,
    begin: str,
    finish: str,
    sessions: set[str],
) -> pd.DataFrame:
    """Retry temporary network failures only. Preserve explicit access and rate-limit responses."""
    for attempt in range(3):
        try:
            return raw_closes(
                symbol,
                begin,
                finish,
                sessions,
            )
        except (
            requests.Timeout,
            requests.ConnectionError,
            requests.HTTPError,
        ) as error:
            if attempt == 2 or (
                error.response is not None and error.response.status_code == 501
            ):
                raise
            time.sleep(2**attempt)
    raise RuntimeError("未能请求历史收盘价。")


def fill_gap_prices(store: EquityStore, start: str, end: str) -> dict:
    """Fetch retired stocks' observed closes with independent stock-window checkpoints.

    Args:
        store: Workspace with verified Shanghai/Shenzhen sessions and disclosure intervals.
        start: Inclusive first requested date, YYYY-MM-DD.
        end: Inclusive last requested date, YYYY-MM-DD.

    Returns:
        Counts of downloaded windows and unique stored unadjusted closing prices.
    """
    if not store.hub.covers_calendar(start, end):
        raise ValueError("缺少已核实的完整交易日历。")
    sessions = set(store.hub.sessions(start, end))
    if not sessions:
        raise ValueError("请求区间内没有已核实的交易日。")
    with store.connect() as db:
        targets = db.execute("""SELECT symbol, min(valid_from)::VARCHAR,max(valid_to)::VARCHAR
            FROM disclosure_intervals GROUP BY symbol ORDER BY symbol""").fetchall()
        done = set(
            db.execute(
                "SELECT symbol,start_date::VARCHAR,end_date::VARCHAR FROM gap_price_batches WHERE observed>0"
            ).fetchall()
        )
    failed_in_a_row = 0
    for symbol, first, last in targets:
        left, right = max(start, first), min(end, last)
        if left > right:
            continue
        for year in range(int(left[:4]), int(right[:4]) + 1, 2):
            begin = max(left, f"{year}-01-01")
            finish = min(right, f"{year + 1}-12-31")
            if (symbol, begin, finish) in done:
                continue
            try:
                quotes = _download_window(
                    symbol,
                    begin,
                    finish,
                    sessions,
                )
            except (requests.RequestException, ValueError) as error:
                with store.connect(write=True) as db:
                    db.execute(
                        "INSERT OR REPLACE INTO gap_price_errors VALUES(?,?,?,?,now())",
                        [symbol, begin, finish, str(error)[:500]],
                    )
                failed_in_a_row += 1
                if failed_in_a_row >= 3:
                    raise
                continue
            failed_in_a_row = 0
            with store.connect(write=True) as db:
                db.begin()
                if len(quotes):
                    db.register("source_quotes", quotes)
                    db.execute(
                        "INSERT OR IGNORE INTO gap_prices BY NAME SELECT * FROM source_quotes"
                    )
                db.execute(
                    "INSERT OR REPLACE INTO gap_price_batches VALUES(?,?,?,?,now())",
                    [symbol, begin, finish, len(quotes)],
                )
                db.execute(
                    "DELETE FROM gap_price_errors WHERE symbol=? AND start_date=? AND end_date=?",
                    [symbol, begin, finish],
                )
                db.commit()
            time.sleep(0.12)
    with store.connect() as db:
        rows, stocks = db.execute(
            "SELECT count(*),count(DISTINCT symbol) FROM gap_prices"
        ).fetchone()
        batches = db.execute("SELECT count(*) FROM gap_price_batches").fetchone()[0]
        failures = db.execute("SELECT count(*) FROM gap_price_errors").fetchone()[0]
    return {
        "stored_raw_closes": rows,
        "stocks": stocks,
        "examined_windows": batches,
        "failed_windows": failures,
    }


def available_closes(
    store: EquityStore,
    start: str,
    end: str,
    symbols: list[str],
) -> pd.DataFrame:
    """Choose an observed BaoStock raw close, then an independently dated Tencent raw close.

    Args:
        store: Research workspace containing canonical bars and supplementary price snapshots.
        start: Inclusive first ISO date.
        end: Inclusive last ISO date.
        symbols: Verified stocks with usable dated disclosures.

    Returns:
        Frame [stock-days, date/symbol/close/price_source and the two original raw prices].
    """
    history = store.hub._window(
        symbols,
        start,
        end,
        "bars",
        "date,symbol,close",
    )
    with store.hub.side.connection() as db:
        daily = db.execute(
            """SELECT date,symbol,close FROM bars WHERE date BETWEEN ? AND ?
            AND symbol IN (SELECT unnest(?))""",
            [start, end, symbols],
        ).df()
    with store.connect() as db:
        additional = db.execute(
            """SELECT date,symbol,close FROM baostock_gap_prices WHERE date BETWEEN ? AND ?
            AND symbol IN (SELECT unnest(?))""",
            [start, end, symbols],
        ).df()
        tencent = db.execute(
            """SELECT date,symbol,close AS tencent_close FROM gap_prices WHERE date BETWEEN ? AND ?
            AND symbol IN (SELECT unnest(?))""",
            [start, end, symbols],
        ).df()
    baostock = (
        pd.concat([history, daily, additional], ignore_index=True)
        .drop_duplicates(["date", "symbol"])
        .rename(columns={"close": "baostock_close"})
    )
    merged = baostock.merge(
        tencent,
        on=["date", "symbol"],
        how="outer",
        validate="one_to_one",
    )
    merged["close"] = merged.baostock_close.combine_first(merged.tencent_close)
    merged["price_source"] = "Tencent"
    merged.loc[merged.baostock_close.notna(), "price_source"] = "BaoStock"
    return merged.loc[merged.close.gt(0)]
