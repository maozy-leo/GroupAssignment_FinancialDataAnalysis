"""Append completed Shanghai/Shenzhen trading sessions to the project database."""

from __future__ import annotations

import argparse
import socket
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import baostock as bs
import duckdb
import numpy as np
import pandas as pd
import requests

DATABASE = Path(__file__).resolve().parents[1] / "database" / "market.duckdb"
EQUITY_CODE = r"sh\.(?:60\d{4}|688\d{3})|sz\.(?:00[0-3]\d{3}|30[012]\d{3})"
OHLC = ("open", "high", "low", "close")
VALUATIONS = {
    "peTTM": "pe_ttm",
    "pbMRQ": "pb_mrq",
    "psTTM": "ps_ttm",
    "pcfNcfTTM": "pcf_ncf_ttm",
}
CAPITAL_FIELDS = {
    "SECUCODE": "symbol",
    "TRADE_DATE": "date",
    "TOTAL_MARKET_CAP": "total_market_cap",
    "NOTLIMITED_MARKETCAP_A": "circulating_a_market_cap",
}


def read_result(result: Any) -> pd.DataFrame:
    """Read a BaoStock result and report errors encountered during pagination.

    Args:
        result: SDK query result with fields and a row cursor.

    Returns:
        Source records with original column names and string values.
    """
    records = []
    while result.error_code == "0" and result.next():
        records.append(result.get_row_data())
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock {result.error_code}: {result.error_msg}")
    return pd.DataFrame(records, columns=result.fields)


def equity_rows(result: Any) -> pd.DataFrame:
    """Select Shanghai/Shenzhen ordinary shares, indexed by canonical stock code.

    Args:
        result: BaoStock result containing a code column.

    Returns:
        Records with a unique symbol index such as 600000.SH.
    """
    rows = read_result(result)
    rows = rows.loc[rows.code.str.fullmatch(EQUITY_CODE)].copy()
    rows["symbol"] = rows.code.str[3:] + "." + rows.code.str[:2].str.upper()
    if rows.symbol.duplicated().any():
        raise ValueError("BaoStock 返回重复股票代码")
    return rows.set_index("symbol")


def market_caps(day: date) -> pd.DataFrame:
    """Fetch a complete Eastmoney market-cap report for one session.

    Args:
        day: Closed trading date.

    Returns:
        Reported total and circulating A-share capitalization in yuan, indexed by symbol.
    """
    records = []
    page = 1
    expected = None
    while True:
        response = requests.get(
            "https://datacenter-web.eastmoney.com/api/data/v1/get",
            params={
                "reportName": "RPT_VALUEANALYSIS_DET",
                "columns": ",".join(CAPITAL_FIELDS),
                "sortColumns": "SECUCODE",
                "sortTypes": "1",
                "filter": f"(TRADE_DATE='{day}')",
                "pageNumber": page,
                "pageSize": 8000,
            },
            timeout=(10, 45),
        )
        response.raise_for_status()
        report = response.json().get("result")
        if not report or not report["data"]:
            raise ValueError(f"{day} 东方财富市值尚未发布")
        if expected is not None and expected != int(report["count"]):
            raise ValueError(f"{day} 东方财富分页记录数发生变化")
        expected = int(report["count"])
        records.extend(report["data"])
        if page >= int(report["pages"]):
            break
        page += 1

    frame = pd.DataFrame(records).rename(columns=CAPITAL_FIELDS)
    if len(frame) != expected or not pd.to_datetime(frame.date).dt.date.eq(day).all():
        raise ValueError(f"{day} 东方财富记录数或日期不匹配")
    if frame.symbol.duplicated().any():
        raise ValueError(f"{day} 东方财富返回重复股票代码")
    values = frame.set_index("symbol").drop(columns="date")
    values = values.apply(pd.to_numeric)
    if np.isinf(values).any().any() or values.lt(0).any().any():
        raise ValueError(f"{day} 东方财富市值含无效数值")
    return values


def daily_tables(
    day: date,
    anchors: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build matching prices and fundamentals using dated vendor observations.

    Args:
        day: Closed trading date to fetch.
        anchors: Prior close and adjustment factor indexed by symbol.

    Returns:
        Prices, fundamentals and symbol/name pairs for the listed stocks.
    """
    iso = day.isoformat()
    bars = equity_rows(bs.query_daily_history_k_AStock(date=iso)).rename(
        columns={"tradeStatus": "tradable", "tradestatus": "tradable", "isST": "is_st"}
    )
    members = equity_rows(bs.query_all_stock(iso))
    if bars.empty or set(bars.index) != set(members.index) or not bars.date.eq(iso).all():
        raise ValueError(f"{day} 日线尚未完整或与在市清单不一致")
    if "adjustflag" in bars and not bars.adjustflag.eq("3").all():
        raise ValueError(f"{day} 原始行情复权标记异常")
    if not bars.tradable.eq(members.tradeStatus.reindex(bars.index)).all():
        raise ValueError(f"{day} 交易状态与在市清单不一致")
    if not bars[["tradable", "is_st"]].isin(["0", "1"]).all().all():
        raise ValueError(f"{day} 含未知交易状态或 ST 标记")

    bars["date"] = day
    bars[["tradable", "is_st"]] = bars[["tradable", "is_st"]].eq("1")
    fields = [*OHLC, "preclose", "volume", "amount", *VALUATIONS]
    bars[fields] = bars[fields].replace("", None).apply(pd.to_numeric)
    bars.loc[~bars.tradable, ["volume", "amount"]] = bars.loc[
        ~bars.tradable, ["volume", "amount"]
    ].fillna(0)
    if not bars.volume.mod(1).eq(0).all() or bars.volume.lt(0).any():
        raise ValueError(f"{day} 成交量应为非负整数股")
    if np.isinf(bars[fields]).any().any() or bars.loc[bars.tradable, list(OHLC)].isna().any().any():
        raise ValueError(f"{day} 报价含无穷值或可交易股票缺价")

    events = equity_rows(bs.query_daily_adjust_factor(date=iso))
    if not events.dividOperateDate.eq(iso).all() or not events.index.isin(bars.index).all():
        raise ValueError(f"{day} 复权事件日期或代码异常")
    prior = anchors.reindex(bars.index)
    scale = prior.adj_factor.fillna(1.0).copy()
    # Continue the stored price basis across an ex-date using its official reference close.
    affected = events.index.intersection(anchors.index)
    scale.loc[affected] *= prior.close.loc[affected] / bars.preclose.loc[affected]
    if not np.isfinite(scale).all() or not scale.gt(0).all():
        raise ValueError(f"{day} 除权参考价不足以计算有效复权因子")
    prices = bars[["date", *OHLC, "volume", "amount", "tradable", "is_st"]].copy()
    prices["adj_factor"] = scale
    for field in OHLC:
        prices[f"adj_{field}"] = prices[field] * scale

    industries = equity_rows(bs.query_stock_industry(date=iso))
    caps = market_caps(day)
    if not industries.index.intersection(bars.index).size or not caps.index.intersection(bars.index).size:
        raise ValueError(f"{day} 行业或市值与当日在市清单无交集")
    fundamentals = bars[["date", *VALUATIONS]].rename(columns=VALUATIONS)
    fundamentals.loc[~bars.tradable, list(VALUATIONS.values())] = np.nan
    fundamentals = fundamentals.join(caps)
    fundamentals["industry"] = industries.industry.replace("", None)
    names = members["code_name"].rename("stock_name").reset_index()
    return prices.reset_index(), fundamentals.reset_index(), names


def save_stock_names(db: duckdb.DuckDBPyConnection, names: pd.DataFrame) -> None:
    """Update the independent display-name directory, retaining delisted symbols.

    Args:
        db: Destination connection inside the caller's transaction.
        names: DataFrame with a unique symbol and nonempty stock_name per row.

    Returns:
        None.
    """
    names = names[["symbol", "stock_name"]].copy()
    names["stock_name"] = names.stock_name.str.strip()
    if names.empty or names.isna().any().any() or names.stock_name.eq("").any():
        raise ValueError("股票简称清单为空，或含缺失的代码、简称")
    if names.symbol.duplicated().any():
        raise ValueError("股票简称清单中有重复代码")

    db.execute("""
        CREATE TABLE IF NOT EXISTS stock_names (
            symbol VARCHAR PRIMARY KEY, stock_name VARCHAR NOT NULL
        )
    """)
    db.register("incoming_names", names)
    try:
        db.execute("""
            INSERT INTO stock_names SELECT symbol, stock_name FROM incoming_names
            ON CONFLICT (symbol) DO UPDATE SET stock_name = excluded.stock_name
        """)
    finally:
        db.unregister("incoming_names")


def refresh_stock_names(db: duckdb.DuckDBPyConnection) -> None:
    """Seed stock names for historical and currently listed securities from BaoStock.

    Args:
        db: Project connection. The caller has an active BaoStock session.

    Returns:
        None. The full directory is published atomically.
    """
    securities = equity_rows(bs.query_stock_basic())
    names = securities.loc[securities.type.eq("1"), "code_name"].rename("stock_name")
    db.begin()
    try:
        save_stock_names(db, names.reset_index())
        db.commit()
    except Exception:
        db.rollback()
        raise


def publish_day(db: duckdb.DuckDBPyConnection, day: date) -> None:
    """Write both daily cross sections in a single retriable transaction.

    Args:
        db: Existing project database connection.
        day: Trading date following the stored history, or its latest date on refresh.

    Returns:
        None.
    """
    anchors = db.execute(
        """SELECT symbol, arg_max(close, date) AS close, arg_max(adj_factor, date) AS adj_factor
           FROM prices WHERE date < ? GROUP BY symbol""",
        [day],
    ).df().set_index("symbol")
    prices, fundamentals, names = daily_tables(day, anchors)
    db.begin()
    try:
        save_stock_names(db, names)
        for table, frame in (("prices", prices), ("fundamentals", fundamentals)):
            db.register("daily_rows", frame)
            db.execute(f"DELETE FROM {table} WHERE date = ?", [day])
            db.execute(f"INSERT INTO {table} BY NAME SELECT * FROM daily_rows")
            db.unregister("daily_rows")
        db.commit()
    except Exception:
        db.rollback()
        raise


def sync(database: Path, refresh_latest: bool = False, names_only: bool = False) -> date:
    """Update the supplied historical database through the latest closed session.

    Args:
        database: Existing DuckDB containing prices and fundamentals.
        refresh_latest: Also re-fetch the last stored session.
        names_only: Refresh the full stock-name directory without fetching quotes.

    Returns:
        Last published trading date. Earlier complete days survive a later source failure.
    """
    if not database.is_file():
        raise FileNotFoundError(f"缺少已有历史数据库：{database}")
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    cutoff = now.date() if now.time() >= time(15) else now.date() - timedelta(days=1)
    with duckdb.connect(str(database)) as db:
        latest, other = db.execute(
            "SELECT (SELECT max(date) FROM prices), (SELECT max(date) FROM fundamentals)"
        ).fetchone()
        if latest is None or latest != other or latest > cutoff:
            raise ValueError(f"两表最新日期或收盘截止日异常：{latest}, {other}, {cutoff}")
        start = latest if refresh_latest else latest + timedelta(days=1)
        has_names = db.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = 'stock_names'"
        ).fetchone()[0]
        if start > cutoff and has_names and not names_only:
            return latest

        socket.setdefaulttimeout(90)
        login = bs.login()
        if login.error_code != "0":
            raise RuntimeError(f"BaoStock 登录失败：{login.error_msg}")
        try:
            if names_only or not has_names:
                refresh_stock_names(db)
            if names_only or start > cutoff:
                return latest
            calendar = read_result(bs.query_trade_dates(str(start), str(cutoff)))
            expected = pd.date_range(start, cutoff).strftime("%Y-%m-%d").tolist()
            if sorted(calendar.calendar_date) != expected or not calendar.is_trading_day.isin(["0", "1"]).all():
                raise ValueError("供应商交易日历未完整覆盖请求区间")
            for session in sorted(calendar.loc[calendar.is_trading_day.eq("1"), "calendar_date"]):
                publish_day(db, date.fromisoformat(session))
                latest = date.fromisoformat(session)
        finally:
            bs.logout()
        return latest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--names-only", action="store_true", help="仅更新完整股票简称清单")
    parser.add_argument(
        "--refresh-latest",
        action="store_true",
        help="重新获取最近一个已入库交易日",
    )
    options = parser.parse_args()
    last_day = sync(options.database, options.refresh_latest, options.names_only)
    print("股票简称已更新" if options.names_only else f"两表已同步至 {last_day}")
