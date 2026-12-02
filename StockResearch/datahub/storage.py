"""Atomic storage of verified, immutable daily cross-sections alongside the frozen warehouse."""

from __future__ import annotations

import fcntl
import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..factor_sources import NATIVE_FIELDS
from ..market import BAR_FIELDS, _check_quotes
from ..universe import _canonical, _usable_code
from ..warehouse_factors import SOURCE_KEYS


def _columns(names: tuple[str, ...]) -> str:
    return ", ".join(f'"{key}" DOUBLE' for key in names)


SCHEMA = f"""
CREATE TABLE IF NOT EXISTS calendar(date DATE PRIMARY KEY, is_open BOOLEAN NOT NULL);
CREATE TABLE IF NOT EXISTS daily(date DATE PRIMARY KEY, expected BIGINT, digest VARCHAR,
    data_source VARCHAR, committed_at TIMESTAMPTZ DEFAULT current_timestamp);
CREATE TABLE IF NOT EXISTS members(date DATE, symbol VARCHAR, name VARCHAR,
    tradable BOOLEAN, PRIMARY KEY(date,symbol));
CREATE TABLE IF NOT EXISTS bars(date DATE, symbol VARCHAR, open DOUBLE, high DOUBLE,
    low DOUBLE, close DOUBLE, preclose DOUBLE, volume BIGINT, amount DOUBLE,
    tradable BOOLEAN, is_st BOOLEAN, {_columns(SOURCE_KEYS)}, PRIMARY KEY(date,symbol));
CREATE TABLE IF NOT EXISTS events(date DATE, symbol VARCHAR, fore_factor DOUBLE,
    back_factor DOUBLE, event_factor DOUBLE, PRIMARY KEY(date,symbol));
CREATE TABLE IF NOT EXISTS sector_vintages(as_of DATE PRIMARY KEY, digest VARCHAR, total BIGINT);
CREATE TABLE IF NOT EXISTS industries(as_of DATE, date DATE, symbol VARCHAR, industry VARCHAR,
    classification VARCHAR, PRIMARY KEY(as_of,symbol));
CREATE TABLE IF NOT EXISTS exports(snapshot_id VARCHAR PRIMARY KEY, lineage JSON NOT NULL);
"""


def as_frame(packet: dict, name: str) -> pd.DataFrame:
    """Restore a provider table, retaining the declared schema even when empty.

    Args:
        packet: Unmodified provider table bundle for one dated request.
        name: Provider table key in the bundle.

    Returns:
        DataFrame [raw provider rows, source-defined columns].
    """
    table = packet[name]
    return pd.DataFrame(table["rows"], columns=table["columns"])


def _equities(frame: pd.DataFrame, day: str) -> pd.DataFrame:
    subset = frame.loc[frame.code.map(lambda code: _usable_code(code, day))].copy()
    subset["symbol"] = subset.pop("code").map(_canonical)
    if subset.symbol.duplicated().any():
        raise ValueError(f"{day} 的供应商截面存在重复股票代码。")
    return subset


def _digest(frames: list[pd.DataFrame]) -> str:
    signature = hashlib.sha256()
    for frame in frames:
        signature.update(
            frame.sort_values("symbol")
            .to_csv(index=False, float_format="%.17g", lineterminator="\n")
            .encode()
        )
    return signature.hexdigest()


def daily_tables(packet: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate daily universe, raw OHLCV, suspended observations and action dates.

    Args:
        packet: Whole-market dated provider response with raw, members and events.

    Returns:
        Exactly matched membership and raw price frames plus dated corporate actions.
    """
    day = packet["date"]
    members = _equities(as_frame(packet, "members"), day)
    members = members.rename(columns={"tradeStatus": "tradable", "code_name": "name"})
    bars = _equities(as_frame(packet, "raw"), day)
    bars = bars.rename(
        columns={"tradestatus": "tradable", "tradeStatus": "tradable", "isST": "is_st"}
    )
    if bars.empty or not set(bars.symbol) == set(members.symbol) or not bars.date.eq(day).all():
        missing = sorted(set(members.symbol) - set(bars.symbol))
        raise ValueError(
            f"{day} 日线与沪深在市清单不一致，期望 {len(members)}，实得 {len(bars)}，缺失 {missing[:5]}。"
        )
    if "adjustflag" in bars and not bars.adjustflag.eq("3").all():
        raise ValueError("按日接口应提供未复权价格。")
    for frame, field in ((members, "tradable"), (bars, "tradable"), (bars, "is_st")):
        if not frame[field].isin(["0", "1"]).all():
            raise ValueError(f"{day} 的 {field} 状态有误。")
        frame[field] = frame[field].eq("1")
    if (
        not members.set_index("symbol")
        .tradable.sort_index()
        .equals(bars.set_index("symbol").tradable.sort_index())
    ):
        raise ValueError("日线与全市场清单的停牌状态不一致。")
    members["date"] = day
    for name in ("open", "high", "low", "close", "preclose", "volume", "amount"):
        bars[name] = pd.to_numeric(bars[name].replace("", None), errors="raise")
    for name in ("volume", "amount"):
        bars.loc[~bars.tradable, name] = bars.loc[~bars.tradable, name].fillna(0)
    if bars.volume.isna().any() or not bars.volume.mod(1).eq(0).all():
        raise ValueError("成交量缺失或不是整数股。")
    bars["volume"] = bars.volume.astype("int64")
    for alias, native in NATIVE_FIELDS.items():
        values = pd.to_numeric(bars[native].replace("", None), errors="raise").astype(float)
        if np.isinf(values).any():
            raise ValueError(f"因子 {native} 含有无穷值。")
        bars[f"baostock.{alias}"] = values.where(bars.tradable)
    marked = bars.copy()
    for field in ("open", "high", "low", "close"):
        marked[f"adj_{field}"] = bars[field]
    marked["adj_factor"] = 1.0
    _check_quotes(marked[BAR_FIELDS])
    raw_fields = [f for f in BAR_FIELDS if not f.startswith("adj_")]
    events = _equities(as_frame(packet, "events"), day).rename(
        columns={
            "dividOperateDate": "date",
            "foreAdjustFactor": "fore_factor",
            "backAdjustFactor": "back_factor",
            "adjustFactor": "event_factor",
            "adjustFacto": "event_factor",
        }
    )
    if not events.date.eq(day).all() or not set(events.symbol).issubset(set(members.symbol)):
        raise ValueError("除权事件日期或在市证券范围错误。")
    for field in ("fore_factor", "back_factor", "event_factor"):
        events[field] = pd.to_numeric(events[field], errors="raise").astype(float)
        if not np.isfinite(events[field]).all() or events[field].le(0).any():
            raise ValueError("除权事件因子不是有限正数。")
    return (
        members[["date", "symbol", "name", "tradable"]],
        bars[[*raw_fields, *SOURCE_KEYS]],
        events[["date", "symbol", "fore_factor", "back_factor", "event_factor"]],
    )


class Sidecar:
    """Read or publish whole daily and classification partitions using short file locks."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.database = directory / "daily.duckdb"
        if not self.database.is_file():
            with self.connection(write=True) as db:
                db.execute(SCHEMA)

    @contextmanager
    def connection(self, *, write: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
        with (self.directory / "database.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            with duckdb.connect(str(self.database), read_only=not write) as db:
                db.execute("SET threads=2")
                yield db

    def save_calendar(self, packet: dict) -> None:
        """Upsert a contiguous provider calendar with both holidays and exchange sessions.

        Args:
            packet: Unmodified provider table bundle for one dated request.
        """
        calendar = as_frame(packet, "calendar").rename(
            columns={"calendar_date": "date", "is_trading_day": "is_open"}
        )
        if (
            calendar.empty
            or calendar.date.tolist()
            != pd.date_range(calendar.date.iloc[0], calendar.date.iloc[-1])
            .strftime("%Y-%m-%d")
            .tolist()
            or not calendar.is_open.isin(["0", "1"]).all()
        ):
            raise ValueError("交易日历不连续或状态无效。")
        calendar["is_open"] = calendar.is_open.eq("1")
        with self.connection(write=True) as db:
            db.register("src_calendar", calendar)
            changed = db.execute("""SELECT c.date FROM calendar c JOIN src_calendar s
                ON c.date=s.date::DATE WHERE c.is_open<>s.is_open LIMIT 1""").fetchone()
            if changed:
                raise ValueError(f"已存历史交易日历与供应商在 {changed[0]} 的状态不符。")
            db.execute(
                "INSERT INTO calendar BY NAME SELECT date,is_open FROM src_calendar ON CONFLICT DO NOTHING"
            )

    def save_sectors(self, packet: dict, day: str) -> None:
        """Store the exact historical industry answer for the specified query as-of.

        Args:
            packet: Unmodified provider table bundle for one dated request.
            day: ISO date against which the provider observation is verified.
        """
        sectors = _equities(as_frame(packet, "sectors"), day)
        sectors = sectors.rename(
            columns={"updateDate": "date", "industryClassification": "classification"}
        )
        if sectors.empty or not sectors.date.between("1990-01-01", day).all():
            raise ValueError("行业供应商返回空集或含有晚于查询日期的分类。")
        sectors["as_of"] = day
        sectors = sectors[["as_of", "date", "symbol", "industry", "classification"]]
        digest = _digest([sectors])
        with self.connection(write=True) as db:
            db.begin()
            exists = db.execute(
                "SELECT digest FROM sector_vintages WHERE as_of=?", [day]
            ).fetchone()
            if exists and exists[0] != digest:
                raise ValueError(f"{day} 的已存行业观测发生供应商修订。")
            if not exists:
                db.register("new_sectors", sectors)
                db.execute("INSERT INTO industries BY NAME SELECT * FROM new_sectors")
                db.execute("INSERT INTO sector_vintages VALUES(?,?,?)", [day, digest, len(sectors)])
            db.commit()

    def save_day(self, packet: dict) -> None:
        """Publish an all-stock close atomically after cross-checking the complete scope.

        Args:
            packet: Unmodified provider table bundle for one dated request.
        """
        members, bars, events = daily_tables(packet)
        day = packet["date"]
        digest = _digest([members, bars, events])
        with self.connection(write=True) as db:
            db.begin()
            if db.execute("SELECT is_open FROM calendar WHERE date=?", [day]).fetchone() != (True,):
                raise ValueError(f"{day} 未登记为真实开市交易日。")
            prior = db.execute("SELECT digest FROM daily WHERE date=?", [day]).fetchone()
            if "new_listings" in packet:
                listed = _equities(as_frame(packet, "new_listings"), day)
                required = {"symbol", "code_name", "ipoDate", "outDate", "type"}
                if (
                    not required.issubset(listed)
                    or not listed["type"].eq("1").all()
                    or not listed.ipoDate.between("1990-01-01", day).all()
                ):
                    raise ValueError("新股基础资料或 IPO 日期无效。")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS listing_reference(symbol VARCHAR PRIMARY KEY,name VARCHAR,ipo_date DATE,observed DATE)"
                )
                db.register("new_listings", listed)
                db.execute(
                    "INSERT INTO listing_reference SELECT symbol,code_name,ipoDate,? FROM new_listings ON CONFLICT DO NOTHING",
                    [day],
                )

            if prior and prior[0] != digest:
                raise ValueError(f"{day} 的已存日截面发生供应商修订。")
            if not prior:
                for table, frame in (("members", members), ("bars", bars), ("events", events)):
                    db.register("source_rows", frame)
                    db.execute(f"INSERT INTO {table} BY NAME SELECT * FROM source_rows")
                    db.unregister("source_rows")
                db.execute(
                    "INSERT INTO daily(date,expected,digest,data_source) VALUES(?,?,?,?)",
                    [day, len(members), digest, "BaoStock query_daily_history_k_AStock"],
                )
            db.commit()

    def dates(self) -> list[str]:
        with self.connection() as db:
            return [
                row[0]
                for row in db.execute("SELECT date::VARCHAR FROM daily ORDER BY date").fetchall()
            ]
