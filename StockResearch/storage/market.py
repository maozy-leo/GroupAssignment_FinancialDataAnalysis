"""Online Shanghai/Shenzhen stock data and immutable, independently sourced snapshots."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Iterator
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

from StockResearch.feeds.provider_session import ProviderError, fetch_baostock


DEFAULT_DB = Path(__file__).resolve().parents[1] / "runtime" / "market.duckdb"
CHINA = ZoneInfo("Asia/Shanghai")
DEFAULT_STOCKS = {
    "600036.SH": "招商银行",
    "600519.SH": "贵州茅台",
    "000858.SZ": "五粮液",
    "000333.SZ": "美的集团",
    "601318.SH": "中国平安",
    "000651.SZ": "格力电器",
    "600276.SH": "恒瑞医药",
    "600887.SH": "伊利股份",
}
DEFAULT_SYMBOLS = list(DEFAULT_STOCKS)
BAR_FIELDS = [
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "preclose",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_close",
    "adj_factor",
    "volume",
    "amount",
    "tradable",
    "is_st",
]
PRICE_BASIS = "前复权研究价格 / 未复权成交价格"
_DATA_LOCK = RLock()
SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id VARCHAR PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL, metadata JSON NOT NULL
);
CREATE TABLE IF NOT EXISTS listings (
    snapshot_id VARCHAR, symbol VARCHAR, name VARCHAR, ipo_date DATE, delist_date DATE,
    listing_status VARCHAR, PRIMARY KEY(snapshot_id, symbol)
);
CREATE TABLE IF NOT EXISTS sessions (
    snapshot_id VARCHAR, date DATE, PRIMARY KEY(snapshot_id, date)
);
CREATE TABLE IF NOT EXISTS bars (
    snapshot_id VARCHAR, date DATE, symbol VARCHAR,
    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, preclose DOUBLE,
    adj_open DOUBLE, adj_high DOUBLE, adj_low DOUBLE, adj_close DOUBLE, adj_factor DOUBLE,
    volume BIGINT, amount DOUBLE, tradable BOOLEAN, is_st BOOLEAN,
    PRIMARY KEY(snapshot_id, date, symbol)
);
CREATE TABLE IF NOT EXISTS downloads (
    snapshot_id VARCHAR NOT NULL, downloaded_at TIMESTAMPTZ NOT NULL, reused BOOLEAN NOT NULL
);
"""


class MarketError(ValueError):
    """An actionable validation, upstream-source or coverage error."""


def _normalized_symbols(symbols: list[str]) -> list[str]:
    if not isinstance(symbols, (list, tuple)) or not symbols:
        raise MarketError("请指定至少一只沪深 A 股股票。")
    codes = []
    for item in symbols:
        symbol = str(item).strip().upper()
        if not re.fullmatch(r"(?:60\d{4}|688\d{3})\.SH|(?:00[0-3]\d{3}|30[012]\d{3})\.SZ", symbol):
            raise MarketError(f"{symbol} 不符合沪深 A 股普通股票代码，例如 600036.SH。")
        codes.append(symbol)
    if len(set(codes)) != len(codes):
        raise MarketError("请求中存在重复股票。")
    return sorted(codes)


def _requested_range(start: str, end: str) -> tuple[str, str]:
    try:
        first, last = date.fromisoformat(start), date.fromisoformat(end)
    except (ValueError, TypeError) as error:
        raise MarketError("日期须为 YYYY-MM-DD。") from error
    now = datetime.now(CHINA)
    if first > last or last > now.date() or start != first.isoformat() or end != last.isoformat():
        raise MarketError("起始日期须早于或等于结束日期，且日期不可晚于上海当地今天。")
    last_close_date = now.date() if now.time() >= time(15) else now.date() - timedelta(days=1)
    effective_end = min(last, last_close_date)
    if first > effective_end:
        raise MarketError("沪深市场今日尚未收盘，此区间没有完整交易日。")
    return start, effective_end.isoformat()


def _download(symbols: list[str], start: str, end: str) -> dict[str, Any]:
    """Isolate the provider SDK's process-global socket and enforce a total deadline."""
    try:
        return fetch_baostock(
            "baostock_feed",
            {"symbols": symbols, "start": start, "end": end},
            min(1200, 55 + 16 * len(symbols)),
        )
    except ProviderError as error:
        raise MarketError(str(error)) from error


def _check_quotes(bars: pd.DataFrame) -> None:
    """Check actual prices, adjusted OHLC consistency, share counts and trade flags."""
    if bars.empty or bars.duplicated(["date", "symbol"]).any():
        raise MarketError("行情为空或含有重复交易日。")
    numeric = [c for c in BAR_FIELDS if c not in {"date", "symbol", "is_st", "tradable"}]
    if not np.isfinite(bars[numeric].to_numpy()).all() or (bars[numeric] < 0).any().any():
        raise MarketError("价格、数量或金额包含缺失、负数或非有限值。")
    for prefix in ("", "adj_"):
        ohlc = bars[[prefix + name for name in ("open", "high", "low", "close")]]
        if (ohlc <= 0).any().any() or (ohlc.iloc[:, 1] < ohlc.max(axis=1) - 1e-8).any():
            raise MarketError("行情存在非正价格或日内最高价矛盾。")
        if (ohlc.iloc[:, 2] > ohlc.min(axis=1) + 1e-8).any():
            raise MarketError("行情最低价超过开收盘价。")
    for name in ("open", "high", "low", "close"):
        if not np.allclose(
            bars[name] * bars["adj_factor"],
            bars["adj_" + name],
            rtol=3e-6,
            atol=2e-6,
        ):
            raise MarketError("同一条日线的 OHLC 复权比例不一致。")
    if ((~bars["tradable"]) & ((bars["volume"] != 0) | (bars["amount"] != 0))).any():
        raise MarketError("停牌标记与成交记录矛盾。")


def _coverage(
    bars: pd.DataFrame,
    sessions: list[str],
    listings: list[dict],
) -> tuple[list[dict], list[str], list[str]]:
    """Reconcile source prices against official sessions and historical listing periods."""
    dates = set(sessions)
    if not set(bars["date"]).issubset(dates) or sorted(dates) != sessions:
        raise MarketError("行情日期或交易日历顺序异常。")
    first_date, last_date = str(bars["date"].min()), str(bars["date"].max())
    expected_sessions = [day for day in sessions if day <= last_date]
    active_sessions = [day for day in expected_sessions if day >= first_date]
    unpublished = [
        day
        for day in sessions
        if day > last_date
        and any(
            item["ipo_date"] <= day and (not item["delist_date"] or day < item["delist_date"])
            for item in listings
        )
    ]
    if unpublished and unpublished != [datetime.now(CHINA).date().isoformat()]:
        raise MarketError(f"数据源缺少已上市股票在 {unpublished[0]} 起的历史日线。")
    coverage = []
    for listing in listings:
        group = bars.loc[bars["symbol"] == listing["symbol"]]
        expected = [
            day
            for day in expected_sessions
            if listing["ipo_date"] <= day
            and (not listing["delist_date"] or day < listing["delist_date"])
        ]
        missing = sorted(set(expected) - set(group["date"]))
        if missing:
            raise MarketError(
                f"{listing['symbol']} 缺少 {len(missing)} 个已上市交易日，首个为 {missing[0]}。"
            )
        coverage.append(
            {
                "symbol": listing["symbol"],
                "name": listing["name"],
                "start": str(group["date"].min()),
                "end": str(group["date"].max()),
                "rows": len(group),
                "halted_sessions": int((~group["tradable"]).sum()),
                "missing_sessions": len(missing),
                "ipo_date": listing["ipo_date"],
                "delist_date": listing["delist_date"] or None,
            }
        )
    return coverage, active_sessions, unpublished


class StockMarket:
    """Publish and read immutable, verified BaoStock market snapshots."""

    def __init__(self, database: Path | str = DEFAULT_DB) -> None:
        self.database = Path(database).resolve()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self._connection(write=True) as connection:
            connection.execute(SCHEMA)

    @contextlib.contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
        # DuckDB's single-process writer lock also applies between independent
        # dashboard and CLI processes. Keep the socket download outside this lock.
        with _DATA_LOCK, self.database.with_suffix(".lock").open("ab") as lockfile:
            if os.name == "posix":
                import fcntl

                fcntl.flock(lockfile, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            with duckdb.connect(str(self.database), read_only=not write) as connection:
                yield connection

    def universe(self) -> list[dict[str, str]]:
        """Return suggested stocks plus securities verified in previous refreshes.

        Returns:
            Symbol and name dictionaries, ordered by canonical stock code.
            New eligible SH/SZ codes can also be supplied directly to refresh().
        """
        stocks = dict(DEFAULT_STOCKS)
        with self._connection() as connection:
            known = connection.execute(
                "SELECT symbol, arg_max(name, created_at) FROM listings JOIN snapshots USING(snapshot_id) GROUP BY symbol"
            ).fetchall()
        stocks.update(known)
        return [{"symbol": key, "name": stocks[key]} for key in sorted(stocks)]

    def refresh(
        self,
        symbols: list[str],
        start: str,
        end: str,
    ) -> str:
        """Acquire historical raw and qfq bars, verify the calendar and publish atomically.

        Args:
            symbols: Unique ordinary A-share codes, for example 600036.SH.
            start: Inclusive first calendar date, YYYY-MM-DD.
            end: Inclusive last requested calendar date in Asia/Shanghai.

        Returns:
            Content-addressed ID. Repeat downloads of identical observations share an ID.

        Raises:
            MarketError: Invalid request, network failure, unknown stock or invalid data.
        """
        codes = _normalized_symbols(symbols)
        first, cutoff = _requested_range(start, end)
        batch = _download(codes, first, cutoff)
        return self._publish(
            batch,
            codes,
            start,
            end,
        )

    def _publish(
        self,
        batch: dict[str, Any],
        codes: list[str],
        start: str,
        end: str,
    ) -> str:
        """Verify the session and field invariants, then commit a complete snapshot."""
        listings = sorted(batch["listings"], key=lambda item: item["symbol"])
        if [x["symbol"] for x in listings] != codes:
            raise MarketError("BaoStock 股票清单与请求不一致。")
        bars = pd.DataFrame.from_records(batch["bars"], columns=BAR_FIELDS).sort_values(
            ["symbol", "date"]
        )
        if set(bars["symbol"]) != set(codes):
            raise MarketError("BaoStock 行情缺少股票。")
        _check_quotes(bars)
        coverage, sessions, unpublished = _coverage(bars, batch["sessions"], listings)
        header = {
            "provider": "BaoStock",
            "protocol": 1,
            "start": start,
            "end": end,
            "listings": listings,
            "calendar": batch["sessions"],
        }
        digest = hashlib.sha256(json.dumps(header, sort_keys=True, ensure_ascii=False).encode())
        digest.update(bars.to_csv(index=False, float_format="%.15g", lineterminator="\n").encode())
        signature = digest.hexdigest()
        snapshot_id = f"bs_{signature[:24]}"
        fetched = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        metadata = {
            **({"warehouse_reference": True} if batch.get("warehouse_reference") else {}),
            "snapshot_id": snapshot_id,
            "source": "BaoStock",
            "sdk_version": batch["sdk_version"],
            "symbols": codes,
            "price_basis": PRICE_BASIS,
            "volume_unit": "shares",
            "requested_start": start,
            "requested_end": end,
            "created_at": fetched,
            "start": str(bars["date"].min()),
            "end": str(bars["date"].max()),
            "row_count": len(bars),
            "session_count": len(sessions),
            "content_sha256": signature,
            "coverage": coverage,
            "quality": {
                "unpublished_sessions": unpublished,
                "halted_sessions": int((~bars["tradable"]).sum()),
                "missing_sessions": sum(item["missing_sessions"] for item in coverage),
            },
        }
        # Bound DuckDB replacement scans to explicit frames with known columns.
        session_data = pd.DataFrame({"date": sessions})
        listing_data = pd.DataFrame(listings)
        listing_data["delist_date"] = listing_data["delist_date"].replace("", None)
        with self._connection(write=True) as connection:
            connection.execute("BEGIN")
            try:
                exists = connection.execute(
                    "SELECT 1 FROM snapshots WHERE snapshot_id=?", [snapshot_id]
                ).fetchone()
                if not exists:
                    connection.execute(
                        "INSERT INTO snapshots VALUES (?, ?, ?)",
                        [snapshot_id, fetched, json.dumps(metadata, ensure_ascii=False)],
                    )
                    for view, frame, table in (
                        ("stock_batch", bars, "bars"),
                        ("listing_batch", listing_data, "listings"),
                        ("session_batch", session_data, "sessions"),
                    ):
                        if table == "bars" and batch.get("warehouse_reference"):
                            continue
                        connection.register(view, frame)
                        connection.execute(
                            f"INSERT INTO {table} BY NAME SELECT ? AS snapshot_id, * FROM {view}",
                            [snapshot_id],
                        )
                connection.execute(
                    "INSERT INTO downloads VALUES (?, ?, ?)", [snapshot_id, fetched, bool(exists)]
                )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        return snapshot_id

    def snapshots(self) -> list[dict[str, Any]]:
        """List published snapshot metadata in newest-first order."""
        with self._connection() as connection:
            records = connection.execute(
                "SELECT metadata FROM snapshots ORDER BY created_at DESC"
            ).fetchall()
        return [json.loads(record[0]) for record in records]

    def describe(self, snapshot_id: str) -> dict[str, Any]:
        """Retrieve storage, source, quality and per-stock coverage for one snapshot.

        Args:
            snapshot_id: ID returned by refresh().

        Returns:
            JSON-compatible manifest with actual data range and SHA-256 fingerprint.
        """
        with self._connection() as connection:
            row = connection.execute(
                "SELECT metadata FROM snapshots WHERE snapshot_id=?", [snapshot_id]
            ).fetchone()
        if row is None:
            raise MarketError(f"找不到股票快照 {snapshot_id!r}。")
        return json.loads(row[0])

    def bars(self, snapshot_id: str) -> pd.DataFrame:
        """Read raw and adjusted prices, activity flags and trading amounts.

        Args:
            snapshot_id: ID of the required immutable snapshot.

        Returns:
            Long table [stock-date observations, fields]. Raw OHLC/preclose use
            CNY/share, adj_OHLC are qfq prices. Volume is measured in shares.
        """
        manifest = self.describe(snapshot_id)
        if manifest.get("warehouse_reference"):
            from ..datahub import DataHub

            hub = DataHub(self.database.parent)
            frame = hub.bars(manifest["symbols"], manifest["requested_start"], manifest["requested_end"])
            if len(frame) != manifest["row_count"]:
                raise MarketError("全量仓库的研究区间覆盖发生变化。")
            return frame.sort_values(["date", "symbol"]).reset_index(drop=True)
        with self._connection() as connection:
            frame = connection.execute(
                "SELECT * EXCLUDE(snapshot_id) FROM bars WHERE snapshot_id=? ORDER BY date, symbol",
                [snapshot_id],
            ).df()
        if frame.empty:
            raise MarketError(f"股票快照 {snapshot_id!r} 不存在或没有行情。")
        frame["date"] = pd.to_datetime(frame["date"])
        return frame

    def prices(self, snapshot_id: str, symbols: list[str] | None = None) -> pd.DataFrame:
        """Read the qfq close matrix on the published trading-day calendar.

        Args:
            snapshot_id: ID of the required immutable snapshot.
            symbols: Optional stock subset to project at the database before loading prices.

        Returns:
            Float64 adjusted close matrix [trading dates, stocks], with a sorted
            DatetimeIndex. Pre-listing cells remain null and real halt bars retain
            the provider's reference close; execution should consult tradable.
        """
        codes = _normalized_symbols(symbols) if symbols is not None else None
        if self.describe(snapshot_id).get("warehouse_reference"):
            frame = self.bars(snapshot_id)
            if codes:
                if not set(codes).issubset(frame.symbol):
                    raise MarketError("所选股票超出研究范围。")
                frame = frame.loc[frame.symbol.isin(codes)]
            with self._connection() as connection:
                calendar = connection.execute(
                    "SELECT date FROM sessions WHERE snapshot_id=? ORDER BY date", [snapshot_id]
                ).df()
            panel = frame.pivot(index="date", columns="symbol", values="adj_close")
            panel = panel.reindex(pd.DatetimeIndex(calendar.date, name="date"))
            panel.columns.name = None
            return panel
        with self._connection() as connection:
            frame = connection.execute(
                """SELECT date,symbol,adj_close FROM bars WHERE snapshot_id=?
                AND (?::VARCHAR[] IS NULL OR symbol IN (SELECT unnest(?::VARCHAR[])))""",
                [snapshot_id, codes, codes],
            ).df()
            if codes and not set(codes).issubset(frame.symbol):
                raise MarketError("选定股票在该快照中没有对应行情。")
            if frame.empty:
                raise MarketError(f"股票快照 {snapshot_id!r} 不存在或没有行情。")
            sessions = connection.execute(
                "SELECT date FROM sessions WHERE snapshot_id=? ORDER BY date", [snapshot_id]
            ).df()
        panel = frame.pivot(index="date", columns="symbol", values="adj_close")
        panel = panel.reindex(pd.DatetimeIndex(sessions["date"], name="date")).sort_index(axis=1)
        panel.columns.name = None
        return panel


def main() -> None:
    """Refresh a real stock snapshot from the public BaoStock service."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default=datetime.now(CHINA).date().isoformat())
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    args = parser.parse_args()
    market = StockMarket(args.database)
    snapshot_id = market.refresh(args.symbols, args.start, args.end)
    print(json.dumps(market.describe(snapshot_id), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
