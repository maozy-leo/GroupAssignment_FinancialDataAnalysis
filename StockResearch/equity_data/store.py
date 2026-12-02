"""Small transaction boundaries for completed stock-capital market days."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
import fcntl
from functools import cached_property
from pathlib import Path

import duckdb
import pandas as pd

from ..datahub import DataHub
from .source import daily_report


SCHEMA = """
CREATE TABLE IF NOT EXISTS capital(
    symbol VARCHAR, date DATE, total_shares BIGINT, circulating_a_shares BIGINT,
    total_market_cap DOUBLE, circulating_a_market_cap DOUBLE, source_close DOUBLE, source_pb DOUBLE);
CREATE TABLE IF NOT EXISTS days(
    date DATE PRIMARY KEY, expected INTEGER, observed INTEGER,
    fetched_at TIMESTAMPTZ, source VARCHAR DEFAULT 'Eastmoney/RPT_VALUEANALYSIS_DET');
CREATE TABLE IF NOT EXISTS disclosure_intervals(
    symbol VARCHAR,valid_from DATE,valid_to DATE,effective_date DATE,notice_date DATE,
    source_document VARCHAR,total_shares BIGINT,circulating_a_shares BIGINT);
CREATE TABLE IF NOT EXISTS gap_prices(symbol VARCHAR,date DATE,close DOUBLE,PRIMARY KEY(symbol,date));
CREATE TABLE IF NOT EXISTS gap_price_batches(
    symbol VARCHAR,start_date DATE,end_date DATE,observed INTEGER,fetched_at TIMESTAMPTZ,
    PRIMARY KEY(symbol,start_date,end_date));
CREATE TABLE IF NOT EXISTS baostock_gap_prices(symbol VARCHAR,date DATE,close DOUBLE,PRIMARY KEY(symbol,date));
CREATE TABLE IF NOT EXISTS baostock_price_checks(
    symbol VARCHAR,start_date DATE,end_date DATE,expected INTEGER,observed INTEGER,fetched_at TIMESTAMPTZ,
    PRIMARY KEY(symbol,start_date,end_date));
CREATE TABLE IF NOT EXISTS gap_price_errors(
    symbol VARCHAR,start_date DATE,end_date DATE,error VARCHAR,attempted_at TIMESTAMPTZ,
    PRIMARY KEY(symbol,start_date,end_date));
CREATE TABLE IF NOT EXISTS backfill_target(id INTEGER PRIMARY KEY,start_date DATE,end_date DATE,sessions INTEGER);
CREATE TABLE IF NOT EXISTS disclosure_checks(symbol VARCHAR PRIMARY KEY, intervals INTEGER,captured_at TIMESTAMPTZ);
"""


class EquityStore:
    """Serve dated share counts, market cap and audit metadata from a dedicated DuckDB."""

    def __init__(self, workspace: Path | str, *, read_only: bool = False) -> None:
        self.read_only = read_only
        self.workspace = Path(workspace)
        self.directory = self.workspace / "equity_data"
        self.database = self.directory / "equity.duckdb"
        if read_only:
            if not self.database.is_file():
                raise FileNotFoundError("尚无本地股本市值数据库。")
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        self.hub = DataHub(self.workspace)
        with self.connect(write=True) as db:
            db.execute(SCHEMA)

    @cached_property
    def hub(self) -> DataHub:
        """Open the existing daily price archive only when disclosure reconstruction needs it."""
        if (
            self.read_only
            and not (self.workspace / "datahub" / "daily.duckdb").is_file()
        ):
            raise ValueError("股本推算所需的本地日线档案尚未初始化。")
        return DataHub(self.workspace)

    @contextmanager
    def connect(self, *, write: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
        """Open a short coordinated read or write lease for the capital store."""
        if self.read_only and write:
            raise ValueError("只读股本数据库不允许写入。")
        with (self.directory / "database.lock").open(
            "rb" if self.read_only else "ab"
        ) as lease:
            fcntl.flock(lease, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            with duckdb.connect(str(self.database), read_only=not write) as db:
                db.execute("SET threads=2")
                yield db

    def receipt(self, day: str) -> dict | None:
        """Return the verified upstream page coverage for an ISO date, or None if unpublished."""
        day = date.fromisoformat(day).isoformat()
        with self.connect() as db:
            row = db.execute(
                "SELECT expected,observed FROM days WHERE date=?", [day]
            ).fetchone()
        if not row:
            return None
        return {
            "date": day,
            "expected": row[0],
            "observed": row[1],
            "state": "complete" if row[0] == row[1] else "partial",
        }

    def publish(
        self,
        day: str,
        expected: int,
        frame: pd.DataFrame,
    ) -> dict:
        """Publish one upstream market partition and its stock count together.

        Args:
            day: Trading session whose source pages are complete.
            expected: Size of the independently verified local equity roster.
            frame: Normalized daily values [observed stocks, capital fields].

        Returns:
            Durable daily coverage, including expected/observed stock counts.
        """
        if not 0 <= len(frame) <= expected:
            raise ValueError("已取股票数超出当日合格股票池。")
        if frame.empty:
            return self.receipt(day) or {
                "date": day,
                "expected": expected,
                "observed": 0,
                "state": "unpublished",
            }
        if (
            frame.symbol.duplicated().any()
            or not pd.to_datetime(frame.date).dt.date.eq(date.fromisoformat(day)).all()
        ):
            raise ValueError("股本分区含重复股票或错误的交易日期。")
        with self.connect(write=True) as db:
            db.begin()
            known = db.execute(
                "SELECT observed FROM days WHERE date=?", [day]
            ).fetchone()
            if not known:
                db.register("batch", frame)
                db.execute("INSERT INTO capital BY NAME SELECT * FROM batch")
                db.execute(
                    "INSERT INTO days(date,expected,observed,fetched_at) VALUES(?,?,?,now())",
                    [day, expected, len(frame)],
                )
            elif known[0] < expected:
                # A later publisher response may add a previously absent stock. Preserve every earlier observation.
                db.register("batch", frame)
                db.execute(
                    "INSERT INTO capital BY NAME SELECT batch.* FROM batch ANTI JOIN capital USING(date,symbol)"
                )
                db.execute(
                    "UPDATE days SET observed=(SELECT count(*) FROM capital WHERE date=?),expected=?,"
                    "fetched_at=now() WHERE date=?",
                    [day, expected, day],
                )
            actual = db.execute(
                "SELECT observed FROM days WHERE date=?", [day]
            ).fetchone()[0]
            if actual > expected:
                raise ValueError("新增记录与原股票池冲突，保留原有分区。")
            db.commit()
        return self.receipt(day)

    def sync_day(self, day: str, *, retry_partial: bool = False) -> dict:
        """Reuse a published date or download that day's full upstream report.

        Args:
            day: ISO date on the verified local exchange calendar.
            retry_partial: Fetch a partial published partition again and add newly available stocks.

        Returns:
            Actual partition status including gaps in the publisher's stock coverage.
        """
        day = date.fromisoformat(day).isoformat()
        existing = self.receipt(day)
        if existing and (existing["state"] == "complete" or not retry_partial):
            return existing
        if day not in self.hub.sessions(day, day):
            raise ValueError(f"{day} 不是已核实的本地交易日。")
        symbols = set(self.hub.symbols(day).symbol)
        if not symbols:
            raise ValueError(f"{day} 未找到已核实的上市股票清单。")
        return self.publish(day, len(symbols), daily_report(day, symbols))

    def status(self) -> dict:
        """Return total covered stock-days, missing source rows and most recent market day."""
        with self.connect() as db:
            count, rows, expected, start, end = db.execute(
                "SELECT count(*),coalesce(sum(observed),0),coalesce(sum(expected),0),"
                "min(date)::VARCHAR,max(date)::VARCHAR FROM days"
            ).fetchone()
            target = db.execute("""SELECT start_date::VARCHAR,end_date::VARCHAR,sessions,
                (SELECT COUNT(*) FROM days WHERE date BETWEEN start_date AND end_date) FROM backfill_target WHERE id=1""").fetchone()
            disclosed = db.execute(
                "SELECT count(*) FILTER(WHERE intervals>0),coalesce(sum(intervals),0) FROM disclosure_checks"
            ).fetchone()
        with (self.directory / "backfill.lock").open("ab") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                running = False
            except BlockingIOError:
                running = True
        progress = (
            None
            if not target
            else {
                "start": target[0],
                "end": target[1],
                "sessions": target[2],
                "examined_sessions": target[3],
                "pending_sessions": max(0, target[2] - target[3]),
                "running": running,
            }
        )
        return {
            "start": start,
            "end": end,
            "sessions": count,
            "rows": rows,
            "expected_rows_on_downloaded_dates": expected,
            "source_missing": expected - rows,
            "latest": self.receipt(end) if end else None,
            "backfill": progress,
            "disclosure_stocks": disclosed[0],
            "disclosure_intervals": disclosed[1],
        }

    def observations(
        self,
        start: str,
        end: str,
        symbols: list[str] | None = None,
    ) -> pd.DataFrame:
        """Read dated stock capital with original units and source NULLs.

        Args:
            start: Inclusive first trading date, YYYY-MM-DD.
            end: Inclusive last trading date, YYYY-MM-DD.
            symbols: Optional canonical Shanghai/Shenzhen stock codes.

        Returns:
            Frame [observed stock-days, published capital fields and source crosschecks].
        """
        from ..datahub.hub import _period, _stock_filter

        _period(start, end)
        condition, params = _stock_filter(symbols)
        with self.connect() as db:
            return db.execute(
                f"SELECT * FROM capital WHERE date BETWEEN ? AND ? {condition} ORDER BY date,symbol",
                [start, end, *params],
            ).df()
