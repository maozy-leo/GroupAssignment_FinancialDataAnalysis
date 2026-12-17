"""Read immutable research inputs from the project's local daily DuckDB."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .features import trading_date
from .types import DataSnapshot, MarketData, Universe


DATABASE = Path(__file__).resolve().parents[1] / "database" / "market.duckdb"


def market_connection() -> duckdb.DuckDBPyConnection:
    """Open a short-lived connection to the bundled market database.

    Returns:
        A read-only DuckDB connection to be closed by its caller.
    """
    if not DATABASE.is_file():
        raise FileNotFoundError("缺少 Final_Project/database/market.duckdb，无法读取本地行情。")
    return duckdb.connect(str(DATABASE), read_only=True)


def date_range(start: str, end: str) -> tuple[date, date]:
    """Check the bounds of an inclusive local trading-date range.

    Args:
        start: First permitted date in YYYY-MM-DD format.
        end: Last permitted date in YYYY-MM-DD format.

    Returns:
        Parsed lower and upper bounds.
    """
    first = trading_date(start, "start").date()
    last = trading_date(end, "end").date()
    if first > last:
        raise ValueError(f"start={start} 不能晚于 end={end}")
    return first, last


def _symbol(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{6}\.(SH|SZ)", value.strip().upper()):
        raise ValueError(f"symbol 应为沪深证券代码，如 600519.SH，实际为 {value!r}")
    return value.strip().upper()


def _validate_slice(
    frame: pd.DataFrame,
    symbols: list[str],
    start: date,
    end: date,
) -> None:
    """Reject unusable slices without filling quotes or valuation data.

    Args:
        frame: Long-form daily quotes including pre-evaluation history.
        symbols: Distinct requested exchange-qualified codes.
        start: First date contributing to reported metrics.
        end: Inclusive evaluation end date.

    Returns:
        None. Raises ValueError if a symbol lacks evaluation data or keys,
        adjusted closes, or trading flags cannot be used safely.
    """
    covered = frame.loc[frame["date"] >= pd.Timestamp(start), "symbol"]
    absent = sorted(set(symbols).difference(covered))
    if absent:
        raise ValueError(f"{start} 至 {end} 无行情的标的有 {', '.join(absent)}")
    if frame.duplicated(["date", "symbol"]).any():
        raise ValueError("日频数据存在重复的 (date, symbol)，请检查行情及基本面主键。")
    if frame[["tradable", "is_st"]].isna().any().any():
        raise ValueError("tradable 或 is_st 标志存在缺失，无法确认交易状态。")
    invalid = ~np.isfinite(frame["adj_close"]) | frame["adj_close"].le(0)
    if invalid.any():
        first = frame.loc[invalid].iloc[0]
        raise ValueError(f"{first.symbol} 在 {first.date.date()} 的 adj_close 无效。")


class MarketDataStore:
    """Read-only market catalogue and research slices, with no external fallback."""

    def inspect(self, symbol: str | None = None) -> dict[str, str | int]:
        """Describe actual coverage, including sessions recorded as suspended.

        Args:
            symbol: Optional exchange-qualified symbol, otherwise all securities.

        Returns:
            JSON-safe date bounds, observations, sessions and symbol counts.
        """
        code = None if symbol is None else _symbol(symbol)
        with market_connection() as connection:
            start, end, days, symbols, rows = connection.execute(
                """
                SELECT min(date), max(date), count(DISTINCT date),
                       count(DISTINCT symbol), count(*)
                FROM prices WHERE $code IS NULL OR symbol = $code
                """,
                {"code": code},
            ).fetchone()

        if not rows:
            raise ValueError(f"本地 prices 表无可用数据，查询范围为 {code or '全市场'}。")
        return {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "n_days": days,
            "n_symbols": symbols,
            "n_rows": rows,
        }

    def snapshot_info(self) -> dict[str, str | int]:
        """Identify the local source and its current coverage.

        Returns:
            JSON-safe coverage and a lightweight file revision marker. Hash
            actual slice contents separately for replayable research artifacts.
        """
        summary = self.inspect()
        metadata = DATABASE.stat()
        return {
            **summary,
            "source": "database/market.duckdb",
            "size_bytes": metadata.st_size,
            "mtime_ns": metadata.st_mtime_ns,
            "version": f"{metadata.st_size}-{metadata.st_mtime_ns}",
        }

    def search(self, keyword: str) -> list[dict[str, str]]:
        """Look up codes and latest display names, including delisted stocks.

        Args:
            keyword: Literal, case-insensitive code or name fragment.

        Returns:
            Up to 50 symbol/name pairs in the price universe, exact matches first.
            Names are for display only, never historical model inputs.
        """
        if not isinstance(keyword, str) or not keyword.strip():
            raise ValueError("keyword 应为非空的证券代码或简称。")
        with market_connection() as connection:
            rows = connection.execute(
                """
                SELECT symbol, coalesce(stock_name, '') AS name
                FROM (SELECT DISTINCT symbol FROM prices)
                LEFT JOIN stock_names USING (symbol)
                WHERE contains(symbol, $term) OR contains(upper(stock_name), $term)
                ORDER BY (symbol = $term OR upper(stock_name) = $term) DESC NULLS LAST,
                         symbol
                LIMIT 50
                """,
                {"term": keyword.strip().upper()},
            ).fetchall()
        return [{"symbol": code, "name": name} for code, name in rows]

    def prices(
        self,
        symbols: list[str],
        start: str,
        end: str,
        warmup: int = 0,
    ) -> pd.DataFrame:
        """Read daily prices including suspended sessions and optional history.

        Args:
            symbols: Distinct Shanghai/Shenzhen symbols, e.g. ['600519.SH'].
            start: Inclusive evaluation start in YYYY-MM-DD format.
            end: Inclusive evaluation end in YYYY-MM-DD format.
            warmup: Number of additional market sessions before start, if present.

        Returns:
            All prices columns, ordered by date and symbol, one row per observed
            stock-day. A newly listed stock may have fewer warmup observations.
        """
        return self._slice(
            symbols,
            start,
            end,
            warmup,
            with_fundamentals=False,
        )

    def panel(
        self,
        symbols: list[str],
        start: str,
        end: str,
        warmup: int = 0,
    ) -> pd.DataFrame:
        """Join same-date fundamentals without dropping missing observations.

        Args:
            symbols: Distinct Shanghai/Shenzhen securities.
            start: First evaluation date in YYYY-MM-DD format.
            end: Last evaluation date in YYYY-MM-DD format.
            warmup: Requested number of preceding market sessions.

        Returns:
            Prices ordered by date and symbol, with nullable fundamental columns.
            The source does not establish a publication time for every field.
        """
        return self._slice(
            symbols,
            start,
            end,
            warmup,
            with_fundamentals=True,
        )

    def _slice(
        self,
        symbols: list[str],
        start: str,
        end: str,
        warmup: int,
        with_fundamentals: bool,
    ) -> pd.DataFrame:
        """Apply a common market calendar to a validated symbol selection.

        Args:
            symbols: Requested exchange-qualified codes.
            start: First evaluation date in YYYY-MM-DD format.
            end: Final evaluation date in YYYY-MM-DD format.
            warmup: Additional prior sessions to read.
            with_fundamentals: Include nullable same-day valuation fields.

        Returns:
            Prices and optional fundamentals, one row per available stock-day.
        """
        first, last = date_range(start, end)
        if not isinstance(symbols, list) or not symbols:
            raise ValueError("symbols 应为非空证券代码列表。")
        codes = [_symbol(symbol) for symbol in symbols]
        if len(set(codes)) != len(codes):
            raise ValueError(f"symbols 存在重复代码，实际为 {codes}")
        if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
            raise ValueError(f"warmup 应为非负交易日整数，实际为 {warmup!r}")

        # SQL fragments are fixed. Codes and date bounds always use parameters.
        fields = ", f.* EXCLUDE (date, symbol)" if with_fundamentals else ""
        join = "LEFT JOIN fundamentals f USING (date, symbol)" if with_fundamentals else ""
        with market_connection() as connection:
            frame = connection.execute(
                f"""
                WITH history AS (
                    SELECT DISTINCT date FROM prices WHERE date < $first
                    ORDER BY date DESC LIMIT $warmup
                )
                SELECT p.* {fields} FROM prices p {join}
                WHERE p.symbol IN (SELECT unnest($codes))
                  AND p.date BETWEEN coalesce((SELECT min(date) FROM history), $first) AND $last
                ORDER BY p.date, p.symbol
                """,
                {"first": first, "last": last, "codes": codes, "warmup": warmup},
            ).df()

        _validate_slice(
            frame,
            codes,
            first,
            last,
        )
        return frame


def validate_data(prices: pd.DataFrame) -> None:
    """Check quote keys, marks and trading flags before pivoting.

    Args:
        prices: Daily long table [observed stock days, fields].

    Returns:
        None. Invalid observations raise ValueError with the affected field.
    """
    required = {"date", "symbol", "adj_close", "tradable"}
    missing = required.difference(prices.columns)
    if missing or prices.empty:
        raise ValueError(f"prices 不能为空且应包含行情字段，缺少 {sorted(missing)}")
    dates = pd.DatetimeIndex(pd.to_datetime(prices["date"]))
    if dates.hasnans or dates.tz is not None or not dates.equals(dates.normalize()):
        raise ValueError("prices.date 应为不含时区和时分秒的有效交易日")
    keys = pd.MultiIndex.from_arrays([dates, prices["symbol"]])
    if prices["symbol"].isna().any() or not keys.is_unique:
        raise ValueError("prices 的 date、symbol 不能缺失或重复")
    if not prices["tradable"].isin([False, True]).all():
        raise ValueError("prices.tradable 应为布尔值或 0、1")
    close = pd.to_numeric(prices["adj_close"], errors="coerce")
    if close.isna().any() or not (np.isfinite(close) & close.gt(0)).all():
        raise ValueError("prices.adj_close 应为有限正数")


def align_calendar(prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> MarketData:
    """Align quote marks without inventing trade opportunities.

    Args:
        prices: Daily long table [observed stock days, fields].
        calendar: Sorted unique exchange days [sessions] covering all quotes.

    Returns:
        Adjusted marks and eligibility masks [sessions, assets]. Only a reported
        halt can carry a mark. Missing stock-days may indicate a delisting.
    """
    validate_data(prices)
    if calendar.hasnans or not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("calendar 必须是严格递增的有效交易日")
    quotes = prices.assign(date=pd.to_datetime(prices["date"]))
    if not quotes["date"].isin(calendar).all():
        raise ValueError("calendar 必须覆盖全部 prices.date")

    panel = quotes.set_index(["date", "symbol"])
    close = panel["adj_close"].astype(float).unstack().reindex(calendar)
    status = panel["tradable"].unstack().reindex(calendar)
    tradable = status.eq(True).fillna(False)
    marks = close.where(tradable).ffill().where(status.notna())
    return MarketData(marks, tradable)


def market_panel(prices: pd.DataFrame) -> MarketData:
    """Align a long history to the union of observed dates.

    Args:
        prices: Daily quotes [observed stock days, fields].

    Returns:
        Marks and trading masks [days, assets] in increasing date order.
    """
    if "date" not in prices:
        raise ValueError("prices 缺少 date 字段")
    dates = pd.DatetimeIndex(pd.to_datetime(prices["date"])).unique().sort_values()
    return align_calendar(prices, dates)


def return_matrix(prices: pd.DataFrame) -> pd.DataFrame:
    """Mark suspended assets flat and recognize price gaps on resumption.

    Args:
        prices: Daily quotes [observed stock days, fields].

    Returns:
        Wide simple returns [days, assets], NaN before the first return.
    """
    return market_panel(prices).returns


def load_prices(
    symbols: list[str],
    start: str,
    end: str,
    warmup: int = 0,
) -> pd.DataFrame:
    """Read raw and adjusted prices including optional signal history.

    Args:
        symbols: Unique Shanghai/Shenzhen stock codes.
        start: Inclusive YYYY-MM-DD evaluation start.
        end: Inclusive YYYY-MM-DD end.
        warmup: Number of preceding exchange sessions.

    Returns:
        Quotes [observed stock days, fields]. Daily closing information becomes
        available at session close, while historical ingestion times are unknown.
    """
    quotes = MarketDataStore().prices(
        symbols,
        start,
        end,
        warmup,
    )
    return quotes.assign(
        available_at=quotes["date"] + pd.Timedelta(hours=15),
        updated_at=pd.NaT,
    )


def load_fundamentals(symbols: list[str], start: str, end: str) -> pd.DataFrame:
    """Fetch observed valuation snapshots with explicit unknown publication times.

    Args:
        symbols: Unique Shanghai/Shenzhen stock codes.
        start: Inclusive YYYY-MM-DD start.
        end: Inclusive YYYY-MM-DD end.

    Returns:
        Fields [observed stock days, fields]. The source contains no verified
        release or ingestion timestamps. These must be supplied before asof_join.
    """
    panel = MarketDataStore().panel(symbols, start, end)
    fields = [
        "date", "symbol", "industry", "pe_ttm", "pb_mrq", "ps_ttm",
        "pcf_ncf_ttm", "total_market_cap", "circulating_a_market_cap",
    ]
    return panel[fields].assign(available_at=pd.NaT, updated_at=pd.NaT)


def load_returns(symbols: list[str], start: str, end: str) -> pd.DataFrame:
    """Load adjusted close returns including a preceding mark when available.

    Args:
        symbols: Unique Shanghai/Shenzhen stock codes.
        start: Inclusive YYYY-MM-DD start.
        end: Inclusive YYYY-MM-DD end.

    Returns:
        Simple decimal returns [scoring days, assets].
    """
    prices = load_prices(
        symbols,
        start,
        end,
        warmup=1,
    )
    return return_matrix(prices).loc[start:end]


def load_universe(start: str, end: str, industry: str | None = None) -> Universe:
    """Build daily historical membership including suspended and delisted stocks.

    Args:
        start: Inclusive YYYY-MM-DD start.
        end: Inclusive YYYY-MM-DD end.
        industry: Optional exact daily industry name.

    Returns:
        Universe with membership rows [observed stock days, fields].
    """
    first, last = date_range(start, end)
    with market_connection() as connection:
        members = connection.execute(
            """
            SELECT date, symbol, tradable, is_st, industry
            FROM prices LEFT JOIN fundamentals USING (date, symbol)
            WHERE date BETWEEN ? AND ? AND (? IS NULL OR industry = ?)
            ORDER BY date, symbol
            """,
            [first, last, industry, industry],
        ).df()
    return Universe(members)


def get_trading_calendar(start: str, end: str) -> pd.DatetimeIndex:
    """Read actual exchange sessions covered by the source.

    Args:
        start: Inclusive YYYY-MM-DD start.
        end: Inclusive YYYY-MM-DD end.

    Returns:
        Sorted trading dates [sessions].
    """
    with market_connection() as connection:
        days = connection.execute(
            "SELECT DISTINCT date FROM prices WHERE date BETWEEN ? AND ? ORDER BY date",
            date_range(start, end),
        ).df()
    return pd.DatetimeIndex(days["date"])


def get_data_snapshot(version: str | None = None) -> DataSnapshot:
    """Pin or verify the current source revision before taking a data slice.

    Args:
        version: Previously observed revision marker or None for current coverage.

    Returns:
        DataSnapshot. Older revisions require the persisted experiment slice.
    """
    snapshot = DataSnapshot(**MarketDataStore().snapshot_info())
    if version is not None and version != snapshot.version:
        raise ValueError(f"请求版本 {version} 与当前版本 {snapshot.version} 不一致")
    return snapshot


def asof_join(decisions: pd.DataFrame, observations: pd.DataFrame) -> pd.DataFrame:
    """Resolve the latest publicly available observation per symbol at each decision.

    Args:
        decisions: [decisions, fields] with symbol and exact decision_at timestamps.
        observations: [releases, fields] with symbol, date, verified available_at and
            optional updated_at. Revisions must carry their own availability time.

    Returns:
        Original decision rows with release fields [decisions, combined fields],
        preserving nulls where a prior release does not exist.
    """
    for frame, required in (
        (decisions, {"symbol", "decision_at"}),
        (observations, {"symbol", "date", "available_at"}),
    ):
        if not required <= set(frame.columns) or frame[list(required)].isna().any().any():
            raise ValueError(f"时间对齐需要非空的 {sorted(required)}，禁止推测公告日")

    decision_times = pd.to_datetime(decisions["decision_at"])
    release_times = pd.to_datetime(observations["available_at"])
    if decision_times.dt.tz != release_times.dt.tz:
        raise ValueError("decision_at、available_at 必须采用相同的时区")
    left = decisions.assign(decision_at=decision_times.dt.as_unit("ns"))
    right = observations.assign(available_at=release_times.dt.as_unit("ns"))
    if right.duplicated(["symbol", "available_at"]).any():
        raise ValueError("同一 symbol、available_at 有多条记录，请先明确披露顺序")
    order = left["decision_at"].argsort(kind="stable")
    merged = pd.merge_asof(
        left.iloc[order],
        right.sort_values("available_at"),
        by="symbol",
        left_on="decision_at",
        right_on="available_at",
        direction="backward",
        suffixes=("", "_observation"),
    )
    return merged.iloc[np.argsort(order.to_numpy())].set_axis(decisions.index)
