"""Read immutable research inputs from the project's local daily DuckDB."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .features import trading_date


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
