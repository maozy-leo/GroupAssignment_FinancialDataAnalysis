"""Read pinned research data from a portable DuckDB snapshot."""

import json
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from FinalProject.contracts import MARKET, ResearchError

DEFAULT_DB = Path(__file__).resolve().parents[1] / "group_finance.duckdb"


def _date_bound(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except (ValueError, TypeError) as error:
        raise ResearchError("INVALID_REQUEST", f"日期 {value!r} 应为 YYYY-MM-DD。") from error


def align_observations(bars: pd.DataFrame, frequency: str, end: str) -> pd.DataFrame:
    """Create a common-date price panel, preserving source week-ending conventions.

    Args:
        bars: Long table with bar_date, instrument_id, frequency and close fields.
        frequency: Output frequency, daily or weekly.
        end: Last allowed observation date, ISO date in Asia/Shanghai.

    Returns:
        Float close prices with shape [common dates, requested instruments]; no filling.
    """
    if frequency not in {"daily", "weekly"}:
        raise ResearchError("INVALID_REQUEST", f"频率应为 daily 或 weekly，收到 {frequency!r}。")
    bound = pd.Timestamp(_date_bound(end))
    if bars.empty:
        raise ResearchError("INSUFFICIENT_DATA", f"{end} 前缺少观测。")
    if frequency == "daily" and (bars["frequency"] != "daily").any():
        raise ResearchError("INVALID_REQUEST", "周频原始观测仅支持周频研究。")
    ordered = bars.sort_values("bar_date")
    dates = pd.to_datetime(ordered["bar_date"])
    ordered = ordered.loc[dates <= bound].copy()
    if frequency == "weekly":
        # Keep Sunday labels for both closes and benchmark so that returns span
        # the same endpoints, including weeks shortened by a holiday.
        dates = pd.to_datetime(ordered["bar_date"])
        ordered["bar_date"] = dates.dt.to_period("W-SUN").dt.end_time.dt.normalize()
        ordered = ordered.loc[ordered["bar_date"] <= bound]
        ordered = ordered.drop_duplicates(["bar_date", "instrument_id"], keep="last")
    panel = ordered.pivot(index="bar_date", columns="instrument_id", values="close")
    panel = panel.dropna().sort_index().astype(float)
    panel.index = pd.DatetimeIndex(panel.index, name="date")
    panel.columns.name = None
    if panel.empty:
        raise ResearchError("INSUFFICIENT_DATA", f"{end} 前没有共同有效观测。")
    return panel


class MarketRepository:
    """Read market and simulation snapshots using a fresh read-only connection per call."""

    def __init__(self, database: Path | str = DEFAULT_DB) -> None:
        self.database = Path(database)

    def _connect(self) -> duckdb.DuckDBPyConnection:
        if not self.database.is_file():
            raise ResearchError("INSUFFICIENT_DATA", f"找不到行情数据库 {self.database.name}。")
        return duckdb.connect(str(self.database), read_only=True)

    def catalog(self, snapshot_id: str = MARKET) -> pd.DataFrame:
        """List instruments available in a snapshot.

        Args:
            snapshot_id: Immutable registered snapshot identifier.

        Returns:
            One row per instrument with price basis, native frequency and source.
        """
        with self._connect() as connection:
            catalog = connection.execute(
                "SELECT * FROM instruments WHERE snapshot_id=? ORDER BY instrument_id",
                [snapshot_id],
            ).df()
        if catalog.empty:
            raise ResearchError("INSUFFICIENT_DATA", f"快照 {snapshot_id!r} 缺少资产目录。")
        return catalog

    def resolve_instruments(self, instruments: list[str], snapshot_id: str = MARKET) -> list[str]:
        """Resolve canonical, exchange-prefixed or unique six-digit symbols in order.

        Args:
            instruments: Nonempty ordered list of asset codes.
            snapshot_id: Immutable input snapshot identifier.

        Returns:
            Ordered unique canonical identifiers, e.g. 510050.SH.
        """
        if not isinstance(instruments, list) or not instruments:
            raise ResearchError("INVALID_REQUEST", "请提供非空证券代码列表。")
        catalog = self.catalog(snapshot_id)
        available = catalog["instrument_id"].tolist()
        resolved = []
        for code in instruments:
            if not isinstance(code, str):
                raise ResearchError("INVALID_REQUEST", f"证券代码须为字符串，收到 {code!r}。")
            symbol = code.strip().upper()
            if symbol[:2] in {"SH", "SZ"}:
                symbol = f"{symbol[2:].lstrip('.')}.{symbol[:2]}"
            matches = [item for item in available if symbol in (item, item.split(".")[0])]
            if len(matches) != 1:
                raise ResearchError(
                    "INVALID_REQUEST", f"快照 {snapshot_id} 中无法唯一匹配 {code!r}。"
                )
            resolved.append(matches[0])
        if len(set(resolved)) != len(resolved):
            raise ResearchError("INVALID_REQUEST", "证券代码列表包含重复项。")
        return resolved

    def load_bars(
        self,
        instruments: list[str],
        end: str,
        snapshot_id: str = MARKET,
    ) -> pd.DataFrame:
        """Read native-frequency bars and source metadata up to a date.

        Args:
            instruments: Instrument identifiers in the snapshot.
            end: Inclusive information cutoff, YYYY-MM-DD.
            snapshot_id: Immutable input snapshot identifier.

        Returns:
            Long table with one row per native observation, including available_at.
        """
        bound = _date_bound(end)
        codes = self.resolve_instruments(instruments, snapshot_id)
        with self._connect() as connection:
            bars = connection.execute(
                """SELECT b.*, i.source_id, i.price_basis, i.name
                   FROM market_bars b JOIN instruments i USING (snapshot_id, instrument_id)
                   WHERE b.snapshot_id=? AND b.instrument_id IN (SELECT unnest(?))
                     AND b.bar_date <= ? ORDER BY b.bar_date, b.instrument_id""",
                [snapshot_id, codes, bound],
            ).df()
        if len(set(bars["instrument_id"])) != len(codes):
            missing = set(codes) - set(bars["instrument_id"])
            raise ResearchError(
                "INSUFFICIENT_DATA", f"{end} 前缺少行情：{', '.join(sorted(missing))}。"
            )
        return bars

    def prices(
        self,
        instruments: list[str],
        frequency: str,
        end: str,
        snapshot_id: str = MARKET,
    ) -> pd.DataFrame:
        """Return aligned close prices including all available warmup history.

        Args:
            instruments: Ordered instrument identifiers.
            frequency: daily or weekly.
            end: Inclusive cutoff date.
            snapshot_id: Immutable input snapshot identifier.

        Returns:
            Float64 panel [common dates, instruments], ordered as requested.
        """
        codes = self.resolve_instruments(instruments, snapshot_id)
        bars = self.load_bars(codes, end, snapshot_id)
        return align_observations(bars, frequency, end)[codes]

    def status(
        self,
        instruments: list[str],
        frequency: str,
        end: str,
        snapshot_id: str = MARKET,
    ) -> dict:
        """Describe aligned input coverage and source provenance.

        Args:
            instruments: Ordered instrument identifiers.
            frequency: Requested analysis frequency.
            end: Inclusive cutoff date.
            snapshot_id: Immutable input snapshot identifier.

        Returns:
            JSON-compatible coverage, per-instrument metadata and data quality.
            Counts include the history available for warmup.
        """
        bars = self.load_bars(instruments, end, snapshot_id)
        panel = align_observations(bars, frequency, end)
        with self._connect() as connection:
            kind, version = connection.execute(
                "SELECT data_kind, transform_version FROM data_snapshots WHERE snapshot_id=?",
                [snapshot_id],
            ).fetchone()
            quality = self._weekly_quote_gaps(
                connection,
                snapshot_id,
                end,
                bars["source_id"].unique().tolist(),
            )
        coverage = {}
        for code, rows in bars.groupby("instrument_id"):
            coverage[code] = {
                "source": rows["source_id"].iloc[0],
                "price_basis": rows["price_basis"].iloc[0],
                "native_rows": int(len(rows)),
                "native_frequency": rows["frequency"].iloc[0],
                "native_start": rows["bar_date"].min().date().isoformat(),
                "native_end": rows["bar_date"].max().date().isoformat(),
            }
        return {
            "snapshot_id": snapshot_id,
            "transform_version": version,
            "data_kind": kind,
            "is_simulated": kind == "simulated",
            "access_mode": "cache",
            "frequency": frequency,
            "sources": sorted(bars["source_id"].unique().tolist()),
            "start": panel.index.min().date().isoformat(),
            "end": panel.index.max().date().isoformat(),
            "row_count": int(len(panel)),
            "instruments": coverage,
            "weekly_source_gaps": quality,
        }

    @staticmethod
    def _weekly_quote_gaps(
        connection: duckdb.DuckDBPyConnection,
        snapshot_id: str,
        end: str,
        sources: list[str],
    ) -> list[dict]:
        """Explain missing weekly source quotes using the observed index calendar.

        Args:
            connection: Open read-only database connection.
            snapshot_id: Pinned snapshot containing the source audit.
            end: Research information cutoff, inclusive.
            sources: Source identifiers in the requested price panel.

        Returns:
            Missing quote-cell counts and calendar evidence for affected weeks.
        """
        source = "course/price_matrix.csv"
        if source not in sources:
            return []
        audit = connection.execute(
            "SELECT quality_details FROM ingestion_audit WHERE snapshot_id=? AND source_id=?",
            [snapshot_id, source],
        ).fetchone()
        missing = json.loads(audit[0])["missing_assets_by_date"]
        calendar_rows = connection.execute(
            """SELECT bar_date FROM market_bars WHERE snapshot_id=?
               AND instrument_id='000300.SH' AND frequency='daily' AND bar_date<=?""",
            [snapshot_id, _date_bound(end)],
        ).fetchall()
        calendar = {row[0] for row in calendar_rows}
        first = min(calendar) if calendar else None
        last = max(calendar) if calendar else None
        result = []
        for label, count in sorted(missing.items()):
            if label > end:
                continue
            sunday = date.fromisoformat(label)
            monday = sunday - timedelta(days=6)
            status = "基准目录未覆盖"
            if first is not None and first <= monday and monday <= last:
                observed = any(monday + timedelta(days=n) in calendar for n in range(7))
                status = "该周有基准行情" if observed else "该周无基准交易记录"
            result.append(
                {
                    "week": label,
                    "source_missing_cells": count,
                    "calendar_evidence": status,
                }
            )
        return result

    def load_yields(
        self,
        tenor_years: float,
        start: str,
        end: str,
        snapshot_id: str = MARKET,
    ) -> pd.DataFrame:
        """Query observed Chinese government yields at one maturity.

        Args:
            tenor_years: Positive maturity in years.
            start: Inclusive first observation date.
            end: Inclusive last observation date.
            snapshot_id: Immutable input snapshot identifier.

        Returns:
            Ordered rows with observation date, availability and yield as a decimal.
        """
        first, last = _date_bound(start), _date_bound(end)
        if not tenor_years > 0 or last < first:
            raise ResearchError("INVALID_REQUEST", "请检查国债期限与日期区间。")
        with self._connect() as connection:
            frame = connection.execute(
                """SELECT observation_date, available_at, yield_decimal FROM yield_observations
                   WHERE snapshot_id=? AND curve_id='CN_GOV' AND tenor_years=?
                     AND observation_date BETWEEN ? AND ? ORDER BY observation_date""",
                [snapshot_id, tenor_years, first, last],
            ).df()
        if frame.empty:
            raise ResearchError("INSUFFICIENT_DATA", "指定快照、期限和区间缺少国债收益率。")
        return frame
