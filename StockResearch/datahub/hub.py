"""Unified reads across frozen stock histories and independently verified daily closes."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..market import BAR_FIELDS, CHINA, StockMarket, _normalized_symbols
from ..warehouse import FACTOR_KEYS, MarketWarehouse
from ..warehouse_factors import SOURCE_KEYS
from .provider import fetch_provider
from .storage import Sidecar


def _period(start: str, end: str) -> None:
    for value in (start, end):
        if date.fromisoformat(value).isoformat() != value:
            raise ValueError("日期应为 YYYY-MM-DD。")
    if start > end:
        raise ValueError("起始日期晚于结束日期。")


def _stock_filter(symbols: list[str] | None) -> tuple[str, list]:
    return (
        ("", [])
        if symbols is None
        else (" AND symbol IN (SELECT unnest(?))", [_normalized_symbols(symbols)])
    )


class DataHub:
    """Serve dated stock observations, immutable research slices and real sector vintages."""

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory)
        self.side = Sidecar(self.directory / "datahub")
        history = self.directory / "warehouse"
        self.history = MarketWarehouse(history) if (history / "market.duckdb").is_file() else None

    def _scope(self) -> tuple[str, str] | None:
        if not self.history:
            return None
        with self.history._connection() as db:
            return db.execute("SELECT start_day::VARCHAR,end_day::VARCHAR FROM settings").fetchone()

    def covers_calendar(self, start: str, end: str) -> bool:
        """Check that market holidays as well as trading days are known throughout.

        Args:
            start: Inclusive first ISO date.
            end: Inclusive last ISO date.

        Returns:
            True if the archive or a verified provider calendar covers every natural day.
        """
        _period(start, end)
        left, right = date.fromisoformat(start), date.fromisoformat(end)
        scope = self._scope()
        periods = [(left, right)]
        if scope:
            lower, upper = map(date.fromisoformat, scope)
            periods = [
                (left, min(right, lower - timedelta(days=1))),
                (max(left, upper + timedelta(days=1)), right),
            ]
        with self.side.connection() as db:
            for first, last in periods:
                if first <= last:
                    count = db.execute(
                        "SELECT count(*) FROM calendar WHERE date BETWEEN ? AND ?", [first, last]
                    ).fetchone()[0]
                    if count != (last - first).days + 1:
                        return False
        return True

    def _window(
        self,
        symbols: list[str] | None,
        start: str,
        end: str,
        table: str,
        columns: str = "*",
    ) -> pd.DataFrame:
        if not self.history:
            return pd.DataFrame()
        tail, params = _stock_filter(symbols)
        with self.history._connection() as db:
            return db.execute(
                f"SELECT {columns} FROM {table} WHERE date BETWEEN ? AND ? {tail} ORDER BY date,symbol",
                [start, end, *params],
            ).df()

    def sessions(self, start: str, end: str) -> list[str]:
        """Return all verified exchange sessions in the inclusive calendar range.

        Args:
            start: Inclusive first date in YYYY-MM-DD format.
            end: Inclusive last date in YYYY-MM-DD format.

        Returns:
            Sorted ISO dates of verified open exchange sessions.
        """
        _period(start, end)
        with self.side.connection() as db:
            days = {
                r[0]
                for r in db.execute(
                    "SELECT date::VARCHAR FROM calendar WHERE is_open AND date BETWEEN ? AND ?",
                    [start, end],
                ).fetchall()
            }
        if self.history:
            with self.history._connection() as db:
                days.update(
                    r[0]
                    for r in db.execute(
                        "SELECT date::VARCHAR FROM sessions WHERE date BETWEEN ? AND ?",
                        [start, end],
                    ).fetchall()
                )
        return sorted(days)

    def available_dates(self, limit: int = 30, offset: int = 0) -> list[str]:
        """Page backwards through sessions with at least one durable quote.

        Args:
            limit: Maximum number of records on this page.
            offset: Number of eligible records to skip.

        Returns:
            Available ISO dates in descending order.
        """
        if limit < 1 or offset < 0:
            raise ValueError("limit 应为正，offset 应非负。")
        available = set(self.side.dates())
        if self.history:
            with self.history._connection() as db:
                available.update(
                    row[0]
                    for row in db.execute("SELECT DISTINCT date::VARCHAR FROM bars").fetchall()
                )
        return sorted(available, reverse=True)[offset : offset + limit]

    def symbols(self, as_of: str) -> pd.DataFrame:
        """Return historically eligible codes and their dated or last-known names.

        Args:
            as_of: Requested historical observation date. None selects the latest applicable local session.

        Returns:
            DataFrame [securities, symbol and name].
        """
        _period(as_of, as_of)
        with self.side.connection() as db:
            members = db.execute(
                "SELECT symbol,name FROM members WHERE date=? ORDER BY symbol", [as_of]
            ).df()
        if len(members) or not self.history:
            return members
        with self.history._connection() as db:
            return db.execute(
                """SELECT symbol,universe_listing->>'$.name' AS name FROM jobs
                WHERE json_extract_string(universe_listing,'$.first_session')<=?
                AND json_extract_string(universe_listing,'$.last_session')>=? ORDER BY symbol""",
                [as_of, as_of],
            ).df()

    def archived_stock_names(self) -> dict[str, str]:
        """Return the most recent local name of each stock seen in a daily close.

        Returns:
            Stock code to display name, including stocks subsequently delisted.
            Use symbols(as_of) for point-in-time membership.
        """
        with self.side.connection() as db:
            return dict(
                db.execute(
                    "SELECT symbol, arg_max(name, date) FROM members GROUP BY symbol"
                ).fetchall()
            )

    def sectors(self, as_of: str, symbols: list[str] | None = None) -> pd.DataFrame:
        """Return the last observed classification vintage available on or before as_of.

        Args:
            as_of: Requested historical observation date. None selects the latest applicable local session.
            symbols: Selected A-share identifiers; None requests the available universe.

        Returns:
            DataFrame [classified securities, source date/code/industry/classification].
        """
        _period(as_of, as_of)
        tail, params = _stock_filter(symbols)
        with self.side.connection() as db:
            return db.execute(
                f"""SELECT as_of,date,symbol,industry,classification FROM industries
                WHERE as_of=(SELECT max(as_of) FROM sector_vintages WHERE as_of<=?)
                AND industry<>'' {tail} ORDER BY symbol""",
                [as_of, *params],
            ).df()

    def sector_history(
        self,
        start: str,
        end: str,
        symbols: list[str] | None = None,
    ) -> pd.DataFrame:
        """Return full observed vintages plus the last vintage available at the start.

        Args:
            start: Inclusive first date in YYYY-MM-DD format.
            end: Inclusive last date in YYYY-MM-DD format.
            symbols: Selected A-share identifiers; None requests the available universe.

        Returns:
            DataFrame [vintage-stock observations, as_of/date/symbol/industry/classification].
        """
        _period(start, end)
        tail, params = _stock_filter(symbols)
        with self.side.connection() as db:
            return db.execute(
                f"""SELECT as_of,date,symbol,industry,classification FROM industries
                WHERE (as_of=(SELECT max(as_of) FROM sector_vintages WHERE as_of<=?) OR as_of BETWEEN ? AND ?)
                {tail} ORDER BY as_of,symbol""",
                [start, start, end, *params],
            ).df()

    def bars(
        self,
        symbols: list[str] | None,
        start: str,
        end: str,
    ) -> pd.DataFrame:
        """Fetch raw and coherently adjusted bars ordered by exchange date and stock.

        Args:
            symbols: Selection of codes, or None for the available full market.
            start: Inclusive first requested date.
            end: Inclusive last requested date.

        Returns:
            DataFrame [stock-day observations, BAR_FIELDS]. The frozen warehouse owns
            overlap. Later rows extend its last price basis using ex-date preclose.
            A stock seen only in daily closes starts at raw prices on its first day.
        """
        _period(start, end)
        base = self._window(
            symbols,
            start,
            end,
            "bars",
        )
        tail, params = _stock_filter(symbols)
        with self.side.connection() as db:
            daily = db.execute(
                f"""SELECT b.* EXCLUDE({",".join(chr(34) + k + chr(34) for k in SOURCE_KEYS)}),
                e.symbol IS NOT NULL AS is_event FROM bars b LEFT JOIN events e USING(date,symbol)
                WHERE date<=? {tail} ORDER BY symbol,date""",
                [end, *params],
            ).df()
        if daily.empty:
            return base if len(base.columns) else pd.DataFrame(columns=BAR_FIELDS)
        anchors = pd.DataFrame(columns=["symbol", "last_date", "close", "adj_factor"])
        if self.history:
            with self.history._connection() as db:
                anchors = db.execute(
                    f"""SELECT symbol,max(date) AS last_date,arg_max(close,date) AS close,
                    arg_max(adj_factor,date) AS adj_factor FROM bars WHERE date<=? {tail} GROUP BY symbol""",
                    [end, *params],
                ).df()
        anchors = anchors.rename(columns={"close": "anchor_close", "adj_factor": "anchor_factor"})
        daily = daily.merge(
            anchors,
            on="symbol",
            how="left",
            validate="many_to_one",
        )
        anchor_dates = pd.to_datetime(daily["last_date"])
        daily = daily.loc[anchor_dates.isna() | daily.date.gt(anchor_dates)].copy()
        if daily.empty:
            return base if len(base.columns) else pd.DataFrame(columns=BAR_FIELDS)
        base_scale = pd.to_numeric(daily.anchor_factor).astype(float).fillna(1.0)
        previous = daily.groupby("symbol").close.shift().fillna(pd.to_numeric(daily.anchor_close))
        ratio = (previous / daily.preclose).where(daily.is_event & previous.notna(), 1.0)
        if not np.isfinite(ratio).all() or ratio.le(0).any():
            raise ValueError("除权日前收不足以延伸既有复权价格基准。")
        daily["adj_factor"] = base_scale * ratio.groupby(daily.symbol).cumprod()
        for field in ("open", "high", "low", "close"):
            daily[f"adj_{field}"] = daily[field] * daily.adj_factor
        new = daily.loc[daily.date.between(start, end), BAR_FIELDS]
        result = pd.concat([base, new], ignore_index=True) if len(base) else new
        return result.sort_values(["date", "symbol"]).reset_index(drop=True)

    def day(self, as_of: str | None = None) -> dict:
        """Describe actual and expected members of the last locally observable session.

        Args:
            as_of: Requested historical observation date. None selects the latest applicable local session.

        Returns:
            Observed and expected membership, classification coverage and data date.
        """
        requested = as_of or datetime.now(CHINA).date().isoformat()
        _period(requested, requested)
        with self.side.connection() as db:
            latest = db.execute(
                "SELECT max(date)::VARCHAR FROM daily WHERE date<=?", [requested]
            ).fetchone()[0]
        hist_date = None
        if self.history:
            with self.history._connection() as db:
                hist_date = db.execute(
                    "SELECT max(date)::VARCHAR FROM bars WHERE date<=?", [requested]
                ).fetchone()[0]
        when = max((d for d in (latest, hist_date) if d), default=None)
        result = dict(
            date=when,
            as_of=when,
            requested_as_of=requested,
            expected=0,
            observed=0,
            complete=False,
            sectors=0,
            source="BaoStock",
        )
        if when is None:
            return result
        stocks = self.symbols(when)
        if when == latest:
            observed = len(stocks)
        else:
            with self.history._connection() as db:
                observed = db.execute("SELECT count(*) FROM bars WHERE date=?", [when]).fetchone()[
                    0
                ]
        groups = self.sectors(when)
        result.update(
            expected=len(stocks),
            observed=observed,
            complete=bool(len(stocks) and len(stocks) == observed),
            sectors=len(set(stocks.symbol) & set(groups.symbol)),
        )
        return result

    def status(self) -> dict:
        """Summarize local daily observations, industry vintages and frozen download jobs.

        Returns:
            Warehouse progress, daily cross-section counts and industry freshness.
        """
        from .industry_archive import archive_summary

        latest = self.day()
        with self.side.connection() as db:
            daily, rows = db.execute(
                "SELECT count(*),coalesce(sum(expected),0) FROM daily"
            ).fetchone()
            vintages, sector_day = db.execute(
                "SELECT count(*),max(as_of)::VARCHAR FROM sector_vintages"
            ).fetchone()
            effective = db.execute(
                "SELECT max(date)::VARCHAR FROM industries WHERE as_of=?", [sector_day]
            ).fetchone()[0]

        history = self.history.status() if self.history else {}
        if self.history:
            history["state"] = self.history.progress_state(history)
        return {
            "latest_date": latest["date"],
            "latest": latest,
            "increment_dates": daily,
            "increment_bars": int(rows),
            "sector_snapshots": vintages,
            "sector_history": archive_summary(self),
            "sector_as_of": sector_day,
            "sector_effective_date": effective,
            "warehouse": history,
            "database_bytes": self.side.database.stat().st_size,
            "provider": "BaoStock",
        }

    def sync_sectors(self, as_of: str | None = None) -> dict:
        """Query the dated whole-market industry classification once, with idempotent storage.

        Args:
            as_of: Requested historical observation date. None selects the latest applicable local session.

        Returns:
            Query as-of, actual classification date and classified stock count.
        """
        day = _cutoff(as_of)
        with self.side.connection() as db:
            existing = db.execute(
                "SELECT total FROM sector_vintages WHERE as_of=?", [day]
            ).fetchone()
        if not existing:
            self.side.save_sectors(fetch_provider({"operation": "sectors", "as_of": day}), day)
        data = self.sectors(day)
        return {
            "as_of": day,
            "classified": len(data),
            "source_date": str(data.date.max().date()) if len(data) else None,
        }

    def sync_sector_history(self, start: str, end: str) -> dict:
        """Fetch one genuine as-of classification per month and record requested endpoints.

        Args:
            start: Beginning of archived industry history, inclusive.
            end: Last permitted as-of, inclusive.

        Returns:
            Counts and dates of the successfully stored historical classifications.
        """
        _period(start, end)
        _cutoff(end)
        if not self.covers_calendar(start, end):
            packet = fetch_provider(
                {"operation": "calendar", "as_of": end, "calendar_start": start}
            )
            self.side.save_calendar(packet)
        sessions = self.sessions(start, end)
        if not sessions:
            raise ValueError("区间没有交易日。")
        month_ends = {day[:7]: day for day in sessions}
        dates = sorted({sessions[0], sessions[-1], *month_ends.values()})
        from .industry_archive import acquire

        return acquire(
            self,
            start,
            end,
            dates,
        )

    def sector_coverage(self, start: str, end: str) -> dict:
        """Audit monthly industry vintages against the historical exchange calendar.

        Args:
            start: First requested calendar date, inclusive.
            end: Last requested calendar date, inclusive.

        Returns:
            Required and verified as-of counts, missing dates and invalid source vintages.
        """
        sessions = self.sessions(start, end)
        month_ends = {day[:7]: day for day in sessions}
        required = sorted({sessions[0], *month_ends.values()}) if sessions else []
        with self.side.connection() as db:
            checks = db.execute(
                """SELECT v.as_of::VARCHAR,v.total,count(i.symbol),
                count(*) FILTER(WHERE i.date>v.as_of OR i.date IS NULL)
                FROM sector_vintages v LEFT JOIN industries i USING(as_of)
                WHERE v.as_of::VARCHAR IN (SELECT unnest(?)) GROUP BY v.as_of,v.total ORDER BY v.as_of""",
                [required],
            ).fetchall()
        observed = {d for d, _, _, _ in checks}
        invalid = [d for d, total, rows, future in checks if total != rows or not rows or future]
        missing = sorted(set(required) - observed)
        complete = bool(
            required and not invalid and not missing and self.covers_calendar(start, end)
        )
        return {
            "start": start,
            "end": end,
            "required": len(required),
            "verified": len(observed) - len(invalid),
            "complete": complete,
            "missing": missing,
            "invalid": invalid,
        }

    def sync_latest(self, as_of: str | None = None, include_sectors: bool = True) -> dict:
        """Ingest missing closed sessions starting at the frozen end or first requested day.

        Args:
            as_of: Requested historical observation date. None selects the latest applicable local session.
            include_sectors: Also store the provider's industry classification observed on the date.

        Returns:
            Last available market day, coverage and publication state.
        """
        day = _cutoff(as_of)
        scope = self._scope()
        dates = self.side.dates()
        if scope and day < scope[1]:
            return {**self.day(day), "sync_state": "historical_archive"}
        cold = not scope and not dates
        start = (
            dates[-1]
            if dates and dates[-1] <= day
            else scope[1]
            if scope
            else (date.fromisoformat(day) - timedelta(days=35)).isoformat()
        )

        if day in dates:
            if include_sectors:
                self.sync_sectors(day)
            return {**self.day(day), "sync_state": "already_published"}
        reference = fetch_provider({"operation": "calendar", "as_of": day, "calendar_start": start})
        self.side.save_calendar(reference)
        targets = [d for d in self.sessions(start, day) if d not in dates]
        if cold:
            targets = targets[-1:]
        known = set()
        if self.history:
            with self.history._connection() as db:
                known.update(r[0] for r in db.execute("SELECT symbol FROM jobs").fetchall())
        with self.side.connection() as db:
            known.update(r[0] for r in db.execute("SELECT DISTINCT symbol FROM members").fetchall())
        for target in targets:
            packet = fetch_provider(
                {
                    "operation": "daily",
                    "as_of": target,
                    "calendar_start": target,
                    "include_sectors": include_sectors,
                    "known_symbols": sorted(known),
                }
            )
            if packet.get("date") != target or not packet.get("raw", {}).get("rows"):
                return {
                    **self.day(day),
                    "sync_state": "awaiting_publication",
                    "waiting_for": target,
                }
            self.side.save_day(packet)
            if include_sectors:
                self.side.save_sectors(packet, target)
        return {**self.day(day), "sync_state": "published" if targets else "no_new_session"}

    def factors(
        self,
        symbols: list[str] | None,
        start: str,
        end: str,
        keys: list[str] | None = None,
    ) -> pd.DataFrame:
        """Return the chosen dated factors over the combined stock universe.

        Args:
            symbols: Selected A-share identifiers; None requests the available universe.
            start: Inclusive first date in YYYY-MM-DD format.
            end: Inclusive last date in YYYY-MM-DD format.
            keys: Ordered factor keys selected from the registered catalog.

        Returns:
            DataFrame [stock-days, identifiers and the selected nullable factor fields].
        """
        from .factors import read_factors

        return read_factors(
            self,
            symbols,
            start,
            end,
            keys,
        )

    def factor_coverage(self, as_of: str | None = None) -> dict:
        """Count real non-null and unavailable observations for all 24 factors.

        Args:
            as_of: Requested historical observation date. None selects the latest applicable local session.

        Returns:
            Actual stock-day count plus valid and missing cells for each factor.
        """
        detail = self.day(as_of)
        if not detail["date"]:
            return {**detail, "factors": {}}
        values = self.factors(None, detail["date"], detail["date"])
        return {
            **detail,
            "factors": {
                key: {"valid": int(values[key].count()), "missing": int(values[key].isna().sum())}
                for key in FACTOR_KEYS
            },
        }

    def publish_subset(
        self,
        market: StockMarket,
        symbols: list[str],
        start: str,
        end: str,
    ) -> str:
        """Publish a complete canonical StockMarket snapshot and pin its factor observations.

        Args:
            market: Destination or source of immutable Quant Lab price snapshots.
            symbols: Selected A-share identifiers; None requests the available universe.
            start: Inclusive first date in YYYY-MM-DD format.
            end: Inclusive last date in YYYY-MM-DD format.

        Returns:
            Content-addressed price snapshot ID used to retrieve the pinned factors.
        """
        from .research import publish

        return publish(
            self,
            market,
            symbols,
            start,
            end,
        )

    def research_factors(
        self,
        snapshot_id: str,
        keys: list[str],
        manifest: dict,
    ) -> tuple[pd.DataFrame, dict] | None:
        """Read immutable factor values from a DataHub or frozen-warehouse export.

        Args:
            snapshot_id: Content-addressed identifier of the research price version.
            keys: Ordered factor keys selected from the registered catalog.
            manifest: Metadata for the exact immutable price version.

        Returns:
            Multi-indexed factor observations and source lineage, or None for an unrelated version.
        """
        from .research import read_export

        return read_export(
            self,
            snapshot_id,
            keys,
            manifest,
        )

    def completed_symbols(
        self,
        start: str,
        end: str,
        limit: int = 100,
        offset: int = 0,
        search: str = "",
    ) -> dict:
        """Page through symbols with complete research history over the requested range.

        Args:
            start: Inclusive first date in YYYY-MM-DD format.
            end: Inclusive last date in YYYY-MM-DD format.
            limit: Maximum number of records on this page.
            offset: Number of eligible records to skip.
            search: Optional stock-code or company-name substring.

        Returns:
            Total matching stocks and the requested page of identifiers, names and dates.
        """
        _period(start, end)
        if limit < 1 or offset < 0:
            raise ValueError("limit 应为正数，offset 应非负。")
        if not self.covers_calendar(start, end):
            return {"total": 0, "items": []}
        scope = self._scope()
        days = self.sessions(start, end)
        available = set(self.side.dates())
        if days and set(days) <= available:
            with self.side.connection() as db:
                rows = db.execute(
                    """SELECT symbol,arg_max(name,date) AS name,min(date)::VARCHAR AS first_session,
                    max(date)::VARCHAR AS last_session FROM members WHERE date BETWEEN ? AND ?
                    GROUP BY symbol HAVING symbol ILIKE ? OR arg_max(name,date) ILIKE ? ORDER BY symbol""",
                    [start, end, f"%{search}%", f"%{search}%"],
                ).df()
            return {
                "total": len(rows),
                "items": rows.iloc[offset : offset + limit].to_dict("records"),
            }
        if not self.history or not scope or start < scope[0]:
            return {"total": 0, "items": []}
        if end > scope[1] and (
            end > max(available, default=scope[1])
            or not set(d for d in self.sessions(scope[1], end) if d > scope[1]) <= available
        ):
            return {"total": 0, "items": []}
        with self.history._connection() as db:
            rows = db.execute(
                """SELECT symbol,json_extract_string(universe_listing,'$.name') AS name,
                json_extract_string(universe_listing,'$.first_session') AS first_session,
                json_extract_string(universe_listing,'$.last_session') AS last_session FROM jobs
                WHERE status='complete' AND (symbol ILIKE ? OR name ILIKE ?)
                AND first_session<=? AND last_session>=? ORDER BY symbol""",
                [f"%{search}%", f"%{search}%", end, min(start, scope[1])],
            ).df()
        return {"total": len(rows), "items": rows.iloc[offset : offset + limit].to_dict("records")}


def _cutoff(day: str | None) -> str:
    now = datetime.now(CHINA)
    value = date.fromisoformat(day) if day is not None else now.date()
    if value > now.date():
        raise ValueError("as_of 不得晚于上海当地今天。")
    if value == now.date() and now.time() < time(15):
        return (value - timedelta(days=1)).isoformat()
    return value.isoformat()
