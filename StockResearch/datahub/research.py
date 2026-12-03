"""Immutable research exports combining the historical archive with verified daily closes."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pandas as pd

from ..market import StockMarket, _normalized_symbols, _requested_range
from ..warehouse import FACTOR_KEYS
from .errors import LocalCoverageError

if TYPE_CHECKING:
    from .hub import DataHub


def publish(
    hub: DataHub,
    market: StockMarket,
    symbols: list[str],
    start: str,
    end: str,
) -> str:
    """Create an immutable price and warmed factor export with complete security-day keys.

    Args:
        hub: Shared access to the frozen history and local daily observations.
        market: Destination or source of immutable Quant Lab price snapshots.
        symbols: Selected A-share identifiers; None requests the available universe.
        start: Inclusive first date in YYYY-MM-DD format.
        end: Inclusive last date in YYYY-MM-DD format.

    Returns:
        Content-addressed snapshot ID backed by validated price and factor observations.
    """
    codes = _normalized_symbols(symbols)
    first, last = _requested_range(start, end)
    if hub.history and hub.history.covers(codes, first, last):
        return hub.history.publish_subset(
            market,
            codes,
            first,
            last,
        )
    scope = hub._scope()
    with hub.side.connection() as db:
        increments = dict(
            db.execute(
                "SELECT date::VARCHAR,digest FROM daily WHERE date BETWEEN ? AND ?", [first, last]
            ).fetchall()
        )
        members = db.execute(
            """SELECT date::VARCHAR AS day,symbol,name FROM members WHERE date BETWEEN ? AND ?
            AND symbol IN (SELECT unnest(?)) ORDER BY day,symbol""",
            [first, last, codes],
        ).df()
    if not hub.covers_calendar(first, last):
        raise LocalCoverageError("研究区间超出已经核实的交易日历。")
    sessions = hub.sessions(first, last)
    if not sessions or any(
        d not in increments for d in sessions if not scope or d > scope[1] or d < scope[0]
    ):
        raise LocalCoverageError("研究区间尚有未发布的全市场交易日。")
    specs = {}
    partitions = {}
    with hub.side.connection() as db:
        if db.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name='listing_reference'"
        ).fetchone()[0]:
            refs = db.execute(
                "SELECT symbol,name,ipo_date::VARCHAR FROM listing_reference WHERE symbol IN (SELECT unnest(?))",
                [codes],
            ).fetchall()
            specs = {code: {"name": name, "ipo_date": ipo} for code, name, ipo in refs}

    if hub.history:
        with hub.history._connection() as db:
            for code, entry, digest in db.execute(
                "SELECT symbol,universe_listing,source_sha256 FROM jobs WHERE symbol IN (SELECT unnest(?))",
                [codes],
            ).fetchall():
                if entry:
                    specs[code] = json.loads(entry)
                if digest:
                    partitions[code] = digest
    bars = hub.bars(codes, first, last)
    bars["date"] = pd.to_datetime(bars.date).dt.strftime("%Y-%m-%d")
    by_day = set(zip(members.day, members.symbol))
    names = dict(zip(members.symbol, members.name))
    listings = []
    for code in codes:
        spec = specs.get(code, {})
        dates = [
            d
            for d in sessions
            if (
                (d, code) in by_day
                if d in increments
                else spec.get("first_session", "9999") <= d <= spec.get("last_session", "")
            )
        ]
        actual = bars.loc[bars.symbol.eq(code), "date"].tolist()
        if not dates or (set(actual).issubset(dates) and len(actual) < len(dates)):
            raise LocalCoverageError(
                f"{code} 本地尚未覆盖所需交易日，应有 {len(dates)} 行，实得 {len(actual)} 行。"
            )
        if actual != dates:
            raise ValueError(f"{code} 在研究区间应有 {len(dates)} 个交易日，实得 {len(actual)}。")
        ipo = spec.get("ipo_date") or dates[0]
        if dates[0] > sessions[0]:
            ipo = max(dates[0], ipo)
        delist = spec.get("delist_date") or ""
        if dates[-1] < sessions[-1]:
            delist = sessions[sessions.index(dates[-1]) + 1]
        listings.append(
            {
                "symbol": code,
                "name": names.get(code) or spec.get("name", code),
                "ipo_date": ipo,
                "delist_date": delist,
                "listing_status": "0" if delist else "1",
            }
        )
    values = hub.factors(codes, first, last)
    observed = bars.assign(date=pd.to_datetime(bars.date)).set_index(["date", "symbol"]).index
    value_ids = values.set_index(["date", "symbol"]).index
    if len(values) != len(bars) or list(value_ids) != list(observed):
        raise ValueError("研究因子与行情股票日未完全匹配。")
    snapshot = market._publish(
        {
            "warehouse_reference": hub.directory.resolve() == market.database.parent,
            "bars": bars.to_dict("records"),
            "sessions": sessions,
            "listings": listings,
            "sdk_version": "BaoStock/DailyUpdates + Quant Lab DataHub/1",
        },
        codes,
        first,
        last,
    )
    lineage = {
        "history_start": scope[0] if scope else first,
        "history_end": last,
        "stock_partitions": partitions,
        "daily_cross_sections": increments,
        "adjustment_basis": "frozen qfq extended using event-day native preclose; new histories anchored at first close",
        "listing_basis": "BaoStock stock basic and dated query_all_stock membership",
    }
    fields = ", ".join(f'"{key}" DOUBLE' for key in FACTOR_KEYS)
    with hub.side.connection(write=True) as db:
        db.begin()
        db.execute(
            f"CREATE TABLE IF NOT EXISTS export_factors(snapshot_id VARCHAR,date DATE,symbol VARCHAR,{fields})"
        )
        if not db.execute("SELECT 1 FROM exports WHERE snapshot_id=?", [snapshot]).fetchone():
            db.execute(
                "INSERT INTO exports VALUES(?,?)",
                [snapshot, json.dumps(lineage, ensure_ascii=False)],
            )
            db.register("source_values", values)
            db.execute(
                "INSERT INTO export_factors BY NAME SELECT ? AS snapshot_id,* FROM source_values",
                [snapshot],
            )
        db.commit()
    return snapshot


def read_export(
    hub: DataHub,
    snapshot_id: str,
    keys: list[str],
    manifest: dict,
) -> tuple[pd.DataFrame, dict] | None:
    """Return the immutable research factor rows tied to a locally published price snapshot.

    Args:
        hub: Shared access to the frozen history and local daily observations.
        snapshot_id: Content-addressed identifier of the research price version.
        keys: Ordered factor keys selected from the registered catalog.
        manifest: Metadata for the exact immutable price version.

    Returns:
        DataFrame indexed by (date,symbol) and lineage, or None for an unknown export.
    """
    if not keys or len(set(keys)) != len(keys) or not set(keys) <= set(FACTOR_KEYS):
        raise ValueError("请求的因子不存在或重复。")
    if snapshot_id != manifest["snapshot_id"]:
        raise ValueError("行情版本与因子导出清单不一致。")
    with hub.side.connection() as db:
        item = db.execute(
            "SELECT lineage FROM exports WHERE snapshot_id=?", [snapshot_id]
        ).fetchone()
        if item:
            cols = ",".join(f'"{key}"' for key in keys)
            frame = db.execute(
                f"SELECT date,symbol,{cols} FROM export_factors WHERE snapshot_id=? ORDER BY date,symbol",
                [snapshot_id],
            ).df()
            if len(frame) != manifest["row_count"] or frame.duplicated(["date", "symbol"]).any():
                raise ValueError("已保存的研究因子行数与行情快照不一致。")
            return frame.set_index(["date", "symbol"]), json.loads(item[0])
    return hub.history.read_export_factors(snapshot_id, keys, manifest) if hub.history else None
