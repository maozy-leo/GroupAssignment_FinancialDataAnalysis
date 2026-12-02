"""Versioned daily caches for technical factors continued past a pinned price history."""

from __future__ import annotations

import fcntl
import hashlib
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..warehouse_factors import LOCAL_KEYS, SOURCE_KEYS, compute_daily_factors

if TYPE_CHECKING:
    from .hub import DataHub


def _sources(hub: DataHub, rows: pd.DataFrame, through: str) -> tuple[dict, dict, str]:
    """Identify stocks with uninterrupted historical input and fingerprint the dated additions."""
    codes = sorted(set(rows.index.get_level_values("symbol")))
    scope = hub._scope()
    base = {}
    if hub.history:
        with hub.history._connection() as db:
            base = dict(
                db.execute(
                    """SELECT symbol,source_sha256 FROM jobs WHERE status='complete'
                  AND symbol IN (SELECT unnest(?))""",
                    [codes],
                ).fetchall()
            )
    with hub.side.connection() as db:
        seals = db.execute(
            "SELECT date::VARCHAR,digest FROM daily WHERE date<=? ORDER BY date", [through]
        ).fetchall()
        has_refs = db.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name='listing_reference'"
        ).fetchone()[0]
        listings = (
            db.execute(
                "SELECT symbol,ipo_date::VARCHAR FROM listing_reference WHERE symbol IN (SELECT unnest(?))",
                [codes],
            ).fetchall()
            if has_refs
            else []
        )
    if not seals:
        return {}, {}, ""
    first_day = seals[0][0]
    frozen_day = scope[1] if scope else first_day
    dates = {day for day, _ in seals}
    required = {d for d in hub.sessions(frozen_day, through) if d > frozen_day}
    if not hub.covers_calendar(frozen_day, through) or not required <= dates:
        # Filling a missing exchange day will produce new signatures and make these histories eligible.
        return {}, {}, ""
    for code, ipo in listings:
        if ipo >= first_day and (not scope or ipo > scope[1]):
            base[code] = "ipo:" + ipo
    signatures = {}
    digest = hashlib.sha256(b"quant-lab-daily-factor-continuation-v1")
    for day, seal in seals:
        digest.update(day.encode())
        digest.update(seal.encode())
        signatures[pd.Timestamp(day)] = digest.hexdigest()
    return base, signatures, scope[0] if scope else first_day


def extend(
    hub: DataHub,
    rows: pd.DataFrame,
    keys: list[str],
    end: str,
) -> pd.DataFrame:
    """Read or compute continuing technical values with one writer per shared cache.

    Args:
        hub: Source of frozen bars, verified daily closes and listing history.
        rows: Target observations indexed by date and symbol.
        keys: Requested technical factors.
        end: Last requested observation date.

    Returns:
        DataFrame of cached or newly computed factors, indexed exactly like rows;
        stocks without sufficient known history remain missing.
    """
    result = pd.DataFrame(np.nan, index=rows.index, columns=keys)
    if rows.empty:
        return result
    histories, vintages, start = _sources(hub, rows, end)
    if not histories:
        return result
    request = rows.reset_index()[["date", "symbol"]]
    request["history_digest"] = request.symbol.map(histories)
    request["daily_digest"] = request.date.map(vintages)
    request = request.dropna()
    if request.empty:
        return result
    columns = ", ".join(f'"{key}" DOUBLE' for key in LOCAL_KEYS)
    with (hub.side.directory / "derived.lock").open("ab") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        with hub.side.connection(write=True) as db:
            db.execute(f"""CREATE TABLE IF NOT EXISTS derived_factors(date DATE,symbol VARCHAR,
                history_digest VARCHAR,daily_digest VARCHAR,{columns},PRIMARY KEY(date,symbol))""")
            db.register("requested_factors", request)
            cached = db.execute(
                "SELECT d.* FROM derived_factors d JOIN requested_factors r USING(date,symbol,history_digest,daily_digest)"
            ).df()
        ids = ["date", "symbol"]
        request = request.set_index(ids)
        if len(cached):
            cached = cached.set_index(ids)
            result.loc[cached.index, keys] = cached[keys]
            request = request.loc[~request.index.isin(cached.index)]
        codes = sorted(set(request.index.get_level_values("symbol")))
        for i in range(0, len(codes), 24):
            batch = codes[i : i + 24]
            bars = hub.bars(batch, start, end)
            for key in SOURCE_KEYS:
                bars[key] = np.nan
            computed = compute_daily_factors(bars).set_index(ids)
            targets = request.loc[request.index.get_level_values("symbol").isin(batch)]
            if not targets.index.isin(computed.index).all():
                raise ValueError("已验证的因子续算股票日缺少行情。")
            values = targets.join(computed[list(LOCAL_KEYS)], how="left")
            with hub.side.connection(write=True) as db:
                db.register("derived_batch", values.reset_index())
                db.execute(
                    "INSERT OR REPLACE INTO derived_factors BY NAME SELECT * FROM derived_batch"
                )
            result.loc[values.index, keys] = values[keys]
    return result
