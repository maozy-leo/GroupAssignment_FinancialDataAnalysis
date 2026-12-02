"""Reconstruct historical gap observations from dated share-capital disclosures and raw prices."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from .source import fetch_report
from .store import EquityStore


REPORT = "RPT_F10_EH_EQUITY"
FIELDS = [
    "SECUCODE",
    "END_DATE",
    "NOTICE_DATE",
    "INFO_CODE",
    "TOTAL_SHARES",
    "LISTED_A_SHARES",
]


def share_intervals(rows: list[dict], listings: pd.DataFrame) -> list[dict]:
    """Limit each disclosed share count to an eligible, effective and already public interval.

    Args:
        rows: Complete upstream disclosure histories for a batch of retired equities.
        listings: Indexed by symbol with inclusive first_session and last_session ISO dates.

    Returns:
        Inclusive date intervals, source disclosures, and observed share counts. Conflicting values,
        unpublished changes, and dates outside the stock's historical listing remain unavailable.
    """
    if not rows:
        return []
    frame = pd.DataFrame(rows, columns=FIELDS).drop_duplicates()
    if not frame.SECUCODE.isin(listings.index).all() or frame.END_DATE.isna().any():
        raise ValueError("股本公告返回股票或生效日期不合法。")
    for key in ["END_DATE", "NOTICE_DATE"]:
        frame[key] = pd.to_datetime(frame[key], errors="raise").dt.date
    for key in ["TOTAL_SHARES", "LISTED_A_SHARES"]:
        field = pd.to_numeric(frame[key], errors="raise")
        if (field.dropna() % 1 != 0).any() or (field.dropna() < 0).any():
            raise ValueError(f"股本变动记录出现非整数或负股数：{key}。")
        frame[key] = field

    intervals = []
    for symbol, changes in frame.groupby("SECUCODE"):
        listing = listings.loc[symbol]
        first = date.fromisoformat(listing.first_session)
        last = date.fromisoformat(listing.last_session)
        effective_dates = sorted(changes.END_DATE.unique())
        for index, (effective, updates) in enumerate(
            changes.groupby("END_DATE", sort=True)
        ):
            last_effective = (
                min(last, effective_dates[index + 1] - timedelta(days=1))
                if index + 1 < len(effective_dates)
                else last
            )
            updates = updates.dropna(subset=["NOTICE_DATE"])
            notice_dates = sorted(updates.NOTICE_DATE.unique())
            for position, (notice, records) in enumerate(
                updates.groupby("NOTICE_DATE", sort=True)
            ):
                # No announcement time is available. A disclosure only becomes usable on a later date.
                valid_from = max(first, effective, notice + timedelta(days=1))
                valid_to = (
                    min(last_effective, notice_dates[position + 1])
                    if position + 1 < len(notice_dates)
                    else last_effective
                )
                if valid_from > valid_to:
                    continue
                values = {}
                for source, target in [
                    ("TOTAL_SHARES", "total_shares"),
                    ("LISTED_A_SHARES", "circulating_a_shares"),
                ]:
                    observed = records[source]
                    values[target] = (
                        int(observed.iat[0])
                        if observed.notna().all() and observed.nunique() == 1
                        else None
                    )
                if all(value is None for value in values.values()):
                    continue
                documents = sorted(records.INFO_CODE.dropna().astype(str).unique())
                intervals.append(
                    {
                        "symbol": symbol,
                        "valid_from": valid_from,
                        "valid_to": valid_to,
                        "effective_date": effective,
                        "notice_date": notice,
                        "source_document": ",".join(documents) or None,
                        **values,
                    }
                )
    return intervals


def fetch_disclosures(store: EquityStore) -> dict:
    """Index source disclosures for locally verified retired stocks, resuming completed batches.

    Args:
        store: Workspace owning the verified historical listing manifest and capital store.

    Returns:
        Requested, covered and missing historical stocks and number of usable disclosure intervals.
    """
    if not store.hub.history:
        raise ValueError("本地未初始化历史股票上市清单。")
    with store.hub.history._connection() as db:
        listings = (
            db.execute("""SELECT symbol,universe_listing->>'$.first_session' AS first_session,
            universe_listing->>'$.last_session' AS last_session FROM jobs
            WHERE json_extract_string(universe_listing,'$.delist_date') IS NOT NULL
            AND json_extract_string(universe_listing,'$.delist_date')<>'' ORDER BY symbol""")
            .df()
            .set_index("symbol")
        )
    with store.connect() as db:
        known = set(
            db.execute("SELECT symbol FROM disclosure_checks WHERE intervals>0")
            .df()
            .symbol
        )
    pending = sorted(set(listings.index) - known)
    for index in range(0, len(pending), 30):
        batch = pending[index : index + 30]
        codes = ",".join(f'"{symbol}"' for symbol in batch)
        records = fetch_report(
            REPORT,
            FIELDS,
            f"(SECUCODE in ({codes}))",
            ["SECUCODE", "END_DATE", "NOTICE_DATE"],
        )
        intervals = share_intervals(records, listings.loc[batch])
        counts = pd.Series([item["symbol"] for item in intervals]).value_counts()
        receipts = pd.DataFrame(
            {
                "symbol": batch,
                "intervals": [int(counts.get(symbol, 0)) for symbol in batch],
            }
        )
        with store.connect(write=True) as db:
            db.begin()
            db.execute(
                "DELETE FROM disclosure_intervals WHERE symbol IN (SELECT unnest(?))",
                [batch],
            )
            if intervals:
                db.register("observed_intervals", pd.DataFrame(intervals))
                db.execute(
                    "INSERT INTO disclosure_intervals BY NAME SELECT * FROM observed_intervals"
                )
            db.register("new_checks", receipts)
            db.execute(
                "INSERT OR REPLACE INTO disclosure_checks SELECT symbol,intervals,now() FROM new_checks"
            )
            db.commit()
    with store.connect() as db:
        covered, intervals = db.execute(
            "SELECT count(*) FILTER(WHERE intervals>0),coalesce(sum(intervals),0) FROM disclosure_checks"
        ).fetchone()
    return {
        "eligible_retired_stocks": len(listings),
        "covered_stocks": covered,
        "missing": len(listings) - covered,
        "intervals": intervals,
    }
