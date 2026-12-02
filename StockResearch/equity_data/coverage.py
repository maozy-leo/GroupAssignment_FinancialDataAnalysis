"""Count actually usable share-count and market-cap pairs using verified stock-day keys."""

from __future__ import annotations

from ..datahub.hub import _period
from .store import EquityStore
from .gap_prices import available_closes


def coverage(store: EquityStore, start: str, end: str) -> dict:
    """Reconcile source counts, eligible disclosure rows and actual local closes over an interval.

    Args:
        store: Active equity-capital warehouse with a verified dated stock roster.
        start: Inclusive starting ISO date.
        end: Inclusive ending ISO date.

    Returns:
        Counts measured against the expected stock-days on examined dates. Both share fields and
        both corresponding market values are required to count a fully usable pair.
    """
    _period(start, end)
    with store.connect() as db:
        db.begin()
        sessions, expected = db.execute(
            """SELECT count(*),coalesce(sum(expected),0) FROM days
            WHERE date BETWEEN ? AND ?""",
            [start, end],
        ).fetchone()
        rows, shares, caps = db.execute(
            """SELECT count(*),
            count(*) FILTER(WHERE total_shares IS NOT NULL AND circulating_a_shares IS NOT NULL),
            count(*) FILTER(WHERE total_market_cap IS NOT NULL AND circulating_a_market_cap IS NOT NULL)
            FROM capital WHERE date BETWEEN ? AND ?""",
            [start, end],
        ).fetchone()
        supplement = db.execute(
            """SELECT i.symbol,d.date,i.total_shares IS NOT NULL
            AND i.circulating_a_shares IS NOT NULL AS has_both_shares
            FROM disclosure_intervals i JOIN days d ON d.date BETWEEN i.valid_from AND i.valid_to
            ANTI JOIN capital c ON d.date=c.date AND i.symbol=c.symbol
            WHERE d.date BETWEEN ? AND ?""",
            [start, end],
        ).df()
        db.commit()
    if supplement.duplicated(["date", "symbol"]).any():
        raise ValueError("股本补充区间重叠，无法统计唯一股票日。")
    paired = supplement.loc[supplement.has_both_shares]
    with_price = 0
    baostock_count = 0
    tencent_count = 0
    overlapping = 0
    differing = 0
    if len(paired):
        prices = available_closes(
            store,
            start,
            end,
            sorted(paired.symbol.unique()),
        )
        matched = paired.merge(prices, on=["date", "symbol"], validate="one_to_one")
        with_price = len(matched)
        baostock_count = int(matched.price_source.eq("BaoStock").sum())
        tencent_count = int(matched.price_source.eq("Tencent").sum())
        both = matched.dropna(subset=["baostock_close", "tencent_close"])
        overlapping = len(both)
        differing = int(
            (both.baostock_close - both.tencent_close).abs().gt(0.005).sum()
        )
    return {
        "start": start,
        "end": end,
        "calendar_sessions": len(store.hub.sessions(start, end)),
        "examined_sessions": sessions,
        "expected_stock_days_on_examined_dates": expected,
        "published_rows": rows,
        "published_missing_rows": expected - rows,
        "published_with_both_shares": shares,
        "published_with_both_caps": caps,
        "disclosure_rows": len(supplement),
        "disclosure_with_both_shares": len(paired),
        "disclosure_with_both_caps": with_price,
        "caps_using_baostock": baostock_count,
        "caps_using_tencent": tencent_count,
        "gap_prices_cross_compared": overlapping,
        "gap_prices_difference_above_half_cent": differing,
        "remaining_both_shares": expected - shares - len(paired),
        "remaining_both_caps": expected - caps - with_price,
    }
