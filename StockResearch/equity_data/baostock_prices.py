"""Request only missing raw closes for disclosed share counts through the shared BaoStock session."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import socket
from time import monotonic, sleep

import baostock as bs
import pandas as pd

from ..feeds.baostock_feed import _login, _query_rows
from ..feeds.provider_session import provider_session_lock
from ..storage.warehouse_backfill import _current_stop
from .gap_prices import available_closes
from .store import EquityStore


@dataclass(frozen=True)
class MissingWindow:
    symbol: str
    days: tuple[str, ...]


def missing_windows(store: EquityStore, start: str, end: str) -> list[MissingWindow]:
    """Plan only missing stock-dates, splitting whenever a known exchange session intervenes.

    Args:
        store: Local stock capital workspace.
        start: Inclusive first session bound.
        end: Inclusive last session bound.

    Returns:
        Ordered disjoint source queries whose entire exchange-day range actually needs prices.
    """
    calendar = {day: index for index, day in enumerate(store.hub.sessions(start, end))}
    with store.connect() as db:
        candidates = db.execute(
            """SELECT i.symbol,d.date FROM disclosure_intervals i JOIN days d
            ON d.date BETWEEN i.valid_from AND i.valid_to ANTI JOIN capital c ON c.symbol=i.symbol AND c.date=d.date
            WHERE d.date BETWEEN ? AND ? AND i.total_shares IS NOT NULL AND i.circulating_a_shares IS NOT NULL""",
            [start, end],
        ).df()
        examined = {
            (r[0], r[1], r[2])
            for r in db.execute(
                "SELECT symbol,start_date::VARCHAR,end_date::VARCHAR FROM baostock_price_checks"
            ).fetchall()
        }
    if candidates.empty:
        return []
    prices = available_closes(
        store,
        start,
        end,
        sorted(candidates.symbol.unique()),
    )
    gaps = candidates.merge(
        prices[["symbol", "date"]],
        on=["symbol", "date"],
        how="left",
        indicator=True,
    )
    gaps = gaps.loc[gaps._merge.eq("left_only")].sort_values(["symbol", "date"])
    plans = []
    for symbol, stock in gaps.groupby("symbol"):
        dates = stock.date.dt.strftime("%Y-%m-%d")
        groups = dates.map(calendar).diff().ne(1).cumsum()
        for _, chunk in dates.groupby(groups):
            days = tuple(chunk)
            if (symbol, days[0], days[-1]) not in examined:
                plans.append(MissingWindow(symbol, days))
    return plans


def fetch_window(window: MissingWindow) -> pd.DataFrame:
    """Read genuine dated unadjusted BaoStock closes for one contiguous missing window."""
    code = window.symbol[-2:].lower() + "." + window.symbol[:6]
    raw = _query_rows(
        bs.query_history_k_data_plus,
        code,
        "date,code,close,adjustflag",
        start_date=window.days[0],
        end_date=window.days[-1],
        frequency="d",
        adjustflag="3",
    )
    if (
        not raw.code.eq(code).all()
        or not raw.adjustflag.eq("3").all()
        or raw.date.duplicated().any()
    ):
        raise ValueError("BaoStock 补价代码、复权标记或日期唯一性不符合要求。")
    if not raw.date.isin(window.days).all():
        raise ValueError("BaoStock 补价返回了请求窗口外的日期。")
    raw["close"] = pd.to_numeric(raw.close.replace("", None), errors="raise")
    if raw.close.dropna().le(0).any():
        raise ValueError("BaoStock 返回非正收盘价。")
    return raw.assign(symbol=window.symbol).dropna(subset=["close"])[
        ["date", "symbol", "close"]
    ]


def _remaining(store: EquityStore, window: MissingWindow) -> list[MissingWindow]:
    """Split after any price the concurrent warehouse has since acquired; never request it again."""
    available = available_closes(
        store,
        window.days[0],
        window.days[-1],
        [window.symbol],
    )
    known = set(available.date.dt.strftime("%Y-%m-%d"))
    remaining = []
    segment = []
    for day in window.days:
        if day in known:
            if segment:
                remaining.append(MissingWindow(window.symbol, tuple(segment)))
                segment = []
        else:
            segment.append(day)
    if segment:
        remaining.append(MissingWindow(window.symbol, tuple(segment)))
    return remaining


def _save_window(
    store: EquityStore, window: MissingWindow, frame: pd.DataFrame
) -> None:
    """Commit one terminal provider response and its actually observed closes together."""
    with store.connect(write=True) as db:
        db.begin()
        if len(frame):
            db.register("observed", frame)
            db.execute(
                "INSERT OR IGNORE INTO baostock_gap_prices BY NAME SELECT * FROM observed"
            )
        db.execute(
            "INSERT OR REPLACE INTO baostock_price_checks VALUES(?,?,?,?,?,now())",
            [
                window.symbol,
                window.days[0],
                window.days[-1],
                len(window.days),
                len(frame),
            ],
        )
        db.commit()


def fill_baostock_prices(
    store: EquityStore,
    start: str,
    end: str,
    *,
    lease_seconds: float = 5,
) -> dict:
    """Fetch missing valuations' closes in bounded shared sessions, releasing the provider slot regularly.

    Args:
        store: Local warehouse with verified historical listings.
        start: Inclusive first date.
        end: Inclusive last date.
        lease_seconds: Target SDK session slice in seconds, 2–30. An in-flight request finishes normally.

    Returns:
        Number of requested stock-days, windows and published actual closes for this invocation.
    """
    if not 2 <= lease_seconds <= 30:
        raise ValueError("lease_seconds 应在 2 到 30 秒之间。")
    plan = sorted(
        missing_windows(store, start, end),
        key=lambda window: len(window.days),
        reverse=True,
    )
    queue = deque(plan)
    required = sum(len(window.days) for window in plan)
    print(
        f"需核实 {len(plan)} 个窗口、{required} 个股票日，每次共享租约目标 {lease_seconds:g} 秒。",
        flush=True,
    )
    received = 0
    requested = 0
    old_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(25)
    try:
        while queue:
            with provider_session_lock():
                history = store.hub.history
                if history:
                    stop = _current_stop(history, history.status())
                    if stop:
                        raise ValueError(f"已有 BaoStock 停止标记：{stop['message']}")
                _login()
                try:
                    until = monotonic() + lease_seconds
                    while queue and monotonic() < until:
                        still_needed = _remaining(store, queue.popleft())
                        if not still_needed:
                            continue
                        window, *later = still_needed
                        queue.extendleft(reversed(later))
                        frame = fetch_window(window)
                        _save_window(store, window, frame)
                        requested += len(window.days)
                        received += len(frame)
                finally:
                    bs.logout()
            print(
                f"已验证 {received:,} 个真实收盘，剩余 {len(queue)} 个窗口。",
                flush=True,
            )
            sleep(0.25)
    finally:
        socket.setdefaulttimeout(old_timeout)
    return {
        "planned_windows": len(plan),
        "requested_stock_days": requested,
        "observed": received,
    }
