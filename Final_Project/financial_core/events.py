"""Descriptive ST event returns, reconstructed from the local market database."""

from __future__ import annotations

import pandas as pd

from .data import date_range, market_connection


# A status change during suspension is observable for trading on the resumption
# date. Seed each symbol with its last actual trade before the requested range.
EVENT_OBSERVATIONS = """
    WITH history AS (
        SELECT symbol, max(date) AS date, arg_max(adj_close, date) AS adj_close,
               arg_max(is_st, date) AS is_st, true AS tradable
        FROM prices WHERE date < $start AND tradable
        GROUP BY symbol
        UNION ALL
        SELECT symbol, date, adj_close, is_st, tradable FROM prices
        WHERE date BETWEEN $start AND $end
    ), prior AS (
        SELECT *,
               last_value(IF(tradable, adj_close, NULL) IGNORE NULLS) OVER w AS prev_close,
               last_value(IF(tradable, is_st, NULL) IGNORE NULLS) OVER w AS prev_st
        FROM history
        WINDOW w AS (PARTITION BY symbol ORDER BY date
                     ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
    ), daily AS (
        SELECT date, symbol, industry,
               CASE WHEN NOT tradable THEN 0.0
                    WHEN prev_close > 0 AND adj_close > 0
                         AND isfinite(prev_close) AND isfinite(adj_close)
                    THEN adj_close / prev_close - 1 END AS stock_return,
               tradable AND NOT is_st AS eligible_peer,
               tradable AND is_st = $enter AND prev_st <> is_st AS is_event
        FROM prior LEFT JOIN fundamentals USING (date, symbol)
        WHERE date BETWEEN $start AND $end
    ), sessions AS (
        SELECT date, row_number() OVER (ORDER BY date) AS session_id
        FROM (SELECT DISTINCT date FROM daily)
    ), events AS (
        SELECT symbol, date AS event_date, industry, session_id
        FROM daily JOIN sessions USING (date) WHERE is_event
    ), peers AS (
        SELECT date, industry, count(stock_return) AS members,
               sum(stock_return) AS total
        FROM daily WHERE eligible_peer AND industry IS NOT NULL
        GROUP BY date, industry
    )
    SELECT e.event_date, e.symbol, e.industry, s.date,
           s.session_id - e.session_id AS relative_day, d.stock_return,
           p.members - IF(d.eligible_peer AND d.industry = e.industry, 1, 0) AS peer_count,
           p.total - IF(d.eligible_peer AND d.industry = e.industry, d.stock_return, 0)
               AS peer_sum
    FROM events e
    JOIN sessions s ON s.session_id BETWEEN e.session_id AND e.session_id + $window
    LEFT JOIN daily d ON d.symbol = e.symbol AND d.date = s.date
    LEFT JOIN peers p ON p.date = s.date AND p.industry = e.industry
    ORDER BY e.event_date, e.symbol, s.date
"""

EVENT_KEYS = ["event_date", "symbol"]


def _summarize(observations: pd.DataFrame, window: int) -> dict[str, pd.DataFrame]:
    """Build arithmetic CAR paths using the same complete events at each step.

    Args:
        observations: One row per event and available market session, including
            self-excluded peer counts and sums of daily simple returns.
        window: Requested last relative session, inclusive.

    Returns:
        Numeric metrics, event-level CAR, mean relative-day path, daily evidence
        and the eligible/excluded status of every candidate event.
    """
    if observations.empty:
        raise ValueError("所选日期内没有符合方向的可交易 ST 状态切换事件。")

    observations["peer_return"] = observations.pop("peer_sum").div(
        observations["peer_count"].where(observations["peer_count"] > 0)
    )
    observations["ar"] = observations["stock_return"] - observations["peer_return"]
    candidates = observations.groupby(EVENT_KEYS, as_index=False).agg(
        industry=("industry", "first"),
        observed_days=("date", "size"),
        valid_days=("ar", "count"),
    )
    candidates["included"] = candidates["valid_days"].eq(window + 1)
    accepted = candidates.loc[candidates["included"], EVENT_KEYS]
    if accepted.empty:
        raise ValueError(
            f"共 {len(candidates)} 个候选事件，无完整 [0, +{window}] 窗口。"
            "请检查交易日覆盖、行业及同行业非 ST 对照，或缩短 window。"
        )

    observations = observations.merge(accepted, on=EVENT_KEYS, validate="many_to_one")
    observations["car"] = observations.groupby(EVENT_KEYS)["ar"].cumsum()
    events = observations.groupby(EVENT_KEYS, as_index=False).agg(
        industry=("industry", "first"),
        last_date=("date", "last"),
        event_day_ar=("ar", "first"),
        car=("car", "last"),
        min_peers=("peer_count", "min"),
    )
    curve = observations.groupby("relative_day", as_index=False).agg(
        mean_ar=("ar", "mean"),
        mean_car=("car", "mean"),
        n_events=("symbol", "size"),
    )
    metrics = {
        "n_events": len(events),
        "n_candidates": len(candidates),
        "n_symbols": events["symbol"].nunique(),
        "mean_car": events["car"].mean(),
        "median_car": events["car"].median(),
        "event_day_ar": events["event_day_ar"].mean(),
        "window": window,
    }
    return {
        "metrics": pd.DataFrame([metrics]),
        "events": events,
        "curve": curve,
        "observations": observations,
        "candidates": candidates,
    }


def study_st(
    start: str,
    end: str,
    direction: str = "enter",
    window: int = 20,
) -> dict[str, pd.DataFrame]:
    """Describe ST transitions relative to a daily non-ST industry benchmark.

    Args:
        start: Earliest eligible event date (YYYY-MM-DD).
        end: Last observation allowed in any event path (YYYY-MM-DD).
        direction: 'enter' for newly ST, 'exit' for removal of ST status.
        window: Last relative trading day from 0 through 60, inclusive.

    Returns:
        Tables for summary metrics, events, daily curve, supporting observations
        and candidate coverage. All returns are decimal fractions.

    Notes:
        At each market session use tradable non-ST peers in the event's original
        industry, excluding the stock itself. A recorded suspension contributes
        zero stock return. Delisting, short follow-up and missing controls can
        exclude events. This descriptive comparison does not identify causality.
    """
    first, last = date_range(start, end)
    if direction not in ("enter", "exit"):
        raise ValueError(f"direction 应为 enter 或 exit，实际为 {direction!r}")
    if isinstance(window, bool) or not isinstance(window, int) or not 0 <= window <= 60:
        raise ValueError(f"window 应为 0 至 60 的交易日整数，实际为 {window!r}")

    with market_connection() as connection:
        observations = connection.execute(
            EVENT_OBSERVATIONS,
            {
                "start": first,
                "end": last,
                "enter": direction == "enter",
                "window": window,
            },
        ).df()
    return _summarize(observations, window)
