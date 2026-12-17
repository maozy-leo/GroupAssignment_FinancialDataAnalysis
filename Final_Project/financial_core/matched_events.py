"""Reprice fixed event controls on the market calendar without filling missing quotes."""

from __future__ import annotations

import pandas as pd

from .data import market_connection
from .features import trading_date


MATCH_COLUMNS = {"event_date", "treated_symbol", "symbol", "is_treated", "n_controls_in_set"}
PAIR_KEYS = ["event_date", "treated_symbol"]


# One row per event and market session. An unavailable control invalidates
# the day instead of silently changing the composition of the matched set.
_MATCHED_PATHS = """
    WITH calendar AS (
        SELECT date, row_number() OVER (ORDER BY date) AS session_id
        FROM (SELECT DISTINCT date FROM prices WHERE date <= $end)
    ), daily AS (
        SELECT symbol AS member, date,
               IF(NOT tradable, 0, adj_close / last_value(
                   IF(tradable, adj_close, NULL) IGNORE NULLS
               ) OVER (
                   PARTITION BY symbol ORDER BY date
                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
               ) - 1) AS ret
        FROM prices WHERE date <= $end AND symbol IN (SELECT member FROM members)
    ), grid AS (
        SELECT m.*, d.date, t.relative_day
        FROM members m
        LEFT JOIN calendar e ON m.event_date = e.date
        CROSS JOIN range($first_day, $last_day + 1) t(relative_day)
        LEFT JOIN calendar d ON d.session_id = e.session_id + t.relative_day
    ), returns AS (
        SELECT * FROM grid LEFT JOIN daily USING (member, date)
    )
"""

_DAILY_SPREADS = """
    , paths AS (
        SELECT event_date, symbol, date, relative_day,
               max(ret) FILTER (member = symbol) AS stock_return,
               count(*) - 1 AS peer_count,
               IF(count(ret) = count(*), avg(ret) FILTER (member <> symbol), NULL)
                   AS peer_return
        FROM returns
        GROUP BY event_date, symbol, date, relative_day
    )
    SELECT *, stock_return - peer_return AS ar
    FROM paths ORDER BY event_date, symbol, relative_day
"""


_MEMBER_PANEL = """
    SELECT event_date, symbol, member, date, relative_day, ret AS outcome,
           CAST(member = symbol AS INTEGER) AS treated,
           CAST(relative_day >= 0 AS INTEGER) AS post,
           IF(member = symbol, 1.0, 1.0 / (count(*) OVER (
               PARTITION BY event_date, symbol, relative_day
           ) - 1)) AS weight
    FROM returns
    ORDER BY event_date, symbol, member, relative_day
"""


def _members(matches: pd.DataFrame, end: str) -> pd.DataFrame:
    """Check one fixed control design and map member codes to event keys.

    Args:
        matches: Long treatment and control rows [members, fields].
        end: Inclusive information cutoff in ISO date format.

    Returns:
        Unique members [members, event_date / symbol / member].
    """
    missing = MATCH_COLUMNS.difference(matches)
    if missing or matches.empty or matches[list(MATCH_COLUMNS)].isna().any().any():
        raise ValueError(f"matches 应完整且非空，缺少列 {sorted(missing)}")
    if "event_type" in matches and matches["event_type"].nunique() != 1:
        raise ValueError("matches 每次只能传入一类事件")
    rows = matches[list(MATCH_COLUMNS)].copy()
    rows["event_date"] = pd.to_datetime(rows["event_date"])
    dates = rows["event_date"]
    if dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("event_date 必须是无时区、无时分秒的日期")
    if dates.gt(trading_date(end, "end")).any():
        raise ValueError(f"匹配事件日期不能晚于 end={end}")
    if rows.duplicated([*PAIR_KEYS, "symbol"]).any():
        raise ValueError("同一事件内处理股和对照股不能重复")
    if not rows["is_treated"].eq(rows["symbol"].eq(rows["treated_symbol"])).all():
        raise ValueError("is_treated 标识与 treated_symbol 不一致")
    groups = rows.groupby(PAIR_KEYS)
    if not groups.is_treated.sum().eq(1).all():
        raise ValueError("每个事件必须恰有一只处理股")
    counts = groups.symbol.transform("size") - 1
    if counts.lt(1).any() or not counts.eq(rows["n_controls_in_set"]).all():
        raise ValueError("对照股数量须为正且与 n_controls_in_set 一致")
    return rows[[*PAIR_KEYS, "symbol"]].rename(
        columns={"symbol": "member", "treated_symbol": "symbol"}
    )


def matched_paths(
    matches: pd.DataFrame,
    end: str,
    first_day: int,
    last_day: int,
    *,
    by_member: bool = False,
) -> pd.DataFrame:
    """Read adjusted returns for one design, keeping halts and absent quotes distinct.

    Args:
        matches: One row per event member [members, fields]. The treated stock
            is named treated_symbol and the member is named symbol.
        end: Inclusive cutoff, YYYY-MM-DD. Future observations remain missing.
        first_day: First relative market session to read, at least -60.
        last_day: Last session, at most 60, inclusive.
        by_member: Return individual rows and 1/k weights for fixed-effects DID.

    Returns:
        Daily abnormal returns [events × days, fields] or individual returns
        [members × days, fields]. In both cases symbol denotes the treated stock.
    """
    if type(first_day) is not int or type(last_day) is not int or not -60 <= first_day <= last_day <= 60:
        raise ValueError(f"相对日应为 [-60,60] 内有序整数，收到 {first_day}, {last_day}")
    members = _members(matches, end)
    if len(members) * (last_day - first_day + 1) > 4_000_000:
        raise ValueError("匹配面板超过 400 万成员日，请缩短窗口或减少事件数")
    with market_connection() as connection:
        connection.register("members", members)
        paths = connection.execute(
            _MATCHED_PATHS + (_MEMBER_PANEL if by_member else _DAILY_SPREADS),
            {"first_day": first_day, "last_day": last_day, "end": trading_date(end, "end").date()},
        ).df()
    return paths
