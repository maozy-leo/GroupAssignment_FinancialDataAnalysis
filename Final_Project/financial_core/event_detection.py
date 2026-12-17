"""Identify market events and build strictly lagged matching covariates."""

from dataclasses import dataclass
from typing import Literal, get_args

import duckdb
import numpy as np
import pandas as pd

from .data import date_range, market_connection, validate_data


EventType = Literal[
    "st_enter", "st_exit", "suspend_resume", "limit_up", "limit_down",
    "extreme_move_pos", "extreme_move_neg",
]
ControlPool = Literal["non_st", "still_st", "clean"]
MAX_EVENTS = 5000

# Use the same price-limit approximation for event detection, control exclusion
# and the single-stock report. The daily feed does not contain exchange limits.
_LIMITS = """
    , reference_prices AS (
        SELECT *,
            CASE
                WHEN ends_with(symbol, '.SH') AND left(symbol, 3) IN ('688','689')
                    THEN 0.20
                WHEN ends_with(symbol, '.SZ') AND left(symbol, 3) IN ('300','301','302')
                    AND date >= DATE '2020-08-24' THEN 0.20
                WHEN (ends_with(symbol, '.SH') AND left(symbol, 3) IN ('600','601','603','605'))
                  OR (ends_with(symbol, '.SZ')
                      AND left(symbol, 3) IN ('000','001','002','003','300','301','302'))
                    THEN IF(is_st, 0.05, 0.10)
            END AS limit_pct,
            IF(adj_factor > 0 AND prev_factor > 0 AND prev_close > 0,
               prev_close * prev_factor / adj_factor, NULL) AS prev_close_adj
        FROM history
    ), levels AS (
        SELECT *, round(prev_close_adj * (1 + limit_pct), 2) AS limit_up,
                  round(prev_close_adj * (1 - limit_pct), 2) AS limit_down
        FROM reference_prices
    ), flags AS (
        SELECT *,
            coalesce(tradable AND abs(close - limit_up) <= 0.005, false) AS at_limit_up,
            coalesce(tradable AND abs(close - limit_down) <= 0.005, false) AS at_limit_down,
            coalesce(tradable AND abs(high - low) <= 1e-6 AND
                    (abs(high - limit_up) <= 0.005 OR abs(high - limit_down) <= 0.005),
                    false) AS one_price_limit
        FROM levels
    )
"""

_HISTORY = """
    WITH history AS (
        SELECT symbol, date, tradable, is_st, high, low, close, adj_factor,
               lag(close) OVER w AS prev_close,
               lag(adj_factor) OVER w AS prev_factor,
               adj_close / nullif(lag(adj_close) OVER w, 0) - 1 AS daily_return,
               row_number() OVER w - 1 AS n_pre,
               count(*) OVER (PARTITION BY symbol) - row_number() OVER w AS n_post
        FROM prices WHERE date <= $end
        WINDOW w AS (PARTITION BY symbol ORDER BY date)
    )
"""

_TRANSITIONS = """
    WITH daily AS (
        SELECT symbol, date, tradable, is_st,
               lag(is_st) OVER w AS prev_st,
               lead(date) OVER w AS next_date,
               row_number() OVER w - 1 AS n_pre,
               count(*) OVER (PARTITION BY symbol) - row_number() OVER w AS n_post
        FROM prices WHERE date <= $end
        WINDOW w AS (PARTITION BY symbol ORDER BY date)
    ), flags AS (
        SELECT *, n_pre - lag(n_pre) OVER w - 1 AS suspend_len,
               lag(next_date) OVER w AS first_halt
        FROM daily WHERE tradable
        WINDOW w AS (PARTITION BY symbol ORDER BY date)
    )
"""

_OFF_LIMIT = "NOT (at_limit_up OR at_limit_down OR one_price_limit)"
_FILTERS = {
    "st_enter": "is_st AND NOT prev_st",
    "st_exit": "NOT is_st AND prev_st",
    "suspend_resume": "suspend_len >= 5 AND is_st = prev_st",
    "limit_up": "at_limit_up",
    "limit_down": "at_limit_down",
    "extreme_move_pos": f"daily_return >= 0.15 AND {_OFF_LIMIT}",
    "extreme_move_neg": f"daily_return <= -0.15 AND {_OFF_LIMIT}",
}


def price_limits(prices: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Estimate historical price limits on a supplied daily slice.

    Args:
        prices: [stock sessions, fields] including one prior date for warmup,
            unadjusted high/low/close, adj_factor, adj_close, tradable and is_st.
        start: First reporting day in YYYY-MM-DD format.
        end: Last allowed observation in YYYY-MM-DD format.

    Returns:
        Estimated bounds in yuan and flags [stock sessions, fields].
        Unknown boards and missing references have null bounds.
    """
    first, last = date_range(start, end)
    validate_data(prices)
    missing = {"high", "low", "close", "adj_factor", "is_st"}.difference(prices)
    if missing:
        raise ValueError(f"price_limits 缺少原始日行情字段 {sorted(missing)}")
    query = _HISTORY + _LIMITS + """
        SELECT date, symbol, is_st, tradable, close, prev_close_adj, limit_pct,
               limit_up, limit_down, at_limit_up, at_limit_down, one_price_limit
        FROM flags WHERE date >= $start ORDER BY date, symbol
    """
    with duckdb.connect() as connection:
        connection.register("prices", prices.assign(date=pd.to_datetime(prices["date"])))
        return connection.execute(query, {"start": first, "end": last}).df()


@dataclass(frozen=True)
class Detection:
    """Selection rules for a single family of daily events."""

    event_type: EventType
    min_pre: int = 250
    min_post: int = 60
    max_events: int = MAX_EVENTS
    seed: int = 20261217


    def __post_init__(self) -> None:
        if self.event_type not in get_args(EventType):
            raise ValueError(f"未知事件类型 event_type={self.event_type!r}")
        for name in ("min_pre", "min_post", "seed", "max_events"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} 应为非负整数，收到 {value!r}")
        if not 1 <= self.max_events <= MAX_EVENTS:
            raise ValueError(f"max_events 应为 1 至 {MAX_EVENTS}，收到 {self.max_events}")


def _space_limits(events: pd.DataFrame) -> pd.DataFrame:
    """Keep a limit event at least 20 stock observations after the last kept one."""
    retained: list[int] = []
    observations = events["n_pre"].to_numpy()
    for positions in events.groupby("symbol", sort=False).indices.values():
        last = -20
        for index, position in zip(positions, observations[positions]):
            if position >= last + 20:
                retained.append(index)
                last = position
    return events.iloc[sorted(retained)]


def detect_events(start: str, end: str, rules: Detection) -> dict[str, pd.DataFrame]:
    """Detect events, restrict follow-up and sample deterministically by seed.

    Args:
        start: First eligible event day in YYYY-MM-DD format. Prior history
            remains available for warmup and limit-event spacing.
        end: Last local observation allowed, including required follow-up.
        rules: Event family, counts of required stock rows and sampling limits.

    Returns:
        Metrics [1, counts] and events [sampled events, fields] with a stable
        identifier, event date, exclusive feature cutoff and coverage.
    """
    first, last = date_range(start, end)
    kind = rules.event_type
    transition = kind in {"st_enter", "st_exit", "suspend_resume"}
    source = _TRANSITIONS if transition else _HISTORY + _LIMITS
    details = "suspend_len" if transition else "daily_return, limit_pct, one_price_limit"
    cutoff = "first_halt" if kind == "suspend_resume" else "date"
    query = source + f"""
        SELECT symbol, date AS event_date, {cutoff} AS feature_date,
               n_pre, n_post, {details}
        FROM flags WHERE tradable AND {_FILTERS[kind]}
        ORDER BY event_date, symbol
    """
    with market_connection() as connection:
        rows = connection.execute(query, {"end": last}).df()

    # Spacing precedes all sample restrictions so changing start does not
    # reinterpret a continuing sequence of consecutive limit observations.
    if kind in {"limit_up", "limit_down"}:
        rows = _space_limits(rows)
    eligible = rows.loc[
        rows.event_date.ge(pd.Timestamp(first))
        & rows.n_pre.ge(rules.min_pre)
        & rows.n_post.ge(rules.min_post)
    ].reset_index(drop=True)
    count = len(eligible)
    if not count:
        raise ValueError(
            f"{start} 至 {end} 没有满足条件的 {kind} 事件，"
            f"请检查 min_pre={rules.min_pre}、min_post={rules.min_post} 与区间"
        )

    if count > rules.max_events:
        rng = np.random.default_rng(rules.seed)
        keep = np.sort(rng.choice(count, size=rules.max_events, replace=False))
        eligible = eligible.iloc[keep].reset_index(drop=True)
    eligible["event_type"] = kind
    stamp = eligible.event_date.dt.strftime("%Y%m%d")
    eligible["event_id"] = kind + ":" + stamp + ":" + eligible.symbol
    eligible["as_of"] = pd.Timestamp(last)
    metrics = {
        "event_type": kind,
        "n_eligible": count,
        "n_events": len(eligible),
        "n_symbols": eligible.symbol.nunique(),
        "sampled": count > len(eligible),
    }
    return {"events": eligible, "metrics": pd.DataFrame([metrics])}


# Restrict the working set to same-day industry candidates before windowing.
# The treated row is always kept, even when there are no controls or the
# membership classification is unavailable. No unknown industries are pooled.
_MEMBERS = """
    WITH tagged AS (
        SELECT e.*, f.industry, f.total_market_cap IS NOT NULL AS has_event_market_cap
        FROM input_events e
        LEFT JOIN fundamentals f ON f.date = e.event_date AND f.symbol = e.symbol
    ), members AS (
        SELECT event_id, event_type, event_date, industry, symbol AS treated_symbol,
               symbol, 1 AS is_treated, feature_date, as_of, has_event_market_cap
        FROM tagged
        UNION ALL
        SELECT e.event_id, e.event_type, e.event_date, e.industry, e.symbol,
               f.symbol, 0, e.event_date, e.as_of, e.has_event_market_cap
        FROM tagged e
        JOIN fundamentals f ON e.event_date = f.date AND e.industry = f.industry
        WHERE f.symbol <> e.symbol
    ), history AS (
        SELECT p.symbol, p.date, p.tradable, p.is_st, p.high, p.low, p.close, p.adj_factor,
               lag(p.close) OVER w AS prev_close,
               lag(p.adj_factor) OVER w AS prev_factor,
               lag(p.tradable) OVER w AS prev_tradable,
               row_number() OVER w - 1 AS n_pre,
               sum(CAST(p.is_st AS INTEGER)) OVER (
                   PARTITION BY p.symbol ORDER BY p.date
                   ROWS BETWEEN CURRENT ROW AND 20 FOLLOWING
               ) AS st_count,
               lag(p.adj_close) OVER w / nullif(lag(p.adj_close, 61) OVER w, 0) - 1 AS ret_60,
               p.adj_close / nullif(lag(p.adj_close) OVER w, 0) - 1 AS daily_return,
               IF(f.circulating_a_market_cap > 0,
                  p.amount / f.circulating_a_market_cap, NULL) AS turnover,
               last_value(f.total_market_cap IGNORE NULLS) OVER prior AS mktcap,
               last_value(f.pe_ttm IGNORE NULLS) OVER prior AS pe_ttm,
               last_value(f.pb_mrq IGNORE NULLS) OVER prior AS pb_mrq
        FROM prices p
        LEFT JOIN fundamentals f USING (symbol, date)
        WHERE p.date <= $end AND p.symbol IN (SELECT symbol FROM members)
        WINDOW w AS (PARTITION BY p.symbol ORDER BY p.date),
               prior AS (PARTITION BY p.symbol ORDER BY p.date
                         ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
    )
"""

_FEATURES = """
    , covariates AS (
        SELECT *,
               IF(mktcap > 0, ln(mktcap), NULL) AS log_mktcap,
               IF(n_pre >= 61, stddev_samp(daily_return) OVER vol * sqrt(252), NULL) AS vol_60,
               IF(n_pre >= 20, avg(turnover) OVER turn, NULL) AS turnover_20,
               count(turnover) OVER turn AS turnover_valid_days
        FROM flags
        WINDOW vol AS (PARTITION BY symbol ORDER BY date
                       ROWS BETWEEN 60 PRECEDING AND 1 PRECEDING),
               turn AS (PARTITION BY symbol ORDER BY date
                        ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING)
    )
"""

_CONTROL_FILTER = {
    "non_st": "NOT c.is_st",
    "still_st": "c.st_count = 21",
    "clean": f"c.prev_tradable AND abs(c.daily_return) < 0.15 AND {_OFF_LIMIT}",
}

_EVENT_KEYS = ["event_id", "event_type", "event_date", "feature_date", "symbol", "as_of"]
_MAX_FEATURE_ROWS = 1_600_000


def _validate_events(events: pd.DataFrame) -> pd.DataFrame:
    """Check event keys and exclusive feature cutoffs before reading any history.

    Args:
        events: Event identifiers and coverage [events, fields].

    Returns:
        One row per event with normalized dates and unambiguous member keys.
    """
    missing = set(_EVENT_KEYS).difference(events)
    if missing or not 1 <= len(events) <= MAX_EVENTS:
        raise ValueError(f"events 应有 1 至 {MAX_EVENTS} 行，收到 {len(events)} 行，缺少 {sorted(missing)}")
    keys = events[_EVENT_KEYS].copy()
    if keys.isna().any().any() or not keys.event_id.is_unique:
        raise ValueError("事件标识字段不能为空，event_id 必须唯一")
    if keys.event_type.nunique() != 1 or keys.event_type.iloc[0] not in get_args(EventType):
        raise ValueError("events 需要同一种已知事件类型")
    for field in ("event_date", "feature_date", "as_of"):
        dates = pd.DatetimeIndex(pd.to_datetime(keys[field]))
        if dates.tz is not None or not dates.equals(dates.normalize()):
            raise ValueError(f"{field} 需要不带时区和时间的日期")
        keys[field] = dates
    if keys.as_of.nunique() != 1 or keys.duplicated(["event_date", "symbol"]).any():
        raise ValueError("events 需要统一的截止日，且 event_date 与 symbol 组合不可重复")
    if keys.feature_date.gt(keys.event_date).any() or keys.event_date.gt(keys.as_of).any():
        raise ValueError("日期必须满足 feature_date ≤ event_date ≤ as_of")
    return keys


def get_event_features(
    events: pd.DataFrame,
    control_pool: ControlPool = "non_st",
    min_pre: int = 250,
) -> pd.DataFrame:
    """Build pre-event features and a same-day, same-industry candidate pool.

    Args:
        events: [events, fields] from detect_events with one as_of cutoff.
        control_pool: 'non_st' for tradable non-ST controls, 'still_st' for ST
            controls remaining ST through 20 more observations, or 'clean'
            for controls without a resumption, limit hit or 15% move.
        min_pre: Required number of previous observations per control.

    Returns:
        Treatment and potential controls [event members, fields]. All numeric
        matching features use observations strictly before feature_date.
        For a resumption the treatment cutoff is the first suspension day.
        Industry and control eligibility are evaluated on the event date.
    """
    if control_pool not in get_args(ControlPool):
        raise ValueError(f"未知 control_pool={control_pool!r}")
    if type(min_pre) is not int or min_pre < 0:
        raise ValueError(f"min_pre 应为非负整数，收到 {min_pre!r}")
    keys = _validate_events(events)
    query = _MEMBERS + _LIMITS + _FEATURES + f"""
        SELECT m.*, c.n_pre, c.log_mktcap, c.pe_ttm, c.pb_mrq, c.ret_60, c.vol_60,
               c.turnover_20, c.turnover_valid_days
        FROM members m JOIN covariates c ON m.symbol = c.symbol AND m.feature_date = c.date
        WHERE m.is_treated = 1 OR (c.tradable AND c.n_pre >= $min_pre AND
                                    ({_CONTROL_FILTER[control_pool]}))
        ORDER BY m.event_id, m.is_treated DESC, m.symbol
        LIMIT {_MAX_FEATURE_ROWS + 1}
    """
    with market_connection() as connection:
        connection.register("input_events", keys)
        features = connection.execute(
            query,
            {"end": keys.as_of.iat[0].date(), "min_pre": min_pre},
        ).df()
    if len(features) > _MAX_FEATURE_ROWS:
        raise ValueError(f"候选对照表超过 {_MAX_FEATURE_ROWS} 行，请减少 detect_events 的 max_events")
    if int(features.is_treated.sum()) != len(events):
        raise ValueError("本地行情无法覆盖全部事件股的特征截止日，请重新检测事件")
    return features
