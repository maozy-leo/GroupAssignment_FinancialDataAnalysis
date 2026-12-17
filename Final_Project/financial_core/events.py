"""Descriptive event returns and comparisons over common event samples."""

from __future__ import annotations

import numpy as np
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


def _window_days(windows: list[list[int]]) -> list[int]:
    """Validate inclusive session pairs and return the union of requested days."""
    if not 1 <= len(windows) <= 20:
        raise ValueError(f"windows 应有 1 至 20 个窗口，收到 {len(windows)} 个")
    days: set[int] = set()
    for pair in windows:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(type(day) is not int for day in pair)
        ):
            raise ValueError(f"windows 每项应为两个整数，收到 {pair!r}")
        first, last = pair
        if not -60 <= first <= last <= 60:
            raise ValueError(f"windows 应满足 -60 ≤ 起点 ≤ 终点 ≤ 60，收到 {pair!r}")
        days.update(range(first, last + 1))
    if len(set(map(tuple, windows))) != len(windows):
        raise ValueError("windows 不能重复")
    return sorted(days)


def _cluster_error(cars: pd.Series) -> float | None:
    """Return the intercept-only cluster-robust standard error of mean CAR."""
    scores = (cars - cars.mean()).groupby(level="symbol").sum()
    count = len(scores)
    if count < 2:
        return None
    return float(np.sqrt(scores.pow(2).sum() * count / (count - 1)) / len(cars))


def summarize_windows(
    observations: pd.DataFrame,
    windows: list[list[int]],
) -> dict[str, pd.DataFrame]:
    """Compare arithmetic CARs on one complete, equally weighted event sample.

    Args:
        observations: Daily rows [event sessions, fields] keyed by event_date,
            symbol and integer relative_day. ar is a decimal abnormal return.
        windows: Distinct inclusive [first, last] trading-day pairs in [-60, 60].

    Returns:
        Metrics [1, counts], window_summary [windows, estimates] and event_cars
        [complete events, keys + windows]. Standard errors cluster on symbol
        and are undefined for a single cluster.
    """
    days = _window_days(windows)
    keys = [*EVENT_KEYS, "relative_day"]
    missing = {*keys, "ar"}.difference(observations)
    if missing or observations.empty:
        raise ValueError(f"observations 不能为空，缺少列 {sorted(missing)}")
    if observations[keys].isna().any().any() or observations.duplicated(keys).any():
        raise ValueError("事件日期、证券、相对交易日组成的主键不可缺失或重复")
    if not pd.api.types.is_integer_dtype(observations["relative_day"]):
        raise ValueError("relative_day 必须为整数交易日")
    if not pd.api.types.is_numeric_dtype(observations["ar"]):
        raise ValueError("ar 必须为数值型异常收益")

    # Select before pivoting so unrequested sessions cannot change eligibility.
    selected = observations.loc[observations["relative_day"].isin(days)]
    panel = selected.pivot(index=EVENT_KEYS, columns="relative_day", values="ar")
    complete = panel.reindex(columns=days).replace([np.inf, -np.inf], np.nan).dropna()
    if complete.empty:
        raise ValueError(f"没有完整覆盖 windows={windows} 的共同事件")

    cars = pd.DataFrame(index=complete.index)
    summaries: list[dict] = []
    for first, last in windows:
        label = f"[{first},{last}]"
        values = complete.loc[:, first:last].sum(axis=1)
        cars[label] = values
        summaries.append({
            "window": label,
            "mean_car": values.mean(),
            "median_car": values.median(),
            "cluster_se": _cluster_error(values),
            "positive_share": values.gt(0).mean(),
        })
    counts = {
        "n_candidates": len(observations[EVENT_KEYS].drop_duplicates()),
        "n_events": len(cars),
        "n_symbols": cars.index.get_level_values("symbol").nunique(),
    }
    return {
        "metrics": pd.DataFrame([counts]),
        "window_summary": pd.DataFrame(summaries),
        "event_cars": cars.reset_index(),
    }


def event_diagnostics(observations: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute a daily AR path and a joint pre-event diagnostic on complete paths.

    Args:
        observations: One row per event session [events × days, fields] on a
            continuous grid, with arithmetic AR in decimals.

    Returns:
        Daily curve [relative days, fields] and one row of pretrend measures.
        Compares days -10 to -2 with -1 when available. The cluster Wald
        statistic uses an asymptotic chi-square reference and requires full rank.
    """
    from scipy.stats import chi2

    panel = observations.pivot(index=EVENT_KEYS, columns="relative_day", values="ar").dropna()
    if panel.empty or 0 not in panel:
        raise ValueError("没有覆盖事件日的完整样本")
    average = panel.mean()
    curve = average.rename("mean_ar").to_frame()
    curve["cluster_se"] = panel.apply(_cluster_error)
    curve["mean_car"] = average.loc[0:].cumsum()
    curve["n_events"] = len(panel)
    previous = panel.columns[(panel.columns >= -10) & (panel.columns < -1)]
    diagnostics = {"pretrend_days": len(previous), "pretrend_wald": None, "pretrend_p_value": None}
    if len(previous) and -1 in panel:
        differences = panel[previous].sub(panel[-1], axis=0)
        coefficients = differences.mean()
        scores = differences.sub(coefficients).groupby(level="symbol").sum()
        groups = len(scores)
        if groups > len(previous):
            covariance = scores.T @ scores * (groups / (groups - 1) / len(panel) ** 2)
            if np.linalg.matrix_rank(covariance) == len(previous):
                wald = float(coefficients @ np.linalg.solve(covariance, coefficients))
                diagnostics.update(
                    pretrend_wald=wald,
                    pretrend_p_value=float(chi2.sf(wald, len(previous))),
                )
    return {"curve": curve.reset_index(), "pretrend": pd.DataFrame([diagnostics])}
