"""Independent event-return audit for the live custom Python study."""

import csv
from dataclasses import dataclass
from datetime import date, datetime
from io import StringIO
from math import fsum, isclose, isfinite
from numbers import Real

import pandas as pd


@dataclass(frozen=True)
class _Event:
    """Exit and decimal return for an independently identified signal day."""

    exit_date: date
    outcome: float


def _events(prices: pd.DataFrame) -> dict[date, _Event]:
    """Enumerate overlapping two-up-day signals and their three-session returns.

    Args:
        prices: Frozen single-stock rows [trading days, fields] with date,
            symbol, positive adj_close and a boolean is_evaluation flag.

    Returns:
        Exit dates and returns keyed by event day. Prior prices may come
        from warmup, but both the event and its exit must be in the study.
    """
    required = {"date", "symbol", "adj_close", "is_evaluation"}
    missing = required.difference(prices.columns)
    if missing:
        raise ValueError(f"prices 缺少审计字段 {sorted(missing)}")
    if prices["symbol"].isna().any() or prices["symbol"].nunique() != 1:
        raise ValueError("prices 应仅含一个非空证券代码")

    days = pd.to_datetime(prices["date"]).dt.normalize()
    if days.isna().any() or days.duplicated().any():
        raise ValueError("prices.date 应逐交易日唯一且非空")
    ordered = prices.assign(date=days).sort_values("date")
    mask = ordered["is_evaluation"]
    if not pd.api.types.is_bool_dtype(mask) or mask.isna().any():
        raise ValueError("prices.is_evaluation 应为非空布尔标记")
    scored = mask.tolist()
    if not any(scored) or scored.index(True) < 2:
        raise ValueError("prices 应包含评分期和至少两个预热交易日")

    close = ordered["adj_close"].tolist()
    if any(not isinstance(price, Real) or not isfinite(price) or price <= 0 for price in close):
        raise ValueError("prices.adj_close 必须全部为有限正数")

    # Strict price ordering is equivalent to two positive simple returns
    # for positive closes. Stepping one row at a time preserves overlaps.
    dates = ordered["date"].dt.date.tolist()
    events: dict[date, _Event] = {}
    for day in range(2, len(close) - 3):
        if not scored[day] or not scored[day + 3]:
            continue
        if close[day - 2] < close[day - 1] < close[day]:
            events[dates[day]] = _Event(dates[day + 3], close[day + 3] / close[day] - 1)
    if not events:
        raise ValueError("没有满足条件且具备完整三日观察窗口的事件，均值和胜率无定义")
    return events


def _matches(observed: float, reference: float) -> bool:
    return isclose(
        observed,
        reference,
        rel_tol=1e-10,
        abs_tol=1e-12,
    )


def verify_custom(prices: pd.DataFrame, metrics: dict) -> dict:
    """Verify all three reported statistics against the frozen input alone.

    Args:
        prices: Single-stock daily quotes [days, fields] including warmup rows.
        metrics: Numeric event_count, mean_return and win_rate. Rates are decimals.

    Returns:
        Independently recomputed statistics. The count must match exactly and
        floating-point discrepancies are limited to summation noise.

    Raises:
        ValueError: If the snapshot is malformed or the sample has no events.
        AssertionError: If any required metric is absent, nonfinite or incorrect.
    """
    outcomes = [event.outcome for event in _events(prices).values()]
    count = len(outcomes)
    expected = {
        "event_count": count,
        "mean_return": fsum(outcomes) / count,
        "win_rate": sum(value > 0 for value in outcomes) / count,
    }
    errors: list[str] = []
    for name, reference in expected.items():
        observed = metrics.get(name)
        numeric = isinstance(observed, Real) and not isinstance(observed, bool)
        if numeric and isfinite(observed):
            if name == "event_count" and observed == reference:
                continue
            if name != "event_count" and _matches(observed, reference):
                continue
        errors.append(f"{name} 独立复算应为 {reference!r}，实际为 {observed!r}")

    if errors:
        raise AssertionError("自定义研究审计未通过。 " + "。 ".join(errors))
    return expected


def _date_column(column: tuple[str, ...]) -> list[date] | None:
    parsed: list[date] = []
    for value in column:
        try:
            parsed.append(datetime.fromisoformat(value.strip().replace("/", "-")).date())
        except ValueError:
            continue
    if not parsed:
        return None
    if len(parsed) != len(column):
        raise AssertionError("事件明细中的日期列含有无效或缺失的交易日")
    return parsed


def _matches_returns(column: tuple[str, ...], expected: list[_Event]) -> bool:
    try:
        return all(
            _matches(float(value), event.outcome)
            for value, event in zip(column, expected, strict=True)
        )
    except ValueError:
        return False


def verify_events(prices: pd.DataFrame, raw: bytes) -> int:
    """Audit a generated event CSV using the frozen quotes as the only reference.

    Args:
        prices: Frozen single-stock daily quotes [days, fields] including warmup.
        raw: UTF-8 CSV bytes with a header, one event per row, ISO event dates,
            optional exit dates and decimal returns. Column labels are ignored.

    Returns:
        Number of verified events. Rows may be reordered if every event date
        remains unique and paired with its own three-session outcome.

    Raises:
        AssertionError: If the file is malformed or any required evidence differs.
    """
    events = _events(prices)
    try:
        reader = csv.reader(StringIO(raw.decode("utf-8-sig")), strict=True)
        header = next(reader, [])
        rows = list(reader)
    except (csv.Error, UnicodeDecodeError) as error:
        raise AssertionError("事件明细必须是有效的 UTF-8 CSV") from error
    if len(rows) != len(events):
        raise AssertionError(f"事件明细应有 {len(events)} 行，实际有 {len(rows)} 行")
    if len(header) < 2 or any(len(row) != len(header) for row in rows):
        raise AssertionError("事件明细缺列或行宽不一致")

    columns = list(zip(*rows, strict=True))
    calendars = [days for column in columns if (days := _date_column(column)) is not None]
    entry = next((days for days in calendars if set(days) == events.keys()), None)
    if entry is None:
        raise AssertionError("事件日期缺失、重复或与冻结行情不一致")
    ordered = [events[day] for day in entry]
    exits = [event.exit_date for event in ordered]
    if len(calendars) > 1 and exits not in calendars:
        raise AssertionError("退出日期未逐行对应事件后的第 3 个交易日")
    if not any(_matches_returns(column, ordered) for column in columns):
        raise AssertionError("事件收益未逐行对应冻结行情的三日简单收益")
    return len(ordered)
