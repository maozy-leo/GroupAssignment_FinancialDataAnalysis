"""Independent two-stock event audit for the live custom research case."""

import csv
from dataclasses import dataclass
from datetime import date, datetime
from io import StringIO
from math import fsum, isclose, isfinite, log
from numbers import Real
from statistics import mean, stdev

import pandas as pd


FIRST = "600519.SH"
SECOND = "000858.SZ"
START = date(2023, 1, 3)
END = date(2025, 12, 31)
WINDOW = 40
HORIZON = 5
THRESHOLD = 1.5


@dataclass(frozen=True)
class _Event:
    """Expected outcome keyed by the common trading day of the signal."""

    exit_date: date
    z: float
    spread_return: float


def _common_quotes(prices: pd.DataFrame) -> dict[date, tuple[float, float]]:
    """Align the two raw price series by exact session without filling gaps.

    Args:
        prices: Frozen long table [stock days, fields] with date, symbol,
            adj_close and optional is_evaluation flag.

    Returns:
        Chronological pairs of adjusted closes, including warmup observations.
    """
    fields = ["date", "symbol", "adj_close"]
    if not set(fields) <= set(prices) or prices[fields].isna().any().any():
        raise ValueError("prices 需要非空的 date、symbol、adj_close")
    if set(prices["symbol"]) != {FIRST, SECOND}:
        raise ValueError(f"prices 应只含 {FIRST} 与 {SECOND}")

    days = pd.to_datetime(prices["date"]).dt.date
    if "is_evaluation" in prices:
        mask = prices["is_evaluation"]
        if not pd.api.types.is_bool_dtype(mask) or mask.isna().any():
            raise ValueError("prices.is_evaluation 应为非空布尔值")
        if not mask.eq(days.between(START, END)).all():
            raise ValueError("prices.is_evaluation 与指定评分区间不一致")

    quotes: dict[str, dict[date, float]] = {FIRST: {}, SECOND: {}}
    for day, symbol, value in zip(days, prices["symbol"], prices["adj_close"]):
        if not isinstance(value, Real) or not isfinite(value) or value <= 0:
            raise ValueError(f"{symbol} 在 {day} 的 adj_close 应为有限正数")
        if day in quotes[symbol]:
            raise ValueError(f"{symbol} 在 {day} 的行情重复")
        quotes[symbol][day] = float(value)

    common = sorted(quotes[FIRST].keys() & quotes[SECOND].keys())
    return {day: (quotes[FIRST][day], quotes[SECOND][day]) for day in common}


def _events(prices: pd.DataFrame) -> dict[date, _Event]:
    """Recalculate signed long-minus-short returns using scalar arithmetic.

    Args:
        prices: Frozen single-session quotes [stock days, fields].

    Returns:
        Events indexed by signal date. A flat lookback has no defined z-score.
    """
    quotes = _common_quotes(prices)
    days = list(quotes)
    spreads = [log(first / second) for first, second in quotes.values()]
    events: dict[date, _Event] = {}
    for index in range(WINDOW, len(days) - HORIZON):
        day = days[index]
        exit_day = days[index + HORIZON]
        if day < START or exit_day > END:
            continue

        # The signal day's own spread must not enter the sample moments.
        prior = spreads[index - WINDOW:index]
        deviation = stdev(prior)
        if not deviation:
            continue
        z = (spreads[index] - mean(prior)) / deviation
        if abs(z) < THRESHOLD:
            continue

        first, second = quotes[day]
        later_first, later_second = quotes[exit_day]
        first_return = later_first / first - 1
        second_return = later_second / second - 1
        result = second_return - first_return if z > 0 else first_return - second_return
        events[day] = _Event(exit_day, z, result)
    if not events:
        raise ValueError("没有符合条件且具备完整五日观察期的配对事件")
    return events


def _verify_csv(raw: bytes, events: dict[date, _Event]) -> None:
    """Match each reported row by date, rejecting duplicates and omissions.

    Args:
        raw: UTF-8 CSV bytes with date, exit_date, z and spread_return.
        events: Independently recomputed dates and expected numerical values.

    Returns:
        None. Invalid rows or discrepancies raise AssertionError.
    """
    seen: set[date] = set()
    required = {"date", "exit_date", "z", "spread_return"}
    try:
        reader = csv.DictReader(StringIO(raw.decode("utf-8-sig")), strict=True)
        fields = reader.fieldnames or []
        if not required <= set(fields) or len(fields) != len(set(fields)):
            raise AssertionError("CSV 需要唯一的 date、exit_date、z、spread_return 列")
        for row in reader:
            if None in row or any(row[name] is None for name in required):
                raise AssertionError(f"CSV 第 {reader.line_num} 行字段数量错误")
            day = datetime.fromisoformat(row["date"].strip()).date()
            if day not in events or day in seen:
                raise AssertionError(f"CSV 事件日期 date={day} 重复或不符合信号条件")
            seen.add(day)
            reference = events[day]
            if datetime.fromisoformat(row["exit_date"].strip()).date() != reference.exit_date:
                raise AssertionError(f"{day} 的 exit_date 不是第 5 个共同交易日")
            # Rolling moment implementations can accumulate rounding error
            # relative to a fresh scalar sample standard deviation per window.
            if not isclose(float(row["z"]), reference.z, rel_tol=1e-9):
                raise AssertionError(f"{day} 的 z 与前 40 日样本统计量不一致")
            if not isclose(
                float(row["spread_return"]),
                reference.spread_return,
                rel_tol=1e-10,
                abs_tol=1e-12,
            ):
                raise AssertionError(f"{day} 的 spread_return 与多空收益差不一致")
    except (ValueError, csv.Error) as error:
        raise AssertionError("CSV 编码、日期或数值格式错误") from error
    if seen != events.keys():
        raise AssertionError(f"CSV 缺少 {len(events) - len(seen)} 个配对事件")


def verify_pairs(prices: pd.DataFrame, metrics: dict, raw: bytes) -> dict:
    """Audit all metrics and individual rows without running generated code.

    Args:
        prices: Frozen long quotes [stock days, fields] for 600519.SH and 000858.SZ.
        metrics: Reported event_count, mean_spread and win_rate in decimal units.
        raw: Generated event CSV bytes.

    Returns:
        Three recomputed scalar metrics for 2023-01-03 through 2025-12-31.

    Raises:
        ValueError: If the frozen sample is invalid or has no evaluable events.
        AssertionError: If a reported statistic or event record fails verification.
    """
    events = _events(prices)
    outcomes = [event.spread_return for event in events.values()]
    count = len(events)
    expected = {
        "event_count": count,
        "mean_spread": fsum(outcomes) / count,
        "win_rate": sum(value > 0 for value in outcomes) / count,
    }
    for name, reference in expected.items():
        actual = metrics.get(name)
        if not isinstance(actual, Real) or isinstance(actual, bool) or not isfinite(actual):
            raise AssertionError(f"{name} 应为有限数值，实际为 {actual!r}")
        if name == "event_count":
            matches = actual == reference
        else:
            matches = isclose(
                actual,
                reference,
                rel_tol=1e-10,
                abs_tol=1e-12,
            )
        if not matches:
            raise AssertionError(f"{name} 独立复算应为 {reference!r}，实际为 {actual!r}")
    _verify_csv(raw, events)
    return expected
