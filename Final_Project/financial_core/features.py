"""Strictly backward-looking transformations on an observed daily price history."""

from datetime import date

import numpy as np
import pandas as pd


def trading_date(value: str, name: str) -> pd.Timestamp:
    """Parse a calendar boundary without silently accepting times or time zones.

    Args:
        value: ISO calendar date as a YYYY-MM-DD string.
        name: Request field to identify in validation errors.

    Returns:
        A timezone-naive timestamp at midnight.
    """
    if isinstance(value, str):
        try:
            day = date.fromisoformat(value)
        except ValueError:
            pass
        else:
            if day.isoformat() == value:
                return pd.Timestamp(day)

    raise ValueError(f"{name} 应为 YYYY-MM-DD 格式的有效日期，收到 {value!r}")


def price_history(prices: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Validate a single instrument's history and retain pre-evaluation observations.

    Args:
        prices: Long daily frame [sessions, fields] containing date, symbol,
            adj_close and tradable. Dates must be unique and increasing.
        start: Inclusive first evaluation date, YYYY-MM-DD.
        end: Inclusive last permissible observation, YYYY-MM-DD.

    Returns:
        A copy indexed by trading date, with warmup rows and no rows after end.
    """
    first = trading_date(start, "start")
    last = trading_date(end, "end")
    if first > last:
        raise ValueError(f"start={start} 不得晚于 end={end}")

    required = {"date", "symbol", "adj_close", "tradable"}
    missing = required.difference(prices.columns)
    if missing:
        raise ValueError(f"prices 缺少必要字段 {sorted(missing)}")

    history = prices.set_index("date").copy()
    days = pd.DatetimeIndex(pd.to_datetime(history.index))
    if days.hasnans or days.tz is not None or not days.equals(days.normalize()):
        raise ValueError("prices.date 必须为不含时区、时分秒或空值的交易日期")
    if not days.is_monotonic_increasing or not days.is_unique:
        raise ValueError("prices.date 必须按单标的交易日严格递增，禁止重复")

    history.index = days
    history = history.loc[:last].copy()
    if history.empty or history.index[-1] < first:
        raise ValueError(f"prices 在 {start} 至 {end} 区间内没有交易日")
    if history["symbol"].isna().any() or history["symbol"].nunique() != 1:
        raise ValueError("prices.symbol 必须只含一个非空标的")
    if not history["tradable"].isin([True, False]).all():
        raise ValueError("prices.tradable 仅允许布尔值或 0、1")

    history["tradable"] = history["tradable"].astype(bool)
    close = pd.to_numeric(history["adj_close"], errors="coerce")
    if close.isna().any() or not (np.isfinite(close) & close.gt(0)).all():
        raise ValueError("prices.adj_close 必须全部为有限的正数")
    history["adj_close"] = close.astype(float)
    return history


def moving_average(close: pd.Series, window: int) -> pd.Series:
    """Compute a trailing simple average using full windows only.

    Args:
        close: Adjusted price series indexed by increasing date, shape [sessions].
        window: Positive number of observations, including the current session.

    Returns:
        Float series on the same index, with missing values during warmup.
    """
    if type(window) is not int or window < 1:
        raise ValueError(f"window 必须为正整数，收到 {window!r}")
    return close.rolling(window).mean()


def trend_signal(close: pd.Series, fast: int, slow: int) -> pd.Series:
    """Generate binary long/cash targets at each close, before execution delay.

    Args:
        close: Adjusted price series [sessions] with a trading-date index.
        fast: Short moving-average window in sessions.
        slow: Long moving-average window, strictly greater than fast.

    Returns:
        Float targets [sessions] with unavailable inputs left missing.
    """
    if type(fast) is not int or type(slow) is not int or not 1 <= fast < slow:
        raise ValueError(f"均线窗口应满足 1 ≤ fast < slow，收到 {fast!r}, {slow!r}")

    spread = moving_average(close, fast) - moving_average(close, slow)
    return spread.gt(0).astype(float).where(spread.notna())


def price_volume_features(history: pd.DataFrame) -> pd.DataFrame:
    """Construct trailing predictors without labels or full-sample normalization.

    Args:
        history: Validated date-indexed prices [sessions, fields], including volume.

    Returns:
        Float features [sessions, 6]. Insufficient history and undefined volume
        ratios remain missing, so the caller can filter rows after dating labels.
    """
    if "volume" not in history:
        raise ValueError("预测需要 prices.volume 字段")
    volume = pd.to_numeric(history["volume"], errors="coerce")
    if volume.isna().any() or not (np.isfinite(volume) & volume.ge(0)).all():
        raise ValueError("prices.volume 必须全部为有限非负数")

    close = history["adj_close"]
    returns = close.pct_change()
    mean_volume = moving_average(volume, 20)
    return pd.DataFrame(
        {
            "ret_1": returns,
            "ret_5": close.pct_change(5),
            "ret_20": close.pct_change(20),
            "vol_20": returns.rolling(20).std(),
            "ma_dev_20": close / moving_average(close, 20) - 1,
            "vol_ratio_20": volume / mean_volume.where(mean_volume.gt(0)),
        }
    )
