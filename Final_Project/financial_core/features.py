"""Strictly backward-looking transformations on an observed daily price history."""

from datetime import date
from typing import TypeVar

import numpy as np
import pandas as pd


SeriesOrPanel = TypeVar("SeriesOrPanel", pd.Series, pd.DataFrame)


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


def moving_average(close: SeriesOrPanel, window: int) -> SeriesOrPanel:
    """Compute a trailing simple average using full windows only.

    Args:
        close: Date-ordered adjusted prices [sessions] or [sessions, assets].
        window: Positive number of observations, including the current session.

    Returns:
        Float series on the same index, with missing values during warmup.
    """
    if type(window) is not int or window < 1:
        raise ValueError(f"window 必须为正整数，收到 {window!r}")
    return close.rolling(window).mean()


def trend_signal(close: SeriesOrPanel, fast: int, slow: int) -> SeriesOrPanel:
    """Generate binary long/cash targets at each close, before execution delay.

    Args:
        close: Adjusted price series [sessions] or [sessions, assets] with a trading-date index.
        fast: Short moving-average window in sessions.
        slow: Long moving-average window, strictly greater than fast.

    Returns:
        Float targets matching the input shape with unavailable inputs left missing.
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
    daily = returns(close, 1)
    return pd.DataFrame(
        {
            "ret_1": daily,
            "ret_5": returns(close, 5),
            "ret_20": returns(close, 20),
            "vol_20": rolling_std(daily, 20),
            "ma_dev_20": close / moving_average(close, 20) - 1,
            "vol_ratio_20": volume_ratio(volume, 20),
        }
    )


def _cross_section_ic(scores: pd.DataFrame, outcomes: pd.DataFrame) -> pd.Series:
    """Return row-wise Pearson IC, undefined for zero-dispersion cross sections."""
    values = scores.sub(scores.mean(axis=1), axis=0)
    labels = outcomes.sub(outcomes.mean(axis=1), axis=0)
    scale = np.sqrt(values.pow(2).sum(axis=1) * labels.pow(2).sum(axis=1))
    varying = scores.max(axis=1).gt(scores.min(axis=1))
    varying &= outcomes.max(axis=1).gt(outcomes.min(axis=1))
    return (values * labels).sum(axis=1) / scale.where(varying & scale.gt(0))


def _factor_values(close: pd.DataFrame, factor: str, lookback: int) -> pd.DataFrame:
    """Compute factor values strictly from adjusted marks through the signal close.

    Args:
        close: Adjusted marks [sessions, symbols], including pre-window history.
        factor: Higher momentum or lower volatility receives a higher score.
        lookback: Number of past daily returns in the signal.

    Returns:
        Scores [sessions, symbols] with incomplete windows left missing.
    """
    if factor == "momentum":
        return returns(close, lookback)
    if factor == "low_volatility":
        return -rolling_std(returns(close), lookback)
    raise ValueError(f"不支持 factor={factor!r}")


def factor_analysis(
    prices: pd.DataFrame,
    start: str,
    end: str,
    factor: str = "momentum",
    lookback: int = 20,
    horizon: int = 1,
    groups: int = 3,
) -> dict[str, pd.DataFrame]:
    """Measure daily cross-sectional IC and top-minus-bottom forward performance.

    Args:
        prices: Daily quotes [observed stock days, fields], including warmup.
        start: First scoring date in YYYY-MM-DD format.
        end: Final observable date in YYYY-MM-DD format, also bounding labels.
        factor: momentum or low_volatility, larger values preferred.
        lookback: Positive number of daily return observations.
        horizon: Forward trading sessions per outcome.
        groups: Number of equal-count buckets from lowest to highest score.

    Returns:
        Mean metrics, daily Pearson/rank IC and gross spreads, plus stock-level
        scores, groups and returns. Multi-session forward returns can overlap.
    """
    from .data import date_range, market_panel

    date_range(start, end)
    for name, value in (("lookback", lookback), ("horizon", horizon), ("groups", groups)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} 应为正整数，收到 {value!r}")
    market = market_panel(prices)
    close = market.close.loc[:end]
    if not 2 <= groups <= len(close.columns):
        raise ValueError(f"groups 应在 2 和标的数 {len(close.columns)} 之间，收到 {groups}")
    values = _factor_values(close, factor, lookback)
    eligible = values.loc[start:].where(market.tradable)
    return _score_factor(
        eligible,
        close,
        horizon,
        groups,
    )


def _score_factor(
    eligible: pd.DataFrame,
    close: pd.DataFrame,
    horizon: int,
    groups: int,
) -> dict[str, pd.DataFrame]:
    """Bucket contemporaneous scores and evaluate their forward simple returns.

    Args:
        eligible: Signal values [scoring days, symbols] filtered at decision time.
        close: Marks [sessions, symbols] through the final permitted label date.
        horizon: Label offset in trading sessions, before filtering any dates.
        groups: Equal-count group count, with average ranks assigned to ties.

    Returns:
        Daily diagnostics, stock-level evidence with realization dates, and means.
    """
    # Form buckets before looking at any future prices. Ties share a bucket.
    coverage = eligible.count(axis=1)
    scores = eligible.loc[coverage >= groups]
    ranks = scores.rank(axis=1)
    bins = ((ranks - 1).mul(groups).div(coverage.loc[scores.index], axis=0) // 1) + 1
    outcomes = (close.shift(-horizon) / close - 1).reindex_like(scores)
    # A missing terminal price for a ranked asset cannot be counted as a zero
    # return, or removed from the group ex post. Exclude the incomplete date.
    complete = (scores.isna() | outcomes.notna()).all(axis=1)
    scores = scores.loc[complete]
    if scores.empty:
        raise ValueError("因子样本不足，请增加股票数量、延长评分期或预热区间")
    outcomes = outcomes.loc[scores.index].where(scores.notna())
    ranks = ranks.loc[scores.index]
    bins = bins.loc[scores.index]
    realization = close.index.to_series().shift(-horizon).loc[scores.index]
    daily = pd.DataFrame(
        {
            "label_date": realization,
            "ic": _cross_section_ic(scores, outcomes),
            "rank_ic": _cross_section_ic(ranks, outcomes.rank(axis=1)),
        }
    )
    for group in range(1, groups + 1):
        daily[f"group_{group}"] = outcomes.where(bins == group).mean(axis=1)
    daily["spread"] = daily[f"group_{groups}"] - daily["group_1"]
    if not daily["ic"].notna().any():
        raise ValueError("有效截面没有足够的因子或收益差异，无法计算 IC")

    observations = pd.DataFrame(
        {
            "value": scores.stack(),
            "group": bins.stack(),
            "forward_return": outcomes.stack(),
        }
    ).dropna()
    observations["label_date"] = observations.index.get_level_values("date").map(realization)
    summary = daily.drop(columns="label_date").mean().to_dict()
    summary["n_days"] = int(daily["ic"].count())
    return {
        "metrics": pd.DataFrame([summary]),
        "factor": observations.reset_index(),
        "factor_daily": daily.reset_index(),
    }


def compare_factor_horizons(
    prices: pd.DataFrame,
    start: str,
    end: str,
    horizons: list[int],
    lookback: int = 20,
    groups: int = 3,
    include_composite: bool = False,
) -> dict[str, pd.DataFrame]:
    """Compare momentum and low volatility on identical cross sections per horizon.

    Args:
        prices: Long quotes [observed stock days, fields] with signal warmup.
        start: First eligible signal date, YYYY-MM-DD.
        end: Last permitted signal or realization date, YYYY-MM-DD.
        horizons: Distinct positive future trading-session offsets.
        lookback: Number of historical daily returns used by both signals.
        groups: Number of equal-weight buckets, lowest to highest signal.
        include_composite: Also test the mean of both cross-sectional z scores.

    Returns:
        Long-form results keyed by factor and horizon. factor_comparison has one
        row per pair, factor_daily one per usable signal day, and factor one
        per ranked security per day. Different horizons have different last
        eligible signal dates. No forward observation enters signal formation.
    """
    from .data import date_range, market_panel

    date_range(start, end)
    if not isinstance(horizons, list) or not horizons or any(
        type(value) is not int or value < 1 for value in horizons
    ):
        raise ValueError(f"horizons 应为正整数列表，收到 {horizons!r}")
    if len(horizons) != len(set(horizons)):
        raise ValueError(f"horizons 不可重复，收到 {horizons!r}")
    if type(lookback) is not int or lookback < 2:
        raise ValueError(f"lookback 应为至少 2 日的整数，收到 {lookback!r}")
    if not isinstance(include_composite, bool):
        raise ValueError(f"include_composite 应为布尔值，收到 {include_composite!r}")

    market = market_panel(prices)
    close = market.close.loc[:end]
    if max(horizons) >= len(close.loc[start:]):
        raise ValueError(f"评分期不足以观察未来 {max(horizons)} 日收益")
    if type(groups) is not int or not 2 <= groups <= len(close.columns):
        raise ValueError(f"groups 应在 2 和标的数 {len(close.columns)} 之间，收到 {groups}")
    scores = {
        name: _factor_values(close, name, lookback).loc[start:]
        for name in ("momentum", "low_volatility")
    }
    allowed = market.tradable.loc[start:end]
    for values in scores.values():
        allowed = allowed & values.notna()
    scores = {name: values.where(allowed) for name, values in scores.items()}
    if include_composite:
        scores["composite"] = (zscore(scores["momentum"]) + zscore(scores["low_volatility"])) / 2

    days: list[pd.DataFrame] = []
    observations: list[pd.DataFrame] = []
    for horizon in sorted(horizons):
        studies = {
            name: _score_factor(
                values,
                close,
                horizon,
                groups,
            )
            for name, values in scores.items()
        }
        # Match all signals within a horizon. A tie can leave a bucket empty.
        common = close.index
        for study in studies.values():
            common = common.intersection(study["factor_daily"].dropna()["date"])
        if common.empty:
            raise ValueError(f"未来 {horizon} 日无共同有效截面，请核对历史长度和分组数")

        for name, study in studies.items():
            for key, outputs in (("factor_daily", days), ("factor", observations)):
                frame = study[key]
                kept = frame.loc[frame["date"].isin(common)]
                outputs.append(kept.assign(factor=name, horizon=horizon))

    daily = pd.concat(days, ignore_index=True)
    return {
        "factor_comparison": summarize_factor_days(daily),
        "factor_daily": daily,
        "factor": pd.concat(observations, ignore_index=True),
    }


def _ic_mean_test(series: pd.Series, horizon: int) -> tuple[int, float]:
    """Test zero mean IC using a Bartlett Newey-West long-run variance.

    Args:
        series: Finite daily IC values [valid dates] in chronological order.
        horizon: Future return window in trading days.

    Returns:
        Lag bandwidth and HAC t statistic without finite-sample adjustment.
        The statistic is undefined with insufficient dates or zero variance.

    Notes:
        Valid dates are treated as equally spaced. The asymptotic test assumes
        weakly stationary ICs and allows at least horizon - 1 overlapping lags.
    """
    n_days = len(series)
    lags = max(horizon - 1, int(4 * (n_days / 100) ** (2 / 9)))
    if n_days <= lags + 1 or series.nunique() < 2:
        return lags, float("nan")

    residuals = series.to_numpy(dtype=float) - series.mean()
    variance_sum = residuals @ residuals
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        variance_sum += 2 * weight * (residuals[:-lag] @ residuals[lag:])
    if variance_sum <= 0:
        return lags, float("nan")
    return lags, float(series.sum() / np.sqrt(variance_sum))


def summarize_factor_days(daily: pd.DataFrame) -> pd.DataFrame:
    """Average usable daily cross sections with equal weight per date.

    Args:
        daily: Long diagnostics [factor × horizon × signal day, metrics].

    Returns:
        Summary [factor × horizon, metrics] including effective observation count.
    """
    groups = [name for name in daily if name.startswith("group_")]
    metrics = ["ic", "rank_ic", *groups, "spread"]
    keys = ["factor", "horizon"]
    if not groups or not {*keys, *metrics, "date"} <= set(daily):
        raise ValueError("factor_daily 缺少因子、期限、日期或分组指标")
    if daily.empty or daily.duplicated([*keys, "date"]).any() or daily[metrics].isna().any().any():
        raise ValueError("factor_daily 应为非空、无重复且指标完整的有效截面")
    studies = daily.sort_values("date", kind="stable").groupby(keys, sort=False)
    summary = studies[metrics].mean()
    summary.insert(2, "n_days", studies.size())
    tests = [_ic_mean_test(group["ic"], horizon) for (_, horizon), group in studies]
    summary["nw_lags"] = [lags for lags, _ in tests]
    summary["ic_nw_t"] = [value for _, value in tests]
    return summary.reset_index()


def _periods(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"窗口必须为正整数，收到 {value!r}")
    return value


def ema(close: SeriesOrPanel, window: int) -> SeriesOrPanel:
    """Compute recursive exponential moving averages.

    Args:
        close: Adjusted closes [days] or [days, assets].
        window: Span and minimum observations in sessions.

    Returns:
        Smoothed prices with the same shape.
    """
    return close.ewm(span=_periods(window), adjust=False, min_periods=window).mean()


def macd(
    close: SeriesOrPanel,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> dict[str, SeriesOrPanel]:
    """Compute the MACD line, its signal and the unscaled histogram.

    Args:
        close: Adjusted closes [days] or [days, assets].
        fast: Short EMA span.
        slow: Long EMA span.
        signal: EMA span for the signal line.

    Returns:
        Three named series or panels each matching the input shape.
    """
    if fast >= slow:
        raise ValueError(f"fast 应小于 slow，收到 {fast}、{slow}")
    line = ema(close, fast) - ema(close, slow)
    smooth = ema(line, signal)
    return {"macd": line, "signal": smooth, "histogram": line - smooth}


def delay(values: SeriesOrPanel, periods: int = 1) -> SeriesOrPanel:
    """Lag a time series without permitting future observations.

    Args:
        values: Source [days] or [days, assets].
        periods: Positive lag in sessions.

    Returns:
        Lagged values of identical shape.
    """
    return values.shift(_periods(periods))


def delta(values: SeriesOrPanel, periods: int = 1) -> SeriesOrPanel:
    """Compute backward differences.

    Args:
        values: Source [days] or [days, assets].
        periods: Positive lag in sessions.

    Returns:
        Differences with identical shape.
    """
    return values - delay(values, periods)


def returns(close: SeriesOrPanel, periods: int = 1) -> SeriesOrPanel:
    """Compute trailing simple returns, also used for momentum and decimal ROC.

    Args:
        close: Adjusted closes [days] or [days, assets].
        periods: Positive interval in sessions.

    Returns:
        Decimal changes with identical shape and no implicit missing-price fill.
    """
    return close.pct_change(_periods(periods), fill_method=None)


def rolling_std(values: SeriesOrPanel, window: int) -> SeriesOrPanel:
    """Estimate backward-looking sample standard deviations.

    Args:
        values: Source, typically daily returns [days] or [days, assets].
        window: Number of observations per estimate, at least two.

    Returns:
        Unannualized standard deviations matching the input shape.
    """
    if _periods(window) < 2:
        raise ValueError(f"window 应至少为 2，收到 {window}")
    return values.rolling(window).std()


def rolling_rank(values: SeriesOrPanel, window: int) -> SeriesOrPanel:
    """Rank each observation within its own trailing history.

    Args:
        values: Source [days] or [days, assets].
        window: Required observations per window.

    Returns:
        Percentile ranks with identical shape, ties averaged.
    """
    return values.rolling(_periods(window)).rank(pct=True)


def rsi(close: SeriesOrPanel, window: int = 14) -> SeriesOrPanel:
    """Compute simple-window RSI from positive and negative price changes.

    Args:
        close: Prices [days] or [days, assets].
        window: Number of price differences.

    Returns:
        Oscillator from 0 to 100 with identical shape, undefined for flat windows.
    """
    changes = delta(close)
    gains = moving_average(changes.clip(lower=0), window)
    magnitude = moving_average(changes.abs(), window)
    return 100 * gains / magnitude.where(magnitude > 0)


def atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """Average daily true ranges using the preceding close.

    Args:
        high: Session highs [days].
        low: Aligned session lows [days].
        close: Aligned closing prices [days] on the same adjustment basis.
        window: Number of true ranges to average.

    Returns:
        Mean true ranges [days] in price units.
    """
    previous = delay(close)
    ranges = pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1)
    return moving_average(ranges.max(axis=1, skipna=False), window)


def vwap(amount: SeriesOrPanel, volume: SeriesOrPanel, window: int = 1) -> SeriesOrPanel:
    """Estimate trailing per-share trade value from actual exchange turnover.

    Args:
        amount: Cash traded [days] or [days, assets].
        volume: Matching share counts, in shares rather than lots.
        window: Number of sessions to aggregate.

    Returns:
        Cash per share with identical shape, missing for zero volume.
    """
    shares = volume.rolling(_periods(window)).sum()
    return amount.rolling(window).sum() / shares.where(shares > 0)


def volume_ratio(volume: SeriesOrPanel, window: int = 20) -> SeriesOrPanel:
    """Scale volume by its full trailing mean.

    Args:
        volume: Shares traded [days] or [days, assets].
        window: Sessions including today.

    Returns:
        Volume ratios matching the input shape.
    """
    mean = moving_average(volume, window)
    return volume / mean.where(mean > 0)


def obv(close: SeriesOrPanel, volume: SeriesOrPanel) -> SeriesOrPanel:
    """Cumulate signed trading volume.

    Args:
        close: Adjusted prices [days] or [days, assets].
        volume: Matching daily share counts.

    Returns:
        On-balance volume of identical shape with a zero initial balance.
    """
    direction = np.sign(delta(close))
    direction.iloc[0] = 0.0
    return (direction * volume).cumsum()


def valuation_factors(panel: pd.DataFrame) -> pd.DataFrame:
    """Derive earnings yield, book yield and log size on known observations.

    Args:
        panel: [observations, fields] containing pe_ttm, pb_mrq, total_market_cap.

    Returns:
        [observations, 3] with columns ep, bp, size and missing invalid values.
    """
    pe, pb, capitalization = panel["pe_ttm"], panel["pb_mrq"], panel["total_market_cap"]
    return pd.DataFrame(
        {
            "ep": 1 / pe.where(pe != 0),
            "bp": 1 / pb.where(pb != 0),
            "size": np.log(capitalization.where(capitalization > 0)),
        }
    )


def rank(values: pd.DataFrame) -> pd.DataFrame:
    """Compute within-session cross-sectional percentile ranks.

    Args:
        values: Daily signals [days, assets].

    Returns:
        Average-tie percentile ranks [days, assets].
    """
    return values.rank(axis=1, pct=True)


def zscore(values: pd.DataFrame) -> pd.DataFrame:
    """Center and scale each cross section separately.

    Args:
        values: Daily signals [days, assets].

    Returns:
        Standardized scores [days, assets], missing for constant cross sections.
    """
    scale = values.std(axis=1, ddof=0)
    varying = values.max(axis=1).gt(values.min(axis=1))
    return values.sub(values.mean(axis=1), axis=0).div(scale.where(varying & scale.gt(0)), axis=0)


def winsorize(values: pd.DataFrame, tail: float = 0.01) -> pd.DataFrame:
    """Clip each session at its own quantiles.

    Args:
        values: Daily signals [days, assets].
        tail: Fraction to clip at each tail in [0, 0.5).

    Returns:
        Clipped scores [days, assets].
    """
    if not 0 <= tail < 0.5:
        raise ValueError(f"tail 应在 [0, 0.5) 内，收到 {tail!r}")
    lower = values.quantile(tail, axis=1)
    upper = values.quantile(1 - tail, axis=1)
    return values.clip(lower, upper, axis=0)


def neutralize(
    values: pd.DataFrame,
    industries: pd.DataFrame | None = None,
    log_size: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Residualize scores against known industry indicators and/or log size.

    Args:
        values: Daily signals [days, assets].
        industries: Aligned daily industry names [days, assets].
        log_size: Aligned log market cap [days, assets].

    Returns:
        Cross-sectional residuals [days, assets], missing for unidentified dates.
    """
    if industries is None and log_size is None:
        raise ValueError("中性化需要 industries 或 log_size")
    controls = [frame for frame in (industries, log_size) if frame is not None]
    for frame in controls:
        if not frame.index.equals(values.index) or not frame.columns.equals(values.columns):
            raise ValueError("控制变量的日期和证券必须与 values 一致")

    result = pd.DataFrame(np.nan, index=values.index, columns=values.columns)
    for day, scores in values.iterrows():
        design = pd.DataFrame({"constant": 1.0}, index=values.columns)
        mask = scores.notna()
        if industries is not None:
            labels = industries.loc[day]
            mask &= labels.notna()
            design = pd.get_dummies(labels, dtype=float)
        if log_size is not None:
            design = pd.concat([design, log_size.loc[day]], axis=1)
            mask &= log_size.loc[day].notna()
        if not mask.any():
            continue
        matrix = design.loc[mask].to_numpy(dtype=float)
        target = scores.loc[mask].to_numpy(dtype=float)
        coefficients, _, dimension, _ = np.linalg.lstsq(matrix, target, rcond=None)
        if len(target) > dimension:
            result.loc[day, mask] = target - matrix @ coefficients
    return result
