"""Benchmarks, coverage diagnostics and field ages for a frozen market slice."""

from typing import Literal, get_args

import numpy as np
import pandas as pd

from .data import market_panel, validate_data
from .features import trading_date
from .performance import drawdown, performance


LookupField = Literal[
    "adj_close", "open", "high", "low", "close", "volume", "amount", "is_st", "tradable",
    "industry", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm", "total_market_cap",
    "circulating_a_market_cap",
]
FUNDAMENTALS = {
    "industry", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm", "total_market_cap",
    "circulating_a_market_cap",
}


def _require_fields(prices: pd.DataFrame, fields: list[str]) -> None:
    missing = set(fields).difference(prices)
    if missing:
        hint = "，请用 include_fundamentals=True 重新准备切片" if missing & FUNDAMENTALS else ""
        raise ValueError(f"行情切片缺少字段 {sorted(missing)}{hint}")


def build_benchmark(
    prices: pd.DataFrame,
    start: str,
    method: Literal["equal", "mcap"] = "equal",
) -> dict[str, pd.DataFrame]:
    """Construct a daily benchmark of tradable assets on the slice's calendar.

    Args:
        prices: Frozen quotes [stock days, fields], including pre-start history.
        start: First scoring day in YYYY-MM-DD format.
        method: Equal weights or previous-session total market capitalization.

    Returns:
        Metrics [1, fields], index [sessions, fields] and normalized weights
        [sessions, symbols + date]. Unavailable days have no recorded return.
    """
    if method not in {"equal", "mcap"}:
        raise ValueError(f"method 应为 equal 或 mcap，收到 {method!r}")
    panel = market_panel(prices)
    returns = panel.returns.loc[trading_date(start, "start"):]
    eligible = returns.notna() & panel.tradable.loc[returns.index]
    weights = eligible.astype(float)
    if method == "mcap":
        _require_fields(prices, ["total_market_cap"])
        # Shift on the common session calendar, never on the last non-null row.
        cap = prices.pivot(index="date", columns="symbol", values="total_market_cap")
        cap.index = pd.to_datetime(cap.index)
        lagged = cap.reindex_like(panel.close).shift(1).loc[returns.index]
        weights = lagged.where(eligible & lagged.gt(0) & np.isfinite(lagged), 0.0)

    total = weights.sum(axis=1)
    weights = weights.div(total.where(total.gt(0)), axis=0)
    daily = (returns * weights).sum(axis=1, min_count=1)
    valid = daily.dropna()
    if valid.empty:
        raise ValueError("没有可用基准收益，请检查预热行情、可交易状态与前一日市值")
    equity = (1 + daily).cumprod()
    curve = pd.DataFrame({
        "daily_return": daily,
        "equity": equity,
        "drawdown": drawdown(equity),
        "n_constituents": weights.gt(0).sum(axis=1),
    })
    metrics = {**performance(valid), "unavailable_days": int(daily.isna().sum())}
    return {
        "metrics": pd.DataFrame([metrics]),
        "benchmark": curve.reset_index(),
        "benchmark_weights": weights.reset_index(),
    }


def data_quality_report(
    prices: pd.DataFrame,
    start: str,
    extreme_return_threshold: float = 0.2,
) -> dict[str, pd.DataFrame]:
    """Distinguish missing observations, suspensions and large return moves.

    Args:
        prices: Frozen quotes [stock days, fields] with optional history.
        start: First scored day in YYYY-MM-DD format.
        extreme_return_threshold: Inclusive absolute simple-return cutoff.

    Returns:
        Metrics [1, counts], counts per security [symbols, fields] and daily
        flags [affected stock days, fields] on the union of observed sessions.
    """
    if not 0 < extreme_return_threshold <= 1:
        raise ValueError(f"extreme_return_threshold 应在 (0,1]，收到 {extreme_return_threshold}")
    panel = market_panel(prices)
    returns = panel.returns.loc[trading_date(start, "start"):]
    if returns.empty:
        raise ValueError(f"start={start} 后无可检查行情")
    daily = returns.stack().rename("daily_return").reset_index()
    status = daily.merge(
        prices[["date", "symbol", "tradable"]].assign(date=pd.to_datetime(prices.date)),
        on=["date", "symbol"],
        how="left",
        validate="one_to_one",
    )
    flags = pd.DataFrame({
        "missing_rows": status.tradable.isna(),
        "suspended_rows": status.tradable.eq(False).fillna(False),
        "unpriced_rows": status.tradable.eq(True).fillna(False) & status.daily_return.isna(),
        # A 120 / 100 price change falls just short of 0.2 in binary floating point.
        "extreme_returns": status.daily_return.abs().round(12).ge(extreme_return_threshold),
    })
    by_symbol = flags.groupby(status.symbol).sum()
    by_symbol["n_days"] = len(returns)
    by_symbol["tradable_days"] = by_symbol.n_days - by_symbol.missing_rows - by_symbol.suspended_rows
    metrics = {"n_symbols": len(by_symbol), "n_days": len(returns), **flags.sum().to_dict()}
    return {
        "metrics": pd.DataFrame([metrics]),
        "quality_by_symbol": by_symbol.reset_index(),
        "quality_issues": status.join(flags).loc[flags.any(axis=1)].reset_index(drop=True),
    }


def asof_lookup(
    prices: pd.DataFrame,
    as_of: str,
    fields: list[LookupField],
    max_staleness_days: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Find each symbol's latest observation per field strictly before a date.

    Args:
        prices: Frozen records [stock days, fields] with optional fundamentals.
        as_of: Exclusive calendar cutoff in YYYY-MM-DD format.
        fields: Distinct quote or fundamental columns.
        max_staleness_days: Optional maximum age in calendar days.

    Returns:
        Metrics [1, counts] and values [symbols, fields × 4 + identifiers].
        A stale field loses its value but retains its source date and age.
        Observation dates are not verified disclosure timestamps.
    """
    validate_data(prices)
    if not fields or len(fields) != len(set(fields)) or set(fields) - set(get_args(LookupField)):
        raise ValueError(f"fields 应为非空、互异的有效字段名，收到 {fields!r}")
    if max_staleness_days is not None and (
        type(max_staleness_days) is not int or max_staleness_days < 0
    ):
        raise ValueError(f"max_staleness_days 应为非负整数，收到 {max_staleness_days!r}")
    _require_fields(prices, fields)
    cutoff = trading_date(as_of, "as_of")
    dates = pd.to_datetime(prices["date"])
    history = prices.assign(date=dates).loc[dates.lt(cutoff)].sort_values("date")
    result = pd.DataFrame(index=pd.Index(prices.symbol.unique(), name="symbol").sort_values())
    result["as_of"] = cutoff
    stale_count = 0
    missing = 0
    for field in fields:
        values = history[field]
        valid = values.notna()
        if pd.api.types.is_numeric_dtype(values):
            valid &= np.isfinite(values)
        latest = history.loc[valid].drop_duplicates("symbol", keep="last").set_index("symbol")
        source = latest["date"].reindex(result.index)
        age = (cutoff - source).dt.days
        stale = age.gt(max_staleness_days if max_staleness_days is not None else np.inf)
        result[field] = latest[field].reindex(result.index).mask(stale)
        result[f"{field}_date"] = source
        result[f"{field}_age_days"] = age
        result[f"{field}_stale"] = stale
        stale_count += int(stale.sum())
        missing += int(source.isna().sum())

    metrics = {
        "as_of": as_of,
        "n_symbols": len(result),
        "n_fields": len(fields),
        "stale_values": stale_count,
        "missing_values": missing,
    }
    return {"metrics": pd.DataFrame([metrics]), "asof_values": result.reset_index()}
