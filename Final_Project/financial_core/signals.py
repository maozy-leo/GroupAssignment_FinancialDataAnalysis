"""Signal generation on decision-day data, before any execution delay."""

import pandas as pd

from .features import returns, trend_signal
from .types import BacktestConfig, MarketData, Signal


def generate_signal(market: MarketData, config: BacktestConfig) -> Signal:
    """Compute long/cash decisions from observed adjusted closes only.

    Args:
        market: Adjusted marks and trading masks [days, assets].
        config: Window lengths in sessions and registered strategy name.

    Returns:
        Scores [days, assets], unavailable until the full window is observed.
    """
    close = market.close
    if config.strategy == "moving_average_cross":
        return Signal(trend_signal(close, config.fast, config.slow))
    if config.strategy == "momentum":
        change = returns(close, config.lookback)
        return Signal(change.gt(0).astype(float).where(change.notna()))
    return Signal(close.notna().astype(float).where(close.notna()))


def custom_signal(signal: pd.DataFrame, market: MarketData) -> Signal:
    """Align custom nonnegative decision scores without an implicit forward fill.

    Args:
        signal: Long table [decisions, fields] with date, symbol and value.
        market: Permitted dates and assets [days, assets].

    Returns:
        Scores [days, assets]. Missing decisions stay missing for validation.
    """
    if not {"date", "symbol", "value"} <= set(signal):
        raise ValueError("signal 需要 date、symbol、value")
    if not signal["symbol"].isin(market.close.columns).all():
        raise ValueError("signal.symbol 包含股票池以外的证券")
    values = signal.assign(date=pd.to_datetime(signal["date"]))
    scores = values.pivot(index="date", columns="symbol", values="value")
    return Signal(scores.astype(float).reindex_like(market.close))
