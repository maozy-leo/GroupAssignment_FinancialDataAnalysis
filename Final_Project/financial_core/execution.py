"""Daily execution under fixed linear costs, cash limits and trading halts."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .types import BacktestConfig, PortfolioWeights


@dataclass(frozen=True)
class Executions:
    """Realized pre-return positions and signed trade sizes [days, assets]."""

    held: pd.DataFrame
    trades: pd.DataFrame
    fees: pd.DataFrame


def _orders(days: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    if frequency == "daily":
        return np.ones(len(days), dtype=bool)
    periods = days.to_period("W-FRI" if frequency == "weekly" else "M")
    return ~periods.duplicated()


def execute(
    targets: PortfolioWeights,
    returns: pd.DataFrame,
    tradable: pd.DataFrame,
    config: BacktestConfig,
    hold: bool = False,
) -> Executions:
    """Execute lagged targets and carry drifting positions between rebalances.

    Args:
        targets: Already delayed target weights [scoring days, assets].
        returns: Aligned simple returns [scoring days, assets].
        tradable: Aligned trading masks [scoring days, assets].
        config: Rebalancing schedule, commission, sell tax and slippage.
        hold: Enter each asset at its first tradable session using its reserved
            portion of initial capital, then allow holdings to drift.

    Returns:
        Executed weights, changes and fee fractions [scoring days, assets].
        Costs are deducted from portfolio returns, independently of gross drift.
    """
    planned = targets.values
    if not planned.index.equals(returns.index) or not planned.columns.equals(returns.columns):
        raise ValueError("returns 的日期和证券必须对齐 targets")
    if not tradable.index.equals(returns.index) or not tradable.columns.equals(returns.columns):
        raise ValueError("tradable 的日期和证券必须对齐 returns")
    if not tradable.isin([True, False]).all().all():
        raise ValueError("tradable 只能包含 0、1 或布尔值")
    changes = returns.to_numpy(dtype=float)
    if not np.isfinite(changes).all() or (changes <= -1).any():
        raise ValueError("returns 必须为有限且大于 -1 的日收益")

    # Time is recursive because drift and halted positions consume tomorrow's
    # budget. Each update is a vector over the full universe.
    desired = planned.to_numpy(dtype=float)
    available = tradable.to_numpy(dtype=bool)
    rebalance = _orders(planned.index, config.rebalance)
    held = np.zeros_like(desired)
    trades = np.zeros_like(desired)
    prior = np.zeros(desired.shape[1])
    pending = np.ones_like(prior, dtype=bool)
    reserved = desired[0].copy()
    for day, daily_returns in enumerate(changes):
        can_trade = available[day] & (pending if hold else rebalance[day])
        locked = np.where(can_trade, 0.0, prior)
        requested = np.where(can_trade, reserved if hold else desired[day], 0.0)
        capacity = max(0.0, 1 - locked.sum())
        if requested.sum() > capacity:
            requested *= capacity / requested.sum()
        held[day] = locked + requested
        trades[day] = held[day] - prior
        gross = 1 + held[day] @ daily_returns
        prior = held[day] * (1 + daily_returns) / gross
        if hold:
            # Uninvested sleeves remain fixed cash amounts until their first
            # fill. Their relative weights change with the rest of the book.
            pending &= ~can_trade
            reserved = np.where(pending, reserved / gross, 0.0)

    delta = pd.DataFrame(trades, index=planned.index, columns=planned.columns)
    fees = delta.abs() * (config.commission_bps + config.slippage_bps)
    fees += (-delta).clip(lower=0) * config.sell_tax_bps
    positions = pd.DataFrame(held, index=planned.index, columns=planned.columns)
    return Executions(positions, delta, fees / 10_000)
