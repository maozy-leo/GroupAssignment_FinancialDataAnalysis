"""Domain objects shared by notebook calculations, portfolio studies and adapters."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .features import trading_date


@dataclass(frozen=True)
class DataSnapshot:
    """Identity of an observed database revision, not a historical reconstruction."""

    version: str
    source: str
    start: str
    end: str
    n_days: int
    n_rows: int
    n_symbols: int
    size_bytes: int
    mtime_ns: int


@dataclass(frozen=True)
class Universe:
    """Historical membership, one row per observed date and symbol."""

    members: pd.DataFrame


    def on(self, date: str) -> list[str]:
        """Look up exact-day membership without backfilling future constituents.

        Args:
            date: Trading day in YYYY-MM-DD format.

        Returns:
            Ordered codes, empty on days absent from the snapshot.
        """
        mask = self.members["date"].eq(trading_date(date, "date"))
        return self.members.loc[mask, "symbol"].tolist()


@dataclass(frozen=True)
class MarketData:
    """Aligned adjusted marks and trading masks [days, assets] plus optional fields."""

    close: pd.DataFrame
    tradable: pd.DataFrame
    fundamentals: pd.DataFrame | None = None


    @property
    def returns(self) -> pd.DataFrame:
        """Simple returns [days, assets], missing until a prior mark is available."""
        return self.close.pct_change(fill_method=None)


@dataclass(frozen=True)
class FeatureMatrix:
    """Float64 signal inputs [days, assets], with NaN for insufficient history."""

    values: pd.DataFrame


    def __post_init__(self) -> None:
        values = self.values
        if values.empty or not values.columns.is_unique:
            raise ValueError("values 必须含有数据且标的列名唯一")
        if not values.index.is_unique or not values.index.is_monotonic_increasing:
            raise ValueError("values.index 必须严格递增")
        if np.isinf(values.to_numpy(dtype=float)).any():
            raise ValueError("values 不能含无穷值")


@dataclass(frozen=True)
class Signal(FeatureMatrix):
    """Long-only scores [decision days, assets]. NaN denotes missing warmup."""


@dataclass(frozen=True)
class PortfolioWeights(FeatureMatrix):
    """Unlevered pre-return positions [days, assets], with residual held in cash."""


    def __post_init__(self) -> None:
        super().__post_init__()
        weights = self.values
        if weights.isna().any().any() or weights.lt(0).any().any():
            raise ValueError("weights 必须为非负有限数值")
        if weights.sum(axis=1).gt(1 + 1e-10).any():
            raise ValueError("weights 每日合计不能大于 1")


@dataclass(frozen=True)
class StatisticalResult:
    """Scalar hypothesis test statistic with its p-value and observation count."""

    statistic: float
    p_value: float
    n_obs: int


@dataclass(frozen=True)
class PerformanceMetrics:
    """Compounded return, annualized statistics and peak-relative loss in decimals."""

    n_days: int
    total_return: float
    annual_return: float
    ann_vol: float | None
    max_drawdown: float
    sharpe: float | None
    calmar: float | None


@dataclass(frozen=True)
class BacktestResult:
    """Aggregate performance, daily NAVs and disaggregated portfolio records."""

    metrics: pd.DataFrame
    equity: pd.DataFrame
    positions: pd.DataFrame
    trades: pd.DataFrame
    segments: pd.DataFrame


    def tables(self) -> dict[str, pd.DataFrame]:
        """Return named evidence tables [observations, fields] without copying arrays."""
        return vars(self).copy()


@dataclass(frozen=True)
class BacktestConfig:
    """MA windows in sessions, one-way costs in bps and annual rate in decimals.

    An optional oos_start names the first out-of-sample session. Without it,
    round 70% of the actual scoring sessions into the in-sample section.
    """

    fast: int = 20
    slow: int = 120
    commission_bps: float = 3.0
    sell_tax_bps: float = 10.0
    slippage_bps: float = 2.0
    annual_risk_free_rate: float = 0.02
    oos_start: str | None = None
    strategy: Literal["moving_average_cross", "momentum", "buy_and_hold"] = "moving_average_cross"
    lookback: int = 20
    rebalance: Literal["daily", "weekly", "monthly"] = "daily"
    max_weight: float = 1.0


    def __post_init__(self) -> None:
        """Reject inverted windows, invalid costs and malformed split dates."""
        if (
            type(self.fast) is not int
            or type(self.slow) is not int
            or not 2 <= self.fast < self.slow <= 1000
            or self.fast > 500
        ):
            raise ValueError(
                f"均线需满足 2 ≤ fast ≤ 500 且 fast < slow ≤ 1000，"
                f"收到 {self.fast!r}, {self.slow!r}"
            )

        limits = {
            "commission_bps": 500,
            "sell_tax_bps": 500,
            "slippage_bps": 500,
            "annual_risk_free_rate": 0.2,
        }
        for name, limit in limits.items():
            value = getattr(self, name)
            if type(value) not in (float, int) or not 0 <= value <= limit:
                raise ValueError(f"{name} 应为 [0, {limit}] 内的数值，收到 {value!r}")
        if self.oos_start is not None:
            trading_date(self.oos_start, "oos_start")

        if self.strategy not in {"moving_average_cross", "momentum", "buy_and_hold"}:
            raise ValueError(f"不支持 strategy={self.strategy!r}")
        if self.rebalance not in {"daily", "weekly", "monthly"}:
            raise ValueError(f"rebalance 应为 daily、weekly 或 monthly，收到 {self.rebalance!r}")
        if type(self.lookback) is not int or self.lookback < 1:
            raise ValueError(f"lookback 应为正整数，收到 {self.lookback!r}")
        if type(self.max_weight) not in (int, float) or not 0 < self.max_weight <= 1:
            raise ValueError(f"max_weight 应在 (0, 1] 内，收到 {self.max_weight!r}")
