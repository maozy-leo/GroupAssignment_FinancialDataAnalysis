"""Long-only mean-variance optimization and fee-aware walk-forward allocations."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import LinearConstraint, brentq, linprog, minimize

from .performance import TRADING_DAYS, performance
from .risk import risk_attribution


Vector = NDArray[np.float64]
TOLERANCE = 1e-8


@dataclass(frozen=True)
class WeightLimits:
    """Decimal bounds on each stock and aggregate caps on possibly overlapping groups."""

    min_weight: float = 0.0
    max_weight: float = 1.0
    group_caps: tuple[tuple[tuple[str, ...], float], ...] = ()


    def inequalities(self, symbols: pd.Index) -> tuple[Vector, Vector]:
        """Validate limits and align each named basket with the covariance matrix.

        Args:
            symbols: Unique stock identifiers [assets] in return-column order.

        Returns:
            A float64 exposure matrix [groups, assets] and caps [groups].
        """
        if not 0 <= self.min_weight <= self.max_weight <= 1:
            raise ValueError("权重边界应满足 0 ≤ min_weight ≤ max_weight ≤ 1")
        if len(symbols) * self.min_weight > 1 + 1e-12 or (
            len(symbols) * self.max_weight < 1 - 1e-12
        ):
            raise ValueError(f"{len(symbols)} 个标的在给定单股上下限下无法满仓")

        exposures = np.zeros((len(self.group_caps), len(symbols)))
        caps = np.empty(len(self.group_caps))
        for row, (members, cap) in enumerate(self.group_caps):
            if not members or len(set(members)) != len(members) or not 0 <= cap <= 1:
                raise ValueError("group_caps 成员须非空且不重复，cap 应在 [0, 1] 内")
            unknown = set(members).difference(symbols)
            if unknown:
                raise ValueError(f"group_caps 含股票池外证券 {sorted(unknown)}")
            exposures[row] = symbols.isin(members)
            caps[row] = cap
        return exposures, caps


class MeanVariance:
    """Fit one training sample, then solve multiple convex portfolio problems."""

    def __init__(self, returns: pd.DataFrame, limits: WeightLimits) -> None:
        """Estimate arithmetic means and the sample covariance using daily returns.

        Args:
            returns: Complete simple returns [training days, assets] in decimals.
            limits: Long-only target bounds and optional basket limits.

        Returns:
            None. Estimates use 252 trading days per year.
        """
        if len(returns) < 2 or len(returns.columns) < 2 or not returns.columns.is_unique:
            raise ValueError("returns 至少需两日收益且包含两个以上不重复标的")
        values = returns.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= -1).any():
            raise ValueError("returns 必须是有限且大于 -1 的日收益率")

        self.symbols = returns.columns
        self.means: Vector = values.mean(axis=0) * TRADING_DAYS
        # Float64 [assets, assets]. Sample covariance can be singular.
        self.covariance = np.cov(values, rowvar=False) * TRADING_DAYS
        self.bounds = [(limits.min_weight, limits.max_weight)] * len(self.symbols)
        self.exposures, self.caps = limits.inequalities(self.symbols)
        self.budget = np.ones(len(self.symbols))


    @cached_property
    def _maximum_weights(self) -> Vector:
        """Find a feasible starting point at the upper end of the return range."""
        result = linprog(
            -self.means,
            A_ub=self.exposures,
            b_ub=self.caps,
            A_eq=self.budget[None, :],
            b_eq=[1.0],
            bounds=self.bounds,
            method="highs",
        )
        if not result.success:
            raise ValueError("给定单股上下限和 group_caps 后无法找到满仓解")
        return result.x


    @property
    def maximum_return(self) -> float:
        """Highest attainable annual arithmetic return under the weight limits."""
        return float(self.means @ self._maximum_weights)


    def solve(
        self,
        target_return: float | None = None,
        risk_aversion: float | None = None,
    ) -> pd.Series:
        """Minimize variance or maximize mean minus half risk aversion times variance.

        Args:
            target_return: Optional lower bound on annual arithmetic mean, in decimals.
            risk_aversion: Positive quadratic utility coefficient. None ignores mean
                in the objective, while any supplied return floor still applies.

        Returns:
            Portfolio weights [assets], indexed by symbol, summing to one.
        """
        constraints = [LinearConstraint(self.budget, 1.0, 1.0)]
        if len(self.caps):
            constraints.append(LinearConstraint(self.exposures, -np.inf, self.caps))
        if target_return is not None:
            if not np.isfinite(target_return) or target_return > self.maximum_return + 1e-10:
                raise ValueError(
                    f"target_return={target_return} 不可行，当前约束下最高年化均值"
                    f"为 {self.maximum_return:.8f}"
                )
            constraints.append(LinearConstraint(self.means, target_return, np.inf))

        reward = np.zeros(len(self.symbols))
        if risk_aversion is not None:
            if not np.isfinite(risk_aversion) or risk_aversion <= 0:
                raise ValueError("risk_aversion 必须为有限正数")
            reward = self.means / risk_aversion

        # Keep gradients well scaled even on low-volatility training windows.
        scale = max(np.abs(self.covariance).max(), np.abs(reward).max(), 1e-15)
        result = minimize(
            lambda w: (0.5 * w @ self.covariance @ w - w @ reward) / scale,
            self._maximum_weights.copy(),
            jac=lambda w: (self.covariance @ w - reward) / scale,
            method="SLSQP",
            bounds=self.bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if not result.success:
            raise ValueError(f"均值方差求解失败，{result.message}")

        weights = result.x
        lower, upper = self.bounds[0]
        if (
            not np.isfinite(weights).all()
            or abs(weights.sum() - 1) > TOLERANCE
            or weights.min() < lower - TOLERANCE
            or weights.max() > upper + TOLERANCE
            or (self.exposures @ weights > self.caps + TOLERANCE).any()
            or (target_return is not None and self.means @ weights < target_return - TOLERANCE)
        ):
            raise ValueError("均值方差解未通过满仓、权重或收益约束复核")
        return pd.Series(weights, index=self.symbols, name="weight")


    def frontier(self, points: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Trace the upper efficient branch, including both feasible endpoints.

        Args:
            points: Requested number of linearly spaced annual return floors, ≥ 2.

        Returns:
            Moments [points, fields] and long-form weights [points × assets, fields].
            If all feasible upside from minimum variance is zero, return one point.
        """
        if type(points) is not int or points < 2:
            raise ValueError("points 必须是至少为 2 的整数")
        minimum = self.solve()
        start = float(self.means @ minimum)
        count = 1 if self.maximum_return - start <= TOLERANCE else points
        moments: list[dict] = []
        allocations: list[pd.DataFrame] = []
        for point, floor in enumerate(np.linspace(start, self.maximum_return, count)):
            weights = minimum if point == 0 else self.solve(float(floor))
            values = weights.to_numpy()
            variance = float(values @ self.covariance @ values)
            moments.append({
                "point": point,
                "target_return": float(floor),
                "expected_return": float(self.means @ values),
                "ann_vol": np.sqrt(max(variance, 0)),
                "max_weight": weights.max(),
            })
            allocations.append(pd.DataFrame({
                "point": point,
                "symbol": self.symbols,
                "weight": values,
            }))
        return pd.DataFrame(moments), pd.concat(allocations, ignore_index=True)


@dataclass(frozen=True)
class RollingPolicy:
    """Window lengths in sessions, utility coefficient and cost per traded notional."""

    lookback: int
    rebalance_days: int
    risk_aversion: float
    cost_bps: float


    def __post_init__(self) -> None:
        if type(self.lookback) is not int or self.lookback < 2:
            raise ValueError("lookback 至少为 2 个交易日")
        if type(self.rebalance_days) is not int or self.rebalance_days < 1:
            raise ValueError("rebalance_days 必须为正整数")
        if not 0 <= self.cost_bps < 10000:
            raise ValueError("cost_bps 应在 [0, 10000) 内")


def _traded_fraction(before: Vector, target: Vector, rate: float) -> float:
    """Solve for total purchases plus sales relative to pre-trade wealth.

    Args:
        before: Float64 weights [assets] after drift, all zero before inception.
        target: Float64 target weights [assets] relative to post-fee wealth.
        rate: Fee per unit of traded notional, charged on both buys and sells.

    Returns:
        Traded fraction. Fees reduce cash available for purchases.
    """
    def residual(volume: float) -> float:
        return float(volume - np.abs((1 - rate * volume) * target - before).sum())

    return brentq(residual, 0.0, 2.0 + TOLERANCE)


def _hold_period(
    returns: pd.DataFrame,
    target: pd.Series,
    before: Vector,
    rate: float,
) -> tuple[pd.DataFrame, Vector]:
    """Pay the rebalance fee once and let holdings drift between trades.

    Args:
        returns: Asset returns [holding days, assets], starting after execution.
        target: Weights [assets] at the execution close.
        before: Pre-trade weights [assets], float64.
        rate: Cost per unit of bought or sold notional.

    Returns:
        Daily records [holding days, fields] and ending weights [assets], float64.
    """
    traded = _traded_fraction(before, target.to_numpy(), rate)
    positions = (1 + returns.to_numpy()).cumprod(axis=0) * target.to_numpy()
    wealth = positions.sum(axis=1)
    gross = wealth / np.r_[1.0, wealth[:-1]] - 1
    volumes = np.zeros(len(returns))
    volumes[0] = traded
    fees = volumes * rate
    records = pd.DataFrame({
        "date": returns.index,
        "gross_return": gross,
        "turnover": volumes,
        "cost": fees,
        "net_return": (1 - fees) * (1 + gross) - 1,
    })
    return records, positions[-1] / wealth[-1]


def rolling_comparison(
    returns: pd.DataFrame,
    tradable: pd.DataFrame,
    oos_start: pd.Timestamp,
    limits: WeightLimits,
    policy: RollingPolicy,
) -> dict[str, pd.DataFrame]:
    """Re-estimate constrained portfolios and evaluate against periodic equal weights.

    Args:
        returns: Daily decimal returns [days, assets] including training history.
        tradable: Tradability masks [days, assets] on the same dates and symbols.
        oos_start: First permissible out-of-sample return date.
        limits: Target-weight bounds for both optimized portfolios.
        policy: Sampling, rebalancing, utility and proportional fee assumptions.

    Returns:
        Per-variant summary, daily ledger, wide net NAV, and rebalance weights
        with ex-ante Euler risk contributions. A return at t uses the trade at
        t−1 close and the training window ending at t−2 close.
    """
    if not returns.index.is_monotonic_increasing or not returns.index.is_unique:
        raise ValueError("returns.index 应为严格递增的交易日")
    if not returns.index.equals(tradable.index) or not returns.columns.equals(tradable.columns):
        raise ValueError("tradable 应逐日逐股对齐 returns")
    start = returns.index.searchsorted(oos_start)
    if start <= policy.lookback or len(returns) - start < 2:
        raise ValueError(
            f"oos_start 前需至少 {policy.lookback + 1} 日，样本外需至少 2 日，"
            f"实际分别为 {start}、{len(returns) - start} 日"
        )
    window = returns.iloc[start - policy.lookback - 1:].to_numpy(dtype=float)
    if not np.isfinite(window).all() or (window <= -1).any():
        raise ValueError("滚动区间需连续完整且大于 -1 的日收益，不能跳过缺失股票日")

    previous: dict[str, Vector] = {}
    history: list[pd.DataFrame] = []
    ledgers: list[pd.DataFrame] = []
    for first in range(start, len(returns), policy.rebalance_days):
        execution_date = returns.index[first - 1]
        if not tradable.iloc[first - 1].eq(True).fillna(False).all():
            raise ValueError(f"{execution_date.date()} 存在不可交易股票，无法执行整组调仓")
        training = returns.iloc[first - policy.lookback - 1:first - 1]
        holding = returns.iloc[first:first + policy.rebalance_days]
        model = MeanVariance(training, limits)
        targets = {
            "mean_variance": model.solve(risk_aversion=policy.risk_aversion),
            "min_variance": model.solve(),
            "equal_weight": pd.Series(1 / len(returns.columns), index=returns.columns),
        }
        for variant, target in targets.items():
            before = previous.get(variant, np.zeros(len(target)))
            daily, previous[variant] = _hold_period(
                holding,
                target,
                before,
                policy.cost_bps / 10000,
            )
            ledgers.append(daily.assign(variant=variant))
            parts = risk_attribution(training, target)
            history.append(parts.assign(
                variant=variant,
                train_start=training.index[0],
                train_end=training.index[-1],
                trade_date=execution_date,
                first_return=holding.index[0],
                pre_trade_weight=before,
            ))

    ledger = pd.concat(ledgers, ignore_index=True)
    summaries: list[dict] = []
    for variant, records in ledger.groupby("variant", sort=False):
        summaries.append({
            "variant": variant,
            **performance(records["net_return"]),
            "turnover_total": records["turnover"].sum(),
            "cost_total": records["cost"].sum(),
        })
    net = ledger.pivot(index="date", columns="variant", values="net_return")
    return {
        "comparison": pd.DataFrame(summaries),
        "comparison_equity": (1 + net).cumprod().reset_index(),
        "daily_returns": ledger,
        "weights": pd.concat(history, ignore_index=True),
    }
