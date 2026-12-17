"""Agent tools for constrained allocation, efficient frontiers and rolling tests."""

from __future__ import annotations

import pandas as pd
from pydantic import Field, field_validator

from financial_core import constrained_portfolio as portfolio
from financial_core.data import market_panel
from financial_core.features import trading_date
from financial_core.performance import TRADING_DAYS
from financial_core.risk import risk_attribution
from financial_core.visualization import plot_risk_attribution, plot_series

from .contracts import StrictModel
from .datasets import Day, Selection, Universe, select
from .registry import Experiment, RESEARCH_REGISTRY, require_samples


class GroupCap(StrictModel):
    """One basket with an explicit list of stocks and its aggregate weight cap."""

    symbols: Universe
    cap: float = Field(ge=0, le=1)


class AllocationLimits(Selection):
    """A fully invested, long-only stock universe with decimal target bounds."""

    min_weight: float = Field(default=0.0, ge=0, le=1)
    max_weight: float = Field(default=1.0, gt=0, le=1)
    group_caps: list[GroupCap] = Field(
        default_factory=list,
        max_length=100,
        description="分组上限，每组给出 symbols 和 cap，可交叉或单独限制某只股票",
    )


    def limits(self) -> portfolio.WeightLimits:
        """Map validated JSON baskets to immutable optimization constraints."""
        return portfolio.WeightLimits(
            self.min_weight,
            self.max_weight,
            tuple((tuple(group.symbols), group.cap) for group in self.group_caps),
        )


class MeanVarianceRequest(AllocationLimits):
    """Specify a return floor, or a preference for return relative to variance."""

    target_return: float | None = Field(default=None, description="年化算术平均收益率下限，如 0.08")
    risk_aversion: float | None = Field(
        default=None,
        gt=0,
        description="指定正值时最大化均值减半倍风险厌恶系数乘方差，省略则最小化方差",
    )


class FrontierRequest(AllocationLimits):
    """An equally spaced grid of feasible sample return floors."""

    points: int = Field(default=21, ge=2, le=101)


class RollingRequest(AllocationLimits):
    """Re-estimate with a moving window and a one-close implementation lag."""

    oos_start: Day = Field(description="样本外首个收益日下界，此前需 lookback + 1 个交易日")
    lookback: int = Field(default=252, ge=2, le=2000)
    rebalance_days: int = Field(default=21, ge=1, le=1000)
    cost_bps: float = Field(
        default=10.0,
        ge=0,
        le=500,
        description="买卖均按成交额收取的基点",
    )
    risk_aversion: float = Field(default=5.0, gt=0)


    @field_validator("oos_start")
    @classmethod
    def validate_cutoff(cls, value: str) -> str:
        trading_date(value, "oos_start")
        return value


def _estimate(
    params: AllocationLimits,
    call: Experiment,
) -> tuple[pd.DataFrame, portfolio.MeanVariance]:
    """Fit common sample estimates once, recording their exact historical scope.

    Args:
        params: Universe, data window and asset limits.
        call: Experiment retaining sample provenance.

    Returns:
        Decimal daily returns [days, assets] and the corresponding fitted optimizer.
    """
    returns = select(params, call).returns(call)
    require_samples(len(returns.columns), 2, "配置标的")
    call.metrics.update(n_symbols=returns.shape[1], n_days=len(returns))
    call.provenance.update(
        annualization_days=TRADING_DAYS,
        methodology="共同收益日的算术均值和样本协方差年化，满仓做多，分组可以重叠",
    )
    call.warnings.append("收益和风险均为样本内估计，收益下限仅约束历史年化算术均值。")
    return returns, portfolio.MeanVariance(returns, params.limits())


@RESEARCH_REGISTRY.register(
    "portfolio",
    ("weights", "risk_plot"),
    capabilities=("mean_variance", "target_return", "group_caps", "risk_decomposition"),
)
def optimize_mean_variance(params: MeanVarianceRequest, call: Experiment) -> str:
    """指定股票、单股上下限及分组上限，按收益下限求最小方差或按风险厌恶优化均值方差效用。

    Args:
        params: Training prices, constraints and optional utility preferences.
        call: Experiment receiving weights and training-window Euler risk shares.

    Returns:
        Description of the selected objective and attribution.
    """
    returns, model = _estimate(params, call)
    weights = model.solve(params.target_return, params.risk_aversion)
    parts = risk_attribution(returns, weights)
    call.tables["weights"] = parts
    call.images["risk_plot"] = plot_risk_attribution(parts)
    call.provenance["portfolio_weights"] = weights.to_dict()
    call.metrics.update({
        "expected_return": float(model.means @ weights),
        "ann_vol": float(parts["risk_contribution"].sum()),
        "max_weight": float(weights.max()),
        "largest_contributor": parts.loc[parts["risk_share"].idxmax(), "symbol"],
        "largest_risk_share": float(parts["risk_share"].max()),
    })
    if len(weights) <= 10:
        for row in parts.itertuples():
            call.metrics[f"{row.symbol}_weight"] = row.weight
            call.metrics[f"{row.symbol}_risk_share"] = row.risk_share
    objective = "最小方差" if params.risk_aversion is None else "最大均值方差效用"
    return f"已在指定约束下求得{objective}组合并分解各股样本内波动贡献"


@RESEARCH_REGISTRY.register(
    "portfolio",
    ("frontier", "weights"),
    capabilities=("efficient_frontier", "minimum_variance", "group_caps"),
)
def efficient_frontier(params: FrontierRequest, call: Experiment) -> str:
    """在单股和分组约束下，从最小方差组合到最高可达样本均值逐点求有效前沿和权重。

    Args:
        params: Training data, weight constraints and requested grid size.
        call: Experiment receiving moments and weights for every frontier point.

    Returns:
        Number of distinct return floors examined.
    """
    _, model = _estimate(params, call)
    frontier, weights = model.frontier(params.points)
    call.tables.update(frontier=frontier, weights=weights)
    call.metrics.update({
        "n_points": len(frontier),
        "min_variance_return": float(frontier["expected_return"].iloc[0]),
        "min_variance_ann_vol": float(frontier["ann_vol"].iloc[0]),
        "maximum_return": model.maximum_return,
        "maximum_return_ann_vol": float(frontier["ann_vol"].iloc[-1]),
    })
    if len(frontier) == 1:
        call.warnings.append("最小方差组合已达到可行最高均值，前沿缩为一点。")
    return f"已求解有效前沿的 {len(frontier)} 个收益门槛和对应权重"


@RESEARCH_REGISTRY.register(
    "portfolio",
    ("comparison", "comparison_equity", "daily_returns", "weights", "comparison_plot"),
    capabilities=("walk_forward", "mean_variance", "minimum_variance", "transaction_cost"),
    components=("optimize_mean_variance",),
)
def rolling_allocation(params: RollingRequest, call: Experiment) -> str:
    """样本外滚动比较均值方差效用、最小方差和等权，含持仓漂移、双边费用及调仓时的风险贡献。

    Args:
        params: Training and testing scope, implementation schedule and costs.
        call: Experiment retaining execution dates, net wealth and ledger.

    Returns:
        Description of actual out-of-sample coverage and comparison variants.
    """
    sample = select(params, call)
    market = market_panel(sample.prices)
    returns = market.returns.loc[sample.start:sample.end]
    require_samples(len(returns.columns), 2, "配置标的")
    cutoff = pd.Timestamp(params.oos_start)
    start = int(returns.index.searchsorted(cutoff))
    require_samples(start, params.lookback + 1, "样本外开始前的训练和执行交易日")
    require_samples(len(returns) - start, 2, "样本外交易日")
    policy = portfolio.RollingPolicy(
        lookback=params.lookback,
        rebalance_days=params.rebalance_days,
        risk_aversion=params.risk_aversion,
        cost_bps=params.cost_bps,
    )
    tables = portfolio.rolling_comparison(
        returns,
        market.tradable.loc[returns.index],
        cutoff,
        params.limits(),
        policy,
    )
    call.tables.update(tables)
    comparison = tables["comparison"]
    call.images["comparison_plot"] = plot_series(
        tables["comparison_equity"],
        comparison["variant"].tolist(),
        "Walk-forward portfolios  |  Net asset value",
    )
    call.metrics.update({
        "oos_days": len(returns) - start,
        "n_rebalances": tables["weights"]["trade_date"].nunique(),
        "n_symbols": len(returns.columns),
    })
    fields = ("total_return", "ann_vol", "max_drawdown", "turnover_total", "cost_total", "sharpe")
    for row in comparison.itertuples():
        call.metrics.update({f"{row.variant}_{key}": getattr(row, key) for key in fields})
    call.provenance.update({
        "oos_start": returns.index[start].date().isoformat(),
        "oos_end": returns.index[-1].date().isoformat(),
        "annualization_days": TRADING_DAYS,
        "return_basis": "net",
        "methodology": (
            "T-2 收盘结束训练，T-1 收盘成交，从 T 日计净收益。"
            "初始现金建仓，按买卖总额计费，调仓间持仓漂移。风险贡献按各训练期估算。"
        ),
    })
    call.warnings.append(
        "仅优化组目标权重受限，等权为独立对照。假设按复权收盘价成交，未模拟涨跌停、"
        "冲击和整手限制。累计费用率为逐次费率之和，期末持仓未卖出。"
    )
    return f"已比较三组配置策略的 {len(returns) - start} 个样本外交易日净表现"
