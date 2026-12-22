"""Market, portfolio, equity chart and risk studies."""

from __future__ import annotations

from dataclasses import asdict
from itertools import combinations

import pandas as pd
from pydantic import Field

from financial_core import portfolio, risk
from financial_core.metrics import evaluate
from financial_core.performance import baseline, drawdown
from financial_core.visualization import plot_risk_attribution, plot_series

from .datasets import Reference, Selection, Symbol, select
from .registry import Experiment, RESEARCH_REGISTRY


class Allocation(Selection):
    """Static, long-only decimal portfolio weights. The default is equal weights."""

    weights: dict[Symbol, float] | None = None


    def resolve(self, symbols: pd.Index) -> pd.Series:
        """Resolve the weight vector in market column order.

        Args:
            symbols: Requested return columns [assets].

        Returns:
            Fully invested, nonnegative weights [assets].
        """
        if self.weights is None:
            return pd.Series(1 / len(symbols), index=symbols)
        if set(self.weights) != set(symbols):
            raise ValueError("weights 必须恰好覆盖股票池中的每个标的")
        weights = pd.Series(self.weights, dtype=float).reindex(symbols)
        total = weights.sum()
        if weights.lt(0).any() or abs(total - 1) > 1e-9:
            raise ValueError("weights 必须非负且合计为 1")
        # Decimal representations of fractions such as 1/6 can exceed 100%
        # by a few parts in 10^10. Remove only the accepted rounding residue.
        return weights / total


class Optimization(Selection):
    """Constrained minimum-variance allocation."""

    max_weight: float = Field(default=1.0, gt=0, le=1)


def _summary(returns: pd.Series, call: Experiment) -> None:
    """Compute a fixed-weight series and preserve its daily inputs.

    Args:
        returns: Decimal returns [evaluation dates] on a common calendar.
        call: Task receiving scalar metrics, wealth history and chart.

    Returns:
        None. Every table is retained as evidence for review.
    """
    equity = (1 + returns).cumprod()
    curve = pd.DataFrame({
        "date": returns.index,
        "daily_return": returns.values,
        "equity": equity.values,
        "drawdown": drawdown(equity).values,
    })
    call.metrics.update(asdict(evaluate(returns)))
    call.tables["equity_curve"] = curve
    call.images["equity_plot"] = plot_series(curve, ["equity"], "Net asset value")
    call.warnings.append("采用每日恢复固定权重的毛收益，未扣调仓费用。")


@RESEARCH_REGISTRY.register("market", ("equity_curve", "equity_plot", "metrics"))
def analyze_stock(params: Selection, call: Experiment) -> str:
    """汇总单只股票的复权区间收益、波动率和最大回撤。

    Args:
        params: A one-symbol dataset or requested date range.
        call: Experiment receiving buy-and-hold metrics and daily evidence.

    Returns:
        Symbol and study description.
    """
    sample = select(params, call)
    if sample.prices["symbol"].nunique() != 1:
        raise ValueError("analyze_stock 只接受单个标的，多标的请用 analyze_market")
    tables = baseline(sample.prices, sample.start, sample.end)
    curve = tables.pop("equity")
    tables["equity_curve"] = curve
    call.collect(tables)
    symbol = curve["symbol"].iloc[0]
    call.images["equity_plot"] = plot_series(curve, ["equity"], f"{symbol} buy and hold")
    return f"已计算 {symbol} 复权持有表现"


@RESEARCH_REGISTRY.register("market", ("equity_curve", "equity_plot", "securities"))
def analyze_market(params: Selection, call: Experiment) -> str:
    """比较指定股票池的逐股表现、上涨家数及等权指数。

    Args:
        params: Stock universe and date range or a frozen dataset.
        call: Experiment receiving market breadth and per-stock evidence.

    Returns:
        Description of the equal-weight index.
    """
    matrix = select(params, call).returns(call)
    rows = [{"symbol": key, **asdict(evaluate(series))} for key, series in matrix.items()]
    table = pd.DataFrame(rows)
    call.tables["securities"] = table
    call.metrics.update({
        "n_symbols": len(table),
        "advancing": int(table["total_return"].gt(0).sum()),
        "median_return": float(table["total_return"].median()),
    })
    _summary(matrix.mean(axis=1), call)
    return f"已比较 {len(table)} 只证券的共同收益期表现"


@RESEARCH_REGISTRY.register("portfolio", ("weights",))
def optimize_portfolio(params: Optimization, call: Experiment) -> str:
    """按样本协方差估计非负、满仓、有单股上限的最小方差组合。

    Args:
        params: Training sample and individual asset cap.
        call: Experiment receiving the estimated weights.

    Returns:
        Description of the training-only optimization.
    """
    matrix = select(params, call).returns(call)
    weights = portfolio.optimize_portfolio(matrix, params.max_weight)
    call.tables["weights"] = weights.rename_axis("symbol").reset_index()
    call.metrics.update({
        "n_symbols": len(weights),
        "max_weight": float(weights.max()),
        "sample_volatility": risk.analyze_risk(matrix @ weights)["annual_volatility"],
    })
    call.warnings.append("权重及波动率均来自同一估计样本，未验证样本外表现。")
    return "已估计最小方差配置"


@RESEARCH_REGISTRY.register("portfolio", ("equity_curve", "weights", "equity_plot"))
def analyze_portfolio(params: Allocation, call: Experiment) -> str:
    """计算指定组合的固定权重毛收益、风险及每日净值。

    Args:
        params: Market sample and optional symbol weights.
        call: Experiment receiving a dated wealth curve.

    Returns:
        Number of assets held.
    """
    matrix = select(params, call).returns(call)
    weights = params.resolve(matrix.columns)
    call.tables["weights"] = weights.rename_axis("symbol").reset_index(name="weight")
    returns = matrix @ weights
    _summary(returns, call)
    call.metrics.update(risk.analyze_risk(returns))
    return f"已评估 {len(weights)} 只证券的固定权重组合"


@RESEARCH_REGISTRY.register("risk", ("risk", "daily_returns", "attribution"))
def analyze_risk(params: Allocation, call: Experiment) -> str:
    """计算组合历史波动、最大回撤、单日 95% VaR 和 CVaR。

    Args:
        params: Price input and optional fixed weights.
        call: Experiment receiving portfolio daily returns and risk statistics.

    Returns:
        Convention used for reported downside risk.
    """
    matrix = select(params, call).returns(call)
    weights = params.resolve(matrix.columns)
    returns = matrix @ weights
    call.metrics.update(risk.analyze_risk(returns))
    call.provenance["portfolio_weights"] = weights.to_dict()
    call.metrics["weight_hhi"] = float(weights.pow(2).sum())
    if len(weights) > 1:
        correlations = matrix.corr()
        pairs = [correlations.at[left, right] for left, right in combinations(weights.index, 2)]
        call.metrics["mean_pair_correlation"] = float(pd.Series(pairs).mean())
    if call.metrics["annual_volatility"] > 0:
        contributions = risk.risk_attribution(matrix, weights)
        call.tables["attribution"] = contributions
        if len(weights) <= 10:
            for row in contributions.itertuples():
                call.metrics[f"{row.symbol}_risk_share"] = row.risk_share
    call.tables["risk"] = pd.DataFrame([call.metrics])
    call.tables["daily_returns"] = returns.reset_index(name="daily_return")
    call.warnings.append("采用每日恢复固定权重的毛收益，未扣调仓费用。")
    policy = "等权" if params.weights is None else "固定权重"
    return f"已独立测量股票池{policy}组合风险，VaR 与 CVaR 按损失方向列示"


@RESEARCH_REGISTRY.register("risk", ("attribution", "risk_plot"))
def risk_attribution(params: Allocation, call: Experiment) -> str:
    """将组合年化波动分解为各资产的风险贡献和占比。

    Args:
        params: Market sample and optional symbol weights.
        call: Experiment receiving contributions by asset.

    Returns:
        Description of the volatility decomposition.
    """
    matrix = select(params, call).returns(call)
    weights = params.resolve(matrix.columns)
    table = risk.risk_attribution(matrix, weights)
    call.tables["attribution"] = table
    call.provenance["portfolio_weights"] = weights.to_dict()
    call.metrics.update({
        "n_days": len(matrix),
        "annual_volatility": float(table["risk_contribution"].sum()),
        "largest_contributor": table.loc[table["risk_share"].idxmax(), "symbol"],
        "largest_risk_share": float(table["risk_share"].max()),
    })
    if len(weights) <= 10:
        for row in table.itertuples():
            call.metrics[f"{row.symbol}_risk_share"] = row.risk_share
            call.metrics[f"{row.symbol}_risk_contribution"] = row.risk_contribution
    call.images["risk_plot"] = plot_risk_attribution(table)
    call.warnings.append("以每日恢复固定权重的毛收益估计样本协方差，未扣费用。")
    policy = "等权" if params.weights is None else "固定权重"
    return f"已独立分解股票池{policy}组合年化波动率，列示逐股贡献及占比"


@RESEARCH_REGISTRY.register("visualization", ("equity_plot",), requires=("equity_curve",))
def plot_equity(params: Reference, call: Experiment) -> str:
    """从已保存的净值表绘制策略和可用的同期基准。

    Args:
        params: Equity artifact reference.
        call: Read capability and PNG output.

    Returns:
        Description of the rendered plot.
    """
    frame = call.read(params.artifact_id, {"date"})
    columns = [name for name in ("equity", "benchmark_equity") if name in frame]
    if not columns:
        prefixes = ("MA_", "Momentum_", "Buy_and_hold", "cost_")
        columns = [name for name in frame if name.startswith(prefixes)]
    if not columns:
        raise ValueError("artifact_id 应指向 equity_curve 或 comparison_equity")
    call.images["equity_plot"] = plot_series(frame, columns, "Net asset value")
    return "已绘制净值曲线"
