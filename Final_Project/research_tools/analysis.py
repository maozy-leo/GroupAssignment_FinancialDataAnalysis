"""Atomic market, portfolio, factor, prediction, event and visualization studies."""

from __future__ import annotations

from dataclasses import asdict
from itertools import combinations
from typing import Annotated, Literal, Self

import pandas as pd
from pydantic import Field, model_validator

from financial_core import did_diagnostics, portfolio, risk
from financial_core.data import date_range
from financial_core.events import study_st
from financial_core.features import compare_factor_horizons, factor_analysis, summarize_factor_days
from financial_core.metrics import evaluate
from financial_core.performance import baseline, drawdown
from financial_core.prediction import evaluate_predictions, predict
from financial_core.visualization import plot_factor_horizons, plot_risk_attribution, plot_series

from .contracts import StrictModel, Tables
from .datasets import Day, Reference, Sample, Selection, Symbol, Universe, select
from .registry import Experiment, Identifier, RESEARCH_REGISTRY, require_samples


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


Factor = Literal["momentum", "low_volatility"]


class FactorSettings(Selection):
    """Rolling lookback, future return interval and cross-sectional bucket count."""

    lookback: int = Field(default=20, ge=2, le=1000)
    horizon: int = Field(default=1, ge=1, le=120)
    groups: int | None = Field(default=None, ge=2, le=20)


class FactorRequest(FactorSettings):
    """One cross-sectional ranking signal."""

    factor: Factor = "momentum"


class FactorComparison(FactorSettings):
    """Compare both signals at one legacy horizon or across a list of horizons."""

    horizons: list[Annotated[int, Field(ge=1, le=120)]] | None = Field(
        default=None,
        min_length=1,
        max_length=12,
        description="互异的未来交易日数，例如 [1,5,10]，与 horizon 互斥。",
    )
    include_composite: bool = Field(
        default=False,
        description="仅搭配 horizons，额外检验动量与低波动日截面 z 分数的等权复合因子。",
    )


    @model_validator(mode="after")
    def check_horizons(self) -> Self:
        """Reject duplicate or conflicting future return windows."""
        if self.include_composite and self.horizons is None:
            raise ValueError("include_composite=True 需要提供 horizons 列表")
        if self.horizons is not None:
            if "horizon" in self.model_fields_set:
                raise ValueError("horizon 与 horizons 不能同时指定")
            if len(self.horizons) != len(set(self.horizons)):
                raise ValueError(f"horizons 不能重复，收到 {self.horizons}")
        return self


def _factor(sample: Sample, params: FactorSettings, factor: Factor) -> Tables:
    """Calculate point-in-time factor rankings and bounded future labels.

    Args:
        sample: Quote history and evaluation dates.
        params: Common window and bucket definitions.
        factor: Momentum or negative trailing volatility.

    Returns:
        One-row metrics, daily ICs and ranked stock-level outcomes.
    """
    count = sample.prices["symbol"].nunique()
    require_samples(count, params.groups or 2, "截面标的数")
    return factor_analysis(
        sample.prices,
        sample.start,
        sample.end,
        factor=factor,
        lookback=params.lookback,
        horizon=params.horizon,
        groups=params.groups or min(3, count),
    )


def _factor_sample(params: FactorSettings, call: Experiment) -> Sample:
    """Select common dates and flag weaknesses affecting factor interpretation.

    Args:
        params: Cross-sectional horizon and sample definition.
        call: Experiment receiving small-sample and overlap warnings.

    Returns:
        Quotes with the requested signal history and bounded scoring period.
    """
    sample = select(params, call, params.lookback)
    count = sample.prices["symbol"].nunique()
    if count <= 10:
        call.warnings.append(f"仅 {count} 只标的，截面相关和分组收益易受个股噪声影响。")
    periods = params.horizons if isinstance(params, FactorComparison) else None
    if max(periods or [params.horizon]) > 1:
        call.warnings.append("多日前瞻收益窗口重叠，逐日结果可能序列相关，有效天数不等于独立样本数。")
    call.warnings.append(
        "按当日收盘信号从低到高分组，未来各期限的复权毛收益先在组内等权，再跨有效日取均值。"
        "spread 为最高组减最低组，未扣费用，不代表可实现的交易收益。"
    )
    return sample


@RESEARCH_REGISTRY.register(
    "factor",
    ("metrics", "factor_daily", "factor", "factor_plot"),
    capabilities=("calculate_ic", "calculate_rank_ic", "quantile_returns"),
)
def analyze_factor(params: FactorRequest, call: Experiment) -> str:
    """分析动量或低波动因子的日均 IC、秩相关及高低组毛收益差。

    Args:
        params: Factor specification and frozen or explicit price input.
        call: Experiment receiving daily and cross-sectional evidence.

    Returns:
        Brief description of the tested factor.
    """
    sample = _factor_sample(params, call)
    tables = _factor(sample, params, params.factor)
    call.collect(tables)
    call.images["factor_plot"] = plot_series(
        tables["factor_daily"],
        ["ic", "rank_ic"],
        f"{params.factor} IC",
    )
    return f"已检验 {params.factor} 截面预测能力"


def _single_horizon_evidence(daily: pd.DataFrame, call: Experiment) -> None:
    """Retain the original wide daily fields for callers using scalar horizon.

    Args:
        daily: Aligned factor results [factor × eligible day, fields].
        call: Evidence receiving the legacy field names and daily plot.

    Returns:
        None. Publishes the original one-horizon output contract.
    """
    metrics = daily.drop(columns=["label_date", "horizon"])
    frames = [
        frame.set_index("date").drop(columns="factor").add_prefix(f"{name}_")
        for name, frame in metrics.groupby("factor", sort=False)
    ]
    wide = pd.concat(frames, axis=1)
    call.metrics.update(wide.mean().to_dict())
    call.metrics["n_days"] = len(wide)
    call.tables["factor_comparison"] = pd.DataFrame([call.metrics])
    call.tables["factor_daily"] = wide.reset_index()
    call.images["factor_plot"] = plot_series(
        call.tables["factor_daily"],
        ["momentum_rank_ic", "low_volatility_rank_ic"],
        "Daily rank IC",
    )


@RESEARCH_REGISTRY.register(
    "factor",
    ("factor_comparison", "factor_daily", "factor", "factor_plot"),
    capabilities=("multi_horizon_ic", "quantile_returns"),
    components=("analyze_factor",),
)
def compare_factors(params: FactorComparison, call: Experiment) -> str:
    """按 horizons 比较动量、低波动和可选等权复合因子的 IC、Rank IC、有效天数、分组毛收益并画图。

    Args:
        params: Shared scope, historical lookback and forward trading horizons.
        call: Experiment receiving daily and stock-level observations, plus PNG.

    Returns:
        Methodology of the aligned factor comparison.
    """
    sample = _factor_sample(params, call)
    count = sample.prices["symbol"].nunique()
    require_samples(count, params.groups or 2, "截面标的数")
    groups = params.groups or min(3, count)
    tables = compare_factor_horizons(
        sample.prices,
        sample.start,
        sample.end,
        horizons=params.horizons or [params.horizon],
        lookback=params.lookback,
        groups=groups,
        include_composite=params.include_composite,
    )
    parameters = call.provenance["parameters"]
    parameters["groups"] = groups
    if params.horizons is None:
        parameters.pop("horizons", None)
        _single_horizon_evidence(tables["factor_daily"], call)
        return "已在共同有效日期比较动量与低波动因子"

    parameters.pop("horizon", None)
    call.tables.update(tables)
    summary = tables["factor_comparison"]
    for row in summary.to_dict("records"):
        prefix = f"{row.pop('factor')}_{row.pop('horizon')}d"
        call.metrics.update({f"{prefix}_{name}": value for name, value in row.items()})
    call.images["factor_plot"] = plot_factor_horizons(summary)
    call.warnings.append(
        "ic_nw_t 检验 IC 均值为零，假设有效日等距且 IC 弱平稳。Newey-West 采用 Bartlett 核，"
        "滞后取期限减一与 ⌊4(n/100)^(2/9)⌋ 的较大值，未做多重检验校正。"
    )
    if summary["ic_nw_t"].isna().any():
        call.warnings.append("部分样本过短或 IC 方差为零，对应 Newey-West t 值不可用。")
    names = "动量、低波动"
    methodology = (
        f"动量取过去 {params.lookback} 日收益，低波动取同期日收益样本标准差的负值。"
        "各期限内使用共同有效日期和股票，日截面 Pearson IC 和 Rank IC 跨日取算术平均，"
        "未来收益终点不超过评分期末。"
    )
    if params.include_composite:
        names += "及等权复合"
        methodology += "复合因子取两个日截面 z 分数的均值，任一分量零方差的日期共同剔除。"
    call.warnings.append(methodology)
    periods = "、".join(str(horizon) for horizon in sorted(params.horizons))
    return f"{params.lookback} 日{names}因子对未来 {periods} 日收益的预测表现"


class Predictor(Selection):
    """Forecast horizon in exchange sessions."""

    horizon: int = Field(default=5, ge=1, le=30)


@RESEARCH_REGISTRY.register(
    "machine_learning",
    ("metrics", "folds", "predictions", "latest", "prediction_plot"),
    requires=("prices", "volume"),
)
def train_predictor(params: Predictor, call: Experiment) -> str:
    """训练单股票量价逻辑回归，按扩张窗口生成样本外预测和最新估计。

    Args:
        params: One-symbol sample and forward trading horizon.
        call: Experiment receiving label-purged folds and predictions.

    Returns:
        Description of training and validation.
    """
    sample = select(params, call, 300)
    if sample.prices["symbol"].nunique() != 1:
        raise ValueError("train_predictor 仅支持单只股票")
    tables = predict(
        sample.prices,
        sample.start,
        sample.end,
        horizon=params.horizon,
    )
    call.collect(tables)
    rows = tables["predictions"]
    actual = rows["y_true"]
    tracking = pd.DataFrame({
        "date": rows["label_date"],
        "logistic": rows["proba_up"].ge(0.5).eq(actual).expanding().mean(),
        "training_majority": rows["baseline_pred"].eq(actual).expanding().mean(),
    })
    call.images["prediction_plot"] = plot_series(
        tracking,
        ["logistic", "training_majority"],
        f"{params.horizon}-session forecast  |  Cumulative out-of-sample accuracy",
    )
    call.warnings.append(
        "训练标签严格早于各折首次预测日。各期限的末端可评分日期不同，"
        "多日标签可重叠，不应按独立观测推断显著性。最新估计未参与评分。"
    )
    return f"已训练 {params.horizon} 日涨跌预测模型并逐折评估"


@RESEARCH_REGISTRY.register("machine_learning", ("metrics",), requires=("predictions",))
def evaluate_predictor(params: Reference, call: Experiment) -> str:
    """重新读取样本外预测，核算 AUC、F1、准确率和多数类基准。

    Args:
        params: Reference to out-of-sample predictions.
        call: Scoped read permissions and resulting metrics.

    Returns:
        Description of verification.
    """
    columns = {"date", "y_true", "baseline_pred", "proba_up"}
    rows = call.read(params.artifact_id, columns)
    require_samples(len(rows), 1, "样本外预测")
    if rows["date"].duplicated().any() or rows[list(columns)].isna().any().any():
        raise ValueError("预测不能缺失或包含重复日期")
    if not rows[["y_true", "baseline_pred"]].isin([0, 1]).all().all():
        raise ValueError("标签和基准预测必须为 0 或 1")
    if not rows["proba_up"].between(0, 1).all():
        raise ValueError("proba_up 应在 [0, 1] 内")
    call.metrics.update(evaluate_predictions(rows))
    call.metrics["n_samples"] = len(rows)
    call.tables["metrics"] = pd.DataFrame([call.metrics])
    return "已从样本外明细重新计算模型表现"


class EventRequest(StrictModel):
    """Market-wide ST status transitions with an industry benchmark."""

    start: Day
    end: Day
    direction: Literal["enter", "exit"] = "enter"
    window: int = Field(default=20, ge=0, le=60)


@RESEARCH_REGISTRY.register(
    "event",
    ("metrics", "events", "curve", "observations", "candidates"),
    requires=("prices", "industry", "is_st"),
)
def event_study(params: EventRequest, call: Experiment) -> str:
    """分析沪深股票 ST 戴帽或摘帽后的同期行业调整收益。

    Args:
        params: Direction, inclusive sample dates and follow-up window.
        call: Experiment receiving the event paths and sample exclusions.

    Returns:
        Brief description of the event-study design.
    """
    call.collect(study_st(**params.model_dump()))
    call.provenance["source"] = "market.duckdb"
    call.warnings.append("同期行业调整为描述性对照，不能识别事件的因果效应。")
    return "已计算 ST 状态切换后的行业调整收益"


class DidRequest(StrictModel):
    """A prepared panel or a return panel derived from an authorized quote table."""

    dataset_id: Identifier
    outcome: Identifier = "outcome"
    treated: Identifier = "treated"
    post: Identifier = "post"
    treated_symbols: Universe | None = None
    intervention_date: Day | None = None


    @model_validator(mode="after")
    def check_treatment(self) -> Self:
        """Accept either a prebuilt DID panel or a complete intervention specification."""
        if bool(self.treated_symbols) != bool(self.intervention_date):
            raise ValueError("treated_symbols 与 intervention_date 需成对提供")
        if self.treated_symbols and len(set(self.treated_symbols)) != len(self.treated_symbols):
            raise ValueError("treated_symbols 不能包含重复证券")
        if self.intervention_date:
            date_range(self.intervention_date, self.intervention_date)
            if (self.outcome, self.treated, self.post) != ("outcome", "treated", "post"):
                raise ValueError("从行情构造 DID 时请使用默认列名")
        return self


@RESEARCH_REGISTRY.register(
    "event",
    ("metrics", "did_panel", "did_daily", "did_cells", "did_plot", "did_permutations"),
    requires=("panel_or_prices",),
    capabilities=("pretrend_test", "time_placebo", "daily_gap_hac", "label_permutation"),
)
def estimate_did(params: DidRequest, call: Experiment) -> str:
    """估计双重差分，检验干预前趋势、时间安慰剂及同规模分组标签置换，绘制日均收益差。

    Args:
        params: Outcome and indicator names, or treated symbols and cutoff.
        call: Experiment receiving the panel and robust 2×2 estimates.

    Returns:
        Description of the estimated treatment interaction.
    """
    if params.treated_symbols:
        matrix = select(Selection(dataset_id=params.dataset_id), call).returns(call)
        if not set(params.treated_symbols) < set(matrix.columns):
            raise ValueError("treated_symbols 必须是股票池的非空真子集")
        panel = matrix.stack().reset_index(name="outcome")
        panel["treated"] = panel["symbol"].isin(params.treated_symbols).astype(int)
        panel["post"] = panel["date"].ge(pd.Timestamp(params.intervention_date)).astype(int)
        call.tables["did_panel"] = panel
    else:
        names = {params.outcome, params.treated, params.post}
        panel = call.read(params.dataset_id, names)
        call.provenance["dataset_id"] = params.dataset_id

    tables = did_diagnostics.diagnose_did(
        panel,
        params.outcome,
        params.treated,
        params.post,
    )
    call.collect(tables)
    call.warnings.append(
        "分组与干预日期由研究者指定，未控制行业、公司规模、样本选择和同期冲击，"
        "模拟双重差分不能确立因果关系。"
    )
    if "did_daily" not in tables:
        call.warnings.append(
            "HC1 未校正序列相关。趋势和安慰剂检验要求两组逐日平衡、干预日一致，"
            "且干预前至少 4 日、干预后至少 2 日。当前仅提供四格均值与交互项。"
        )
        return "已估计双重差分并复核四格均值"

    call.images["did_plot"] = did_diagnostics.plot_did(tables["did_daily"])
    call.provenance.update({
        "gap": "treated minus control, daily equal weights",
        "inference": "Newey-West, Bartlett weights, n/(n-2) correction, two-sided normal",
        "placebo_split": "pre-intervention sessions only, second half starts at floor(n/2)",
    })
    call.warnings.append(
        f"股票日 HC1 未校正同日共振和序列相关。日均组间差的 Newey-West HAC 标准误"
        f"考虑至多 {call.metrics['hac_lags']} 个交易日的序列相关。"
        "前趋势斜率以每交易日计，时间安慰剂只使用干预前样本。"
        "检验不显著也不能证明平行趋势成立。"
    )
    if "did_permutations" in tables:
        call.warnings.append(
            f"处理组 {call.metrics['n_treated']} 只、对照组 {call.metrics['n_control']} 只。"
            "穷举同规模标签置换，含实际分组，以绝对估计值至少同样大的比例作双侧描述性参照。"
            "处理并非随机分配，不能将该比例解释为因果检验的 p 值。"
        )
        return "已复核双重差分、前趋势、时间安慰剂及同规模分组标签置换"
    if "n_treated" in call.metrics:
        call.warnings.append(f"分组组合数超过 {did_diagnostics.MAX_LABELINGS}，未执行标签置换。")
    return "已核对双重差分与四格均值，并检验干预前线性趋势和前期中点时间安慰剂"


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


@RESEARCH_REGISTRY.register("visualization", ("factor_plot",), requires=("factor_daily",))
def plot_factor_analysis(params: Reference, call: Experiment) -> str:
    """从单因子或对比表绘制每日 IC 和秩相关曲线。

    Args:
        params: Daily factor artifact reference.
        call: Read capability and PNG output.

    Returns:
        Description of the rendered chart.
    """
    frame = call.read(params.artifact_id, {"date"})
    if {"factor", "horizon"} <= set(frame):
        call.images["factor_plot"] = plot_factor_horizons(summarize_factor_days(frame))
        return "已绘制跨期因子 IC、Rank IC 和各组平均毛收益"
    columns = [name for name in frame if name == "ic" or name.endswith("rank_ic")]
    if not columns:
        raise ValueError("artifact_id 应指向 factor_daily")
    call.images["factor_plot"] = plot_series(frame, columns, "Daily factor IC")
    return "已绘制因子相关性曲线"
