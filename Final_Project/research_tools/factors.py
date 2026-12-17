"""Cross-sectional factors, shared horizons and rank diagnostics."""

from __future__ import annotations

from typing import Annotated, Literal, Self

import pandas as pd
from pydantic import Field, model_validator

from financial_core.features import compare_factor_horizons, factor_analysis, summarize_factor_days
from financial_core.visualization import plot_factor_horizons, plot_series

from .contracts import Tables
from .datasets import Reference, Sample, Selection, select
from .registry import Experiment, RESEARCH_REGISTRY, require_samples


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
