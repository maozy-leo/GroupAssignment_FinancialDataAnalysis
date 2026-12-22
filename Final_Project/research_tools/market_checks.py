"""Registered diagnostics over authorized slices or newly prepared daily data."""

from typing import Literal

import pandas as pd
from pydantic import Field

from financial_core import market_checks
from financial_core.features import trading_date
from financial_core.market_checks import FUNDAMENTALS, LookupField

from .datasets import Day, Selection, select
from .registry import Experiment, RESEARCH_REGISTRY


class Benchmark(Selection):
    """Daily tradable-stock benchmark with optional lagged capitalization weights."""

    method: Literal["equal", "mcap"] = "equal"


class Quality(Selection):
    """Threshold for flagging large absolute adjusted-close returns."""

    extreme_return_threshold: float = Field(default=0.2, gt=0, le=1)


class Lookup(Selection):
    """Strictly prior observations in the frozen sample including its history."""

    as_of: Day | None = None
    fields: list[LookupField] = Field(default_factory=lambda: ["adj_close"], min_length=1)
    max_staleness_days: int | None = Field(default=None, ge=0)


@RESEARCH_REGISTRY.register("market", ("metrics", "benchmark", "benchmark_weights"))
def build_benchmark(params: Benchmark, call: Experiment) -> str:
    """按指定股票池构建每日可交易股票等权或前一交易日总市值加权基准。

    Args:
        params: Sample and weighting method.
        call: Scoped experiment receiving index and daily weights.

    Returns:
        Summary of index coverage and weighting convention.
    """
    use_size = params.method == "mcap"
    sample = select(params, call, include_fundamentals=use_size)
    call.collect(market_checks.build_benchmark(sample.prices, sample.start, params.method))
    call.warnings.append(
        "每日仅纳入可交易且收益有效的证券，按日归一化后计算毛收益。"
        "无可用成分日保留空值，绩效仅统计可用日。"
    )
    if use_size:
        call.warnings.append("仅使用切片前一交易日的有效正市值。市值缺少可核验的披露时间。")
    method = "前一交易日总市值加权" if use_size else "等权"
    return f"已计算 {call.metrics['n_days']} 个有效交易日的{method}基准"


@RESEARCH_REGISTRY.register("market", ("metrics", "quality_by_symbol", "quality_issues"))
def data_quality_report(params: Quality, call: Experiment) -> str:
    """逐股检查行情覆盖、停牌、缺少前收盘价及超过阈值的绝对收益。

    Args:
        params: Sample and absolute return cutoff.
        call: Scoped experiment receiving summary and flagged rows.

    Returns:
        Description of the reviewed universe.
    """
    sample = select(params, call)
    tables = market_checks.data_quality_report(
        sample.prices,
        sample.start,
        params.extreme_return_threshold,
    )
    call.collect(tables)
    call.warnings.append(
        "按切片内交易日并集核对，无法发现全池同时缺失的日期。"
        "预热不足可能导致首日缺收益，停牌和极端波动不一定是数据错误。"
    )
    return f"已检查 {call.metrics['n_symbols']} 只证券的覆盖和异常记录"


@RESEARCH_REGISTRY.register("market", ("metrics", "asof_values"))
def asof_lookup(params: Lookup, call: Experiment) -> str:
    """逐股逐字段查找指定日期严格之前的最近有效记录、观测日期与日历日间隔。

    Args:
        params: Sample, requested fields, optional cutoff and age threshold.
        call: Experiment receiving field-specific dates, ages and values.

    Returns:
        Exclusive cutoff and number of fields investigated.
    """
    sample = select(
        params,
        call,
        warmup=300,
        include_fundamentals=bool(FUNDAMENTALS.intersection(params.fields)),
    )
    cutoff = params.as_of or params.end or sample.end
    trading_date(cutoff, "as_of")
    if not (params.start or sample.start) <= cutoff <= (params.end or sample.end):
        raise ValueError(f"as_of 应在指定评分区间内，收到 {cutoff}")
    tables = market_checks.asof_lookup(
        sample.prices,
        cutoff,
        params.fields,
        params.max_staleness_days,
    )
    call.collect(tables)
    observations = tables["asof_values"]
    if len(observations) * len(params.fields) <= 10:
        for row in observations.to_dict("records"):
            for field in params.fields:
                key = f"{row['symbol']}_{field}"
                date = row[f"{field}_date"]
                call.metrics[key] = row[field]
                call.metrics[f"{key}_date"] = None if pd.isna(date) else date.date().isoformat()
                call.metrics[f"{key}_age_days"] = row[f"{field}_age_days"]
    else:
        call.warnings.append("字段数量较多，逐项取值、日期与陈旧状态保存在 asof_values 表。")
    call.warnings.append(
        "逐字段只查切片内含预热期的历史观测，陈旧字段保留来源日期并清空取值。"
        "观测日期不能保证基本面当时已披露，缺少公告与修订时间。"
    )
    return f"已提取 {cutoff} 之前最近可用的 {len(params.fields)} 项观测"
