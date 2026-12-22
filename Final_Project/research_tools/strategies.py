"""Strategy experiments assembled from a shared immutable set of daily quotations."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Annotated, Literal, Self

import pandas as pd
from pydantic import Field, model_validator

from financial_core.backtest import BacktestConfig, run_backtest
from financial_core.metrics import evaluate
from financial_core.risk import analyze_risk
from financial_core.types import BacktestResult
from financial_core.visualization import plot_series

from .contracts import StrictModel
from .datasets import Day, Sample, Selection, select
from .registry import Experiment, RESEARCH_REGISTRY, require_samples


Strategy = Literal["moving_average_cross", "momentum", "buy_and_hold"]
Multiplier = Annotated[float, Field(ge=0, le=20)]
LEDGER = ("equity_curve", "metrics", "positions", "trades", "segments", "equity_plot")
REBALANCE_NOTE = (
    "成交笔数按每只证券每次非零交易计。调仓日按正信号等权配置，"
    "即使信号不变也会修正价格涨跌造成的权重漂移。换手为各次买卖权重绝对值之和。"
)


class Parameters(StrictModel):
    """Signal windows are measured in trading sessions."""

    fast: int = Field(default=20, ge=2, le=500)
    slow: int = Field(default=120, ge=3, le=1000)
    lookback: int = Field(default=20, ge=1, le=1000)


    @model_validator(mode="after")
    def check_windows(self) -> Self:
        if self.fast >= self.slow:
            raise ValueError(f"fast={self.fast} 必须小于 slow={self.slow}")
        return self


class Execution(StrictModel):
    """One-way rates as decimal fractions, converted to bps once at the L1 boundary."""

    rebalance: Literal["daily", "weekly", "monthly"] = "daily"
    commission: float = Field(default=0.0003, ge=0, le=0.05)
    slippage: float = Field(default=0.0002, ge=0, le=0.05)
    sell_tax: float = Field(default=0.001, ge=0, le=0.05)
    max_weight: float = Field(default=1, gt=0, le=1)


class StrategySpec(StrictModel):
    """Define one independent signal for a common comparison sample."""

    strategy: Strategy = "moving_average_cross"
    parameters: Parameters = Field(default_factory=Parameters)


class Study(Selection):
    """Costs, benchmark and scoring assumptions held fixed within a comparison."""

    execution: Execution = Field(default_factory=Execution)
    benchmark: Literal["buy_and_hold"] = "buy_and_hold"
    oos_start: Day | None = None
    annual_risk_free_rate: float = Field(default=0.02, ge=0, le=0.2)


    def config(self, spec: StrategySpec) -> BacktestConfig:
        """Convert model-visible fields to the single L1 configuration object.

        Args:
            spec: One signal definition and its windows.

        Returns:
            L1 execution assumptions and strategy settings.
        """
        return BacktestConfig(
            strategy=spec.strategy,
            **spec.parameters.model_dump(),
            commission_bps=self.execution.commission * 10000,
            slippage_bps=self.execution.slippage * 10000,
            sell_tax_bps=self.execution.sell_tax * 10000,
            max_weight=self.execution.max_weight,
            rebalance=self.execution.rebalance,
            annual_risk_free_rate=self.annual_risk_free_rate,
            oos_start=self.oos_start,
        )


class BacktestRequest(Study, StrategySpec):
    """One signal and one execution policy for one or many assets."""


class Comparison(Study):
    """Each specification must describe a distinct signal."""

    strategies: list[StrategySpec] = Field(
        default_factory=lambda: [StrategySpec(), StrategySpec(strategy="momentum")],
        min_length=2,
        max_length=25,
    )


class Sensitivity(BacktestRequest):
    """Use explicit parameters or compare the base window with a shorter variant."""

    variants: list[Parameters] = Field(default_factory=list, max_length=25)


class CostStudy(BacktestRequest):
    """Stress the commission, slippage and tax assumptions by common multiples."""

    cost_multipliers: list[Multiplier] = Field(
        default_factory=lambda: [1.0, 2.0, 3.0],
        min_length=2,
        max_length=20,
    )


class WalkForward(BacktestRequest):
    """Number of contiguous chronological evaluation blocks."""

    folds: int = Field(default=4, ge=2, le=20)


class Assessment(Sensitivity, CostStudy):
    """Composite strategy assessment using identical dates and fees throughout."""

    folds: int = Field(default=4, ge=2, le=20)


def _warmup(config: BacktestConfig) -> int:
    return {
        "moving_average_cross": config.slow,
        "momentum": config.lookback + 1,
        "buy_and_hold": 1,
    }[config.strategy]


def _label(config: BacktestConfig) -> str:
    if config.strategy == "moving_average_cross":
        return f"MA_{config.fast}_{config.slow}"
    if config.strategy == "momentum":
        return f"Momentum_{config.lookback}"
    return "Buy_and_hold"


def _run(sample: Sample, config: BacktestConfig) -> BacktestResult:
    """Apply a signal to an explicitly bounded evaluation sample.

    Args:
        sample: Shared quotes including pre-start observations.
        config: One signal, schedule, cost and risk specification.

    Returns:
        Ledger and metrics, always over the requested scoring interval.
    """
    dates = sample.prices["date"]
    history = dates.lt(pd.Timestamp(sample.start))
    require_samples(dates[history].nunique(), _warmup(config), "预热交易日")
    require_samples(dates[~history].nunique(), 2, "评分交易日")
    result = run_backtest(
        sample.prices,
        sample.start,
        sample.end,
        config,
    )
    scores = result.segments.set_index("period")["sharpe"]
    # Preserve an undefined Sharpe on a flat or one-day segment.
    change = scores["OOS"] - scores["IS"] if scores.notna().all() else None
    summary = result.metrics.assign(
        is_sharpe=scores["IS"],
        oos_sharpe=scores["OOS"],
        sharpe_decay=change,
    )
    return replace(result, metrics=summary)


def _ledger(result: BacktestResult, call: Experiment) -> None:
    """Attach the full strategy ledger and a chart to a pending result.

    Args:
        result: Backtest whose daily NAVs and metrics share the same dates.
        call: Evidence accumulator for the current task.

    Returns:
        None. Stages evidence for publication after the study is complete.
    """
    tables = result.tables()
    tables["equity_curve"] = tables.pop("equity")
    call.collect(tables)
    call.images["equity_plot"] = plot_series(
        result.equity,
        ["equity", "benchmark_equity"],
        "Strategy vs. buy and hold",
    )


@RESEARCH_REGISTRY.register(
    "strategy",
    LEDGER,
    capabilities=("strategy_backtest", "performance_evaluation"),
)
def backtest_strategy(params: BacktestRequest, call: Experiment) -> str:
    """回测日频策略，输出费后净值、持有基准和样本内外夏普变化。

    Args:
        params: Signal, dataset, benchmark and execution assumptions.
        call: Experiment receiving the daily ledger and summary.

    Returns:
        Label of the backtested strategy.
    """
    config = params.config(params)
    sample = select(params, call, _warmup(config))
    _ledger(_run(sample, config), call)
    call.provenance["strategy_label"] = _label(config)
    if config.strategy != "buy_and_hold":
        call.warnings.append(REBALANCE_NOTE)
    return f"{_label(config)} 费后回测完成"


def _scenario_tables(
    sample: Sample,
    configs: dict[str, BacktestConfig],
    call: Experiment,
    reference: tuple[BacktestConfig, BacktestResult] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run labeled alternatives while checking identical scoring dates.

    Args:
        sample: Common observation dates and prices.
        configs: Distinct labels and model definitions.
        call: Current experiment enforcing a common deadline.
        reference: Optional already-computed base result from this exact sample.

    Returns:
        Summary [scenarios, fields] and aligned daily NAVs [sessions, scenarios + date].
    """
    rows: list[dict] = []
    curves: dict[str, pd.Series] = {}
    for label, config in configs.items():
        call.check_deadline()
        result = reference[1] if reference and config == reference[0] else _run(sample, config)
        rows.append({"variant": label, **result.metrics.to_dict("records")[0]})
        curves[label] = result.equity.set_index("date")["equity"]

    equity = pd.DataFrame(curves).reset_index()
    if equity.isna().any().any():
        raise ValueError("比较组评分日期不一致")
    return pd.DataFrame(rows), equity


def _grid(
    sample: Sample,
    configs: dict[str, BacktestConfig],
    call: Experiment,
) -> None:
    """Compare multiple labeled scenarios on identical dates.

    Args:
        sample: Shared observations with separate warmup.
        configs: Distinct variants and their execution policies.
        call: Experiment receiving metrics, daily NAVs and an overlaid figure.

    Returns:
        None. Retains scalar summaries for agents and all scenarios for review.
    """
    table, equity = _scenario_tables(sample, configs, call)
    call.tables["comparison_equity"] = equity
    call.images["comparison_plot"] = plot_series(equity, list(configs), "Net asset value")
    call.tables["comparison"] = table
    call.metrics.update(_grid_metrics(table, "comparison"))
    if len(table) <= 12:
        for row in table.itertuples():
            call.metrics[f"{row.variant}_total_return"] = row.total_return
            call.metrics[f"{row.variant}_max_drawdown"] = row.max_drawdown


def _grid_metrics(table: pd.DataFrame, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_n": len(table),
        f"{prefix}_min_return": float(table["total_return"].min()),
        f"{prefix}_max_return": float(table["total_return"].max()),
    }


def _comparison(
    params: Study,
    configs: list[BacktestConfig],
    call: Experiment,
) -> None:
    """Align distinct strategies on a common input with enough history for all.

    Args:
        params: Shared input selection and trading assumptions.
        configs: Two or more prespecified signal definitions.
        call: Scoped experiment to receive the comparison.

    Returns:
        None. Stages aligned results or rejects duplicate variants.
    """
    variants = {_label(config): config for config in configs}
    if len(variants) < 2 or len(variants) != len(configs):
        raise ValueError("至少需要两组互不重复的有效策略或参数")
    sample = select(params, call, max(map(_warmup, configs)))
    _grid(sample, variants, call)


COMPARISON = ("comparison", "comparison_equity", "comparison_plot")


@RESEARCH_REGISTRY.register("strategy", COMPARISON, components=("backtest_strategy",))
def compare_strategies(params: Comparison, call: Experiment) -> str:
    """在同一个股票池、样本和费用假设下比较不同策略或参数。

    Args:
        params: Multiple distinct strategy specifications.
        call: Experiment receiving per-strategy results.

    Returns:
        Number of comparable strategies.
    """
    _comparison(params, [params.config(spec) for spec in params.strategies], call)
    call.warnings.append(REBALANCE_NOTE)
    if len(params.strategies) <= 12:
        for row in call.tables["comparison"].itertuples():
            call.metrics[f"{row.variant}_ann_vol"] = row.ann_vol
            call.metrics[f"{row.variant}_turnover_total"] = row.turnover_total
    return f"已比较 {len(params.strategies)} 组策略"


def _variants(params: Sensitivity) -> list[BacktestConfig]:
    """Build a bounded grid without increasing default history requirements.

    Args:
        params: Base specification and optional explicit grid.

    Returns:
        Original and perturbed parameterizations or the requested alternatives.
    """
    base = params.config(params)
    if params.variants:
        return [replace(base, **item.model_dump()) for item in params.variants]
    if base.strategy == "momentum":
        alternative = base.lookback // 2 if base.lookback > 1 else 2
        return [base, replace(base, lookback=alternative)]
    if base.strategy == "moving_average_cross":
        if base.fast > 2:
            return [base, replace(base, fast=max(2, base.fast // 2))]
        return [base, replace(base, slow=base.slow - 1 if base.slow > 3 else 4)]
    raise ValueError("买入持有策略没有可变信号参数")


def _record_sensitivity(table: pd.DataFrame, call: Experiment) -> None:
    """Select on in-sample Sharpe only and report the holdout result.

    Args:
        table: Aligned strategy grid [variants, metrics] in request order.
        call: Experiment receiving comparable counts and the selected row.

    Returns:
        None. Ties use the first requested variant. Undefined holdout ratios
        never change which configuration is selected in sample.
    """
    holdout = table["oos_sharpe"].dropna()
    call.metrics["valid_oos_variants"] = len(holdout)
    call.metrics["positive_oos_variants"] = int(holdout.gt(0).sum())
    candidates = table.dropna(subset=["is_sharpe"])
    if candidates.empty:
        call.warnings.append("所有参数的样本内夏普均无定义，未选择参数。")
        return

    selected = candidates.loc[candidates["is_sharpe"].idxmax()]
    call.metrics.update({
        "best_is_variant": selected["variant"],
        "best_is_sharpe": selected["is_sharpe"],
        "best_is_oos_sharpe": selected["oos_sharpe"],
    })
    call.warnings.append(
        "按样本内夏普最高选取参数，并列时取首项。样本外正值数仅统计夏普可定义的组合。"
        "夏普变化按样本外减样本内计算。"
    )


@RESEARCH_REGISTRY.register(
    "robustness",
    COMPARISON,
    components=("backtest_strategy",),
    capabilities=("out_of_sample_stability",),
)
def parameter_sensitivity(params: Sensitivity, call: Experiment) -> str:
    """比较各参数的样本内外夏普，按样本内表现选择参数并复核其样本外表现。

    Args:
        params: Base strategy and optional explicit parameter grid.
        call: Experiment receiving aligned NAVs and scenario metrics.

    Returns:
        Description of the sensitivity analysis.
    """
    _comparison(params, _variants(params), call)
    _record_sensitivity(call.tables["comparison"], call)
    return "已完成策略参数敏感性检验"


def _costs(params: CostStudy) -> dict[str, BacktestConfig]:
    """Construct distinct labeled fee stress scenarios.

    Args:
        params: Base policy and common multipliers for its three fee rates.

    Returns:
        Scenario labels mapped to validated L1 configurations.
    """
    base = params.config(params)
    if len(set(params.cost_multipliers)) != len(params.cost_multipliers):
        raise ValueError("cost_multipliers 不得重复")
    return {
        f"cost_{multiplier}x": replace(
            base,
            commission_bps=base.commission_bps * multiplier,
            slippage_bps=base.slippage_bps * multiplier,
            sell_tax_bps=base.sell_tax_bps * multiplier,
        )
        for multiplier in params.cost_multipliers
    }


@RESEARCH_REGISTRY.register("robustness", COMPARISON, components=("backtest_strategy",))
def transaction_cost_test(params: CostStudy, call: Experiment) -> str:
    """按倍数同时调整佣金、滑点和卖出税费，比较各档费后表现。

    Args:
        params: Strategy with decimal costs and scenario multipliers.
        call: Experiment receiving cost sensitivity evidence.

    Returns:
        Description of the cost comparison.
    """
    config = params.config(params)
    sample = select(params, call, _warmup(config))
    call.provenance["strategy_label"] = _label(config)
    call.warnings.append("成本倍数同步作用于佣金、滑点与卖出税费，各档策略持仓规则相同。")
    _grid(sample, _costs(params), call)
    return "已比较不同交易成本假设"


@RESEARCH_REGISTRY.register(
    "robustness",
    (*COMPARISON, "stress_windows"),
    components=("transaction_cost_test",),
)
def stress_test(params: CostStudy, call: Experiment) -> str:
    """在各档交易成本下测量历史最差连续 20 个交易日表现。

    Args:
        params: Strategy and cost scenarios.
        call: Experiment receiving worst historical window dates and returns.

    Returns:
        Stress scenario definition.
    """
    transaction_cost_test(params, call)
    curves = call.tables["comparison_equity"].set_index("date")
    require_samples(len(curves), 21, "净值观察日")
    windows = curves.pct_change(20, fill_method=None)
    call.tables["stress_windows"] = pd.DataFrame({
        "variant": windows.columns,
        "end": windows.idxmin().values,
        "return_20d": windows.min().values,
    })
    call.metrics["worst_20d_return"] = float(windows.min().min())
    return "已测量多档成本下最差滚动 20 日收益"


def _blocks(curve: pd.DataFrame, folds: int, config: BacktestConfig) -> pd.DataFrame:
    """Score one fixed, lagged strategy in successive unseen date blocks.

    Args:
        curve: Uninterrupted daily returns [sessions, fields].
        folds: Number of chronological periods.
        config: Prespecified strategy including the annual risk-free rate.

    Returns:
        Performance [periods, fields] with explicit first and last observations.
    """
    require_samples(len(curve), folds * 2, "逐段检验交易日")
    rows: list[dict] = []
    for index in range(folds):
        period = curve.iloc[index * len(curve) // folds:(index + 1) * len(curve) // folds]
        summary = evaluate(period["strategy_return"], config.annual_risk_free_rate)
        rows.append({
            "start": period["date"].iloc[0],
            "end": period["date"].iloc[-1],
            **asdict(summary),
        })
    return pd.DataFrame(rows)


def _walk_forward(curve: pd.DataFrame, params: WalkForward | Assessment, call: Experiment) -> None:
    """Record temporal stability of a single predeclared policy.

    Args:
        curve: Realized strategy returns [scoring dates, fields].
        params: Execution assumptions and fold count.
        call: Task receiving the per-fold summary.

    Returns:
        None. Records aggregate counts and a table for verification.
    """
    blocks = _blocks(curve, params.folds, params.config(params))
    call.tables["walk_forward"] = blocks
    call.metrics["positive_folds"] = int(blocks["total_return"].gt(0).sum())
    call.metrics["n_folds"] = len(blocks)
    call.warnings.append("逐段检验使用预先固定参数和连续持仓，未按未来表现重新选参。")


@RESEARCH_REGISTRY.register("robustness", ("walk_forward",), components=("backtest_strategy",))
def walk_forward_test(params: WalkForward, call: Experiment) -> str:
    """按连续时间块检验固定策略，保留各段之间的持仓与交易成本。

    Args:
        params: Prespecified strategy and evaluation block count.
        call: Experiment receiving each period's performance.

    Returns:
        Description of the chronological evaluation.
    """
    config = params.config(params)
    sample = select(params, call, _warmup(config))
    _walk_forward(_run(sample, config).equity, params, call)
    return "已完成固定参数的逐段前推检验"


def _benchmark(result: BacktestResult, call: Experiment) -> None:
    """Align benchmark and strategy capital paths from one verified ledger.

    Args:
        result: Common sample strategy and hold results.
        call: Task receiving absolute and relative wealth summaries.

    Returns:
        None. Records matching daily paths and final return spread.
    """
    curve = result.equity
    call.tables["benchmark"] = curve[["date", "equity", "benchmark_equity"]].assign(
        excess_wealth=curve["equity"] - curve["benchmark_equity"],
    )
    call.metrics.update({
        key: result.metrics[key].iloc[0].item()
        for key in ("total_return", "benchmark_return", "excess_return")
    })


@RESEARCH_REGISTRY.register("strategy", ("benchmark",), components=("backtest_strategy",))
def compare_benchmark(params: BacktestRequest, call: Experiment) -> str:
    """核对策略与同期买入持有基准的每日净值差额。

    Args:
        params: Signal and common execution policy.
        call: Experiment receiving benchmark evidence.

    Returns:
        Benchmark comparison description.
    """
    config = params.config(params)
    sample = select(params, call, _warmup(config))
    _benchmark(_run(sample, config), call)
    return "策略与买入持有基准比较完成"


@RESEARCH_REGISTRY.register(
    "strategy",
    (*LEDGER, "benchmark", "sensitivity", "cost_scenarios", "walk_forward", "risk"),
    components=(
        "backtest_strategy", "compare_benchmark", "parameter_sensitivity",
        "transaction_cost_test", "walk_forward_test", "analyze_risk",
    ),
)
def evaluate_strategy(params: Assessment, call: Experiment) -> str:
    """综合验证策略回测、基准、参数敏感性、成本、时间稳定性和风险。

    Args:
        params: A common sample and prespecified robustness settings.
        call: Scoped evidence receiving all six analyses.

    Returns:
        Description of the composite assessment.
    """
    base = params.config(params)
    variants = _variants(params) if base.strategy != "buy_and_hold" else []
    alternatives = {_label(config): config for config in variants}
    if variants and (len(variants) < 2 or len(alternatives) != len(variants)):
        raise ValueError("请提供至少两组不同的策略参数")
    sample = select(params, call, max(_warmup(config) for config in [base, *variants]))
    result = _run(sample, base)
    _ledger(result, call)
    call.provenance["strategy_label"] = _label(base)
    if base.strategy != "buy_and_hold":
        call.warnings.append(REBALANCE_NOTE)
    _benchmark(result, call)
    _walk_forward(result.equity, params, call)
    risk = analyze_risk(result.equity["strategy_return"])
    call.tables["risk"] = pd.DataFrame([risk])
    call.metrics.update(risk)

    for name, scenarios in (("sensitivity", alternatives), ("cost_scenarios", _costs(params))):
        if not scenarios:
            call.warnings.append("买入持有无信号参数，已跳过参数敏感性检验。")
            continue
        table, _ = _scenario_tables(
            sample,
            scenarios,
            call,
            reference=(base, result),
        )
        call.tables[name] = table
        call.metrics.update(_grid_metrics(table, name))
        if name == "sensitivity":
            _record_sensitivity(table, call)

    return f"已完成 {_label(base)} 策略综合评估"
