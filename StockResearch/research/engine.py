"""Execute validated, composable equity research plans over a single market vintage."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from StockResearch.portfolio.allocation import allocate
from StockResearch.backtesting.execution import ExecutionMarket, backtest
from StockResearch.research.research_schema import ordered_nodes, tool_catalog, validate_plan
from StockResearch.models.signals import (
    evaluate_signal,
    forward_returns,
    long_panel,
    signal_panel,
    transform_panel,
)
from StockResearch.portfolio.strategies import strategy_weights

__all__ = ["execute_plan", "validate_plan", "tool_catalog"]


def _compare(branches: dict[str, dict[str, pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    rows = []
    ledgers = []
    for strategy, data in branches.items():
        rows.append(data["metrics"].assign(strategy=strategy))
        ledgers.append(data["nav"].assign(strategy=strategy))
    comparison = pd.concat(rows, ignore_index=True)
    nav = pd.concat(ledgers, ignore_index=True)
    levels = nav.pivot(index="date", columns="strategy", values="nav")
    daily = nav.pivot(index="date", columns="strategy", values="net_return")
    if levels.isna().any().any():
        raise ValueError("策略对照需要共同估值日历。")
    first, reference = branches
    active = daily[first] - daily[reference]
    tracking = active.std() * np.sqrt(252)
    relative = pd.DataFrame(
        {"relative_nav": levels[first] / levels[reference], "active_return": active}
    )
    relative_metrics = {
        "tracking_error": tracking,
        "cumulative_relative_return": relative["relative_nav"].iloc[-1] - 1,
    }
    if tracking > 1e-12:
        relative_metrics["information_ratio"] = active.mean() * 252 / tracking
    if daily[reference].var() > 1e-15:
        beta = daily[first].cov(daily[reference]) / daily[reference].var()
        relative_metrics["benchmark_beta"] = beta
        relative_metrics["annualized_intercept"] = (
            daily[first].mean() - beta * daily[reference].mean()
        ) * 252
    return {
        "comparison": comparison,
        "nav": nav,
        "relative": relative.reset_index(),
        "metrics": pd.DataFrame([relative_metrics]),
    }


@dataclass
class _Run:
    prices: pd.DataFrame
    bars: pd.DataFrame | None
    start: str
    opening: pd.DataFrame | None
    factor_panels: dict[str, pd.DataFrame] = field(default_factory=dict)
    panels: dict[str, pd.DataFrame] = field(default_factory=dict)
    results: dict[str, dict[str, pd.DataFrame]] = field(default_factory=dict)
    market: ExecutionMarket | None = None

    def step(self, node: dict) -> None:
        tool, params, inputs, name = node["tool"], node["params"], node["inputs"], node["id"]
        tables: dict[str, pd.DataFrame] = {}
        if tool == "stationarity":
            from StockResearch.models.distribution import stationarity_diagnostics

            tables = stationarity_diagnostics(self.prices, params["window"], params["series"])
        elif tool in {
            "signal",
            "expression",
            "factor_code",
            "transform",
            "combine",
            "learn",
            "factor",
            "optimize_factors",
            "tail_risk",
        }:
            if tool == "optimize_factors":
                from StockResearch.models.factor_optimizer import fit_factor_blend

                features = {
                    parent: self.panels[parent]
                    for port, parent in sorted(inputs.items())
                    if port.startswith("factor_")
                }
                panel, tables = fit_factor_blend(
                    self.prices,
                    self.opening,
                    features,
                    params,
                )
            elif tool == "tail_risk":
                from StockResearch.models.distribution import historical_tail

                panel, tables = historical_tail(
                    self.prices, params["window"], params["probability"]
                )
            elif tool == "factor":
                if name not in self.factor_panels:
                    raise ValueError("需要已绑定到当前行情快照的因子数据。")
                panel = (
                    self.factor_panels[name].reindex_like(self.prices).where(self.prices.notna())
                )
            elif tool == "learn":
                from StockResearch.models.supervised import fit_forecasts

                features = {
                    parent: self.panels[parent]
                    for port, parent in sorted(inputs.items())
                    if port != "prices"
                }
                panel, tables = fit_forecasts(
                    self.prices,
                    self.opening,
                    features,
                    params,
                )
            elif tool == "signal":
                panel, tables = signal_panel(self.prices, self.opening, params)
            elif tool == "factor_code":
                from StockResearch.models.factor_code import FactorProgram

                panel = FactorProgram.parse(params["body"]).compute(self.prices, self.bars)
            elif tool == "expression":
                from StockResearch.models.expressions import evaluate_formula

                panel = evaluate_formula(params["formula"], self.prices, self.bars)
            elif tool == "transform":
                panel = transform_panel(self.panels[inputs["signal"]], params)
            else:
                panel = (
                    self.panels[inputs["left"]] * params["left_weight"]
                    + self.panels[inputs["right"]] * params["right_weight"]
                )
            self.panels[name] = panel
            tables["signals"] = long_panel(panel.loc[self.start :], "value")
        elif tool == "strategy":
            targets, tables = strategy_weights(
                self.prices,
                self.panels[inputs["score"]],
                self.panels.get(inputs.get("gate")),
                self.start,
                params,
            )
            self.panels[name] = targets
        elif tool == "timing_overlay":
            weights = self.panels[inputs["weights"]]
            gate = self.panels[inputs["gate"]].reindex_like(weights)
            targets = weights.where(gate.gt(0) & np.isfinite(gate), 0.0)
            self.panels[name] = targets
            tables["weights"] = long_panel(targets, "weight")
        elif tool == "allocate":
            targets, tables = allocate(
                self.prices,
                self.panels.get(inputs.get("alpha")),
                self.panels.get(inputs.get("risk")),
                self.start,
                params,
            )
            self.panels[name] = targets
        elif tool == "backtest":
            if self.bars is None:
                raise ValueError("股票回测需要当前数据版本的未复权开收盘、复权因子和成交量日线。")
            if self.market is None:
                self.market = ExecutionMarket.from_bars(self.prices, self.bars)
            tables = backtest(
                self.prices,
                self.panels[inputs["weights"]],
                self.market,
                self.start,
                params,
            )
        elif tool == "compare":
            if inputs["left"] == inputs["right"]:
                raise ValueError("策略比较需要两个不同的回测节点。")
            tables = _compare(
                {parent: self.results[parent] for parent in (inputs["left"], inputs["right"])}
            )
        elif tool == "evaluate":
            labels, ends = forward_returns(self.prices, self.opening, params["horizon"])
            scores = self.panels[inputs["signal"]].loc[self.start :]
            tables = evaluate_signal(
                scores,
                labels.reindex(scores.index),
                ends.reindex(scores.index),
                params["groups"],
            )
        self.results[name] = tables


def execute_plan(
    plan: dict,
    prices: pd.DataFrame,
    start: str,
    end: str,
    bars: pd.DataFrame | None = None,
    on_node: Callable[[str], None] | None = None,
    factor_panels: dict[str, pd.DataFrame] | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Execute an equity DAG with causal signals and a dated, self-financing ledger.

    Args:
        plan: Named graph validated by validate_plan. Input order may be arbitrary.
        prices: Adjusted close prices [sessions, stocks] with pre-evaluation history.
            Dates must be unique, sorted and timezone-naive; missing quotes are allowed.
        start: Inclusive first evaluation date.
        end: Inclusive last available observation; all input is clipped before processing.
        bars: Same-vintage long-form raw bars from StockMarket.bars. Required for ledger
            and volume signal nodes; optional for pure close-based analysis.
        on_node: Optional progress callback receiving the ID being executed.
        factor_panels: Pinned factor input per node, each [sessions, stocks].

    Returns:
        For every graph node a mapping of output table names to data frames. Dates
        and symbols are explicit columns suitable for durable artifact storage.
    """
    ordered = ordered_nodes(plan)
    if (
        not isinstance(prices, pd.DataFrame)
        or prices.empty
        or not isinstance(prices.index, pd.DatetimeIndex)
    ):
        raise ValueError("需要日期索引的股票复权收盘价矩阵。")
    if (
        not prices.index.is_monotonic_increasing
        or not prices.index.is_unique
        or not prices.columns.is_unique
    ):
        raise ValueError("价格日期须严格递增，股票列名须唯一。")
    if prices.index.tz is not None or prices.index.hasnans:
        raise ValueError("交易日索引须使用非空、本地无时区日期。")
    start_at, end_at = pd.Timestamp(start), pd.Timestamp(end)
    if pd.isna(start_at) or pd.isna(end_at) or start_at > end_at:
        raise ValueError("评估日期范围无效。")
    prices = prices.loc[:end_at].astype(float)
    values = prices.to_numpy(dtype=float)
    if np.isinf(values).any() or (values <= 0).any():
        raise ValueError("股票价格须为正数或缺失观测。")
    if len(prices.loc[start_at:]) < 2:
        raise ValueError("评估区间至少需要两个可用交易日。")
    opening = None
    if bars is not None:
        bars = bars.copy()
        bars["date"] = pd.to_datetime(bars["date"])
        bars = bars.loc[(bars["date"] <= end_at) & bars["symbol"].isin(prices.columns)]
        if bars.duplicated(["date", "symbol"]).any():
            raise ValueError("行情表中股票和日期组合须唯一。")
        if "adj_close" in bars:
            observed = bars.pivot(index="date", columns="symbol", values="adj_close").reindex_like(
                prices
            )
            if not np.allclose(
                observed,
                prices,
                rtol=1e-7,
                atol=1e-8,
                equal_nan=True,
            ):
                raise ValueError("原始行情与研究收盘价的复权序列或覆盖不一致，请使用同一数据版本。")
        if "adj_open" in bars:
            realized = bars
            if "tradable" in bars:
                realized = bars.loc[bars["tradable"].eq(True)]
            opening = realized.pivot(
                index="date", columns="symbol", values="adj_open"
            ).reindex_like(prices)
            opening = opening.where(opening > 0)
    run = _Run(
        prices,
        bars,
        start_at.date().isoformat(),
        opening,
        factor_panels or {},
    )
    for node in ordered:
        if on_node is not None:
            on_node(node["id"])
        try:
            run.step(node)
        except (ValueError, TypeError, KeyError, FloatingPointError) as error:
            raise ValueError(f"{node['id']} ({node['tool']})：{error}") from error
    return run.results
