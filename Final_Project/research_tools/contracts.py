"""Typed plans, tool ports and dependency validation for a single research run."""

from __future__ import annotations

from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from typing import Callable, Literal, Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from financial_core.data import date_range


Tables = dict[str, pd.DataFrame]
Inputs = dict[str, Tables]


class StrictModel(BaseModel):
    """Reject unknown parameters and non-finite values at the service boundary."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Variant(StrictModel):
    """A single moving average signal, in exchange sessions."""

    fast: int = Field(ge=2, le=500)
    slow: int = Field(ge=3, le=1000)


    @model_validator(mode="after")
    def check_windows(self) -> Self:
        if self.fast >= self.slow:
            raise ValueError(f"快线 {self.fast} 应短于慢线 {self.slow}")
        return self


class Plan(StrictModel):
    """Canonical research settings, with explicit units and fixed evaluation dates."""

    mode: Literal["baseline", "compare", "backtest", "predict", "st_enter", "st_exit"]
    symbol: str | None = Field(default=None, pattern=r"^[0-9]{6}\.(SH|SZ)$")
    start: str
    end: str
    oos_start: str | None = None
    variants: list[Variant] = Field(default_factory=list, max_length=25)
    commission_bps: float = Field(default=3, ge=0, le=500)
    sell_tax_bps: float = Field(default=10, ge=0, le=500)
    slippage_bps: float = Field(default=2, ge=0, le=500)
    annual_risk_free_rate: float = Field(default=0.02, ge=0, le=0.2)
    horizon: int = Field(default=5, ge=1, le=30)
    window: int = Field(default=20, ge=0, le=60)
    formula: str = Field(default="", max_length=600)
    plan_mode: Literal["表单", "本地规则", "DeepSeek"] = "表单"


    @model_validator(mode="after")
    def check_design(self) -> Self:
        """Check that market scope, dates and signal settings match the method."""
        date_range(self.start, self.end)
        if self.mode.startswith("st_"):
            if self.symbol is not None:
                raise ValueError("ST 研究覆盖全市场，请省略 symbol")
        elif self.symbol is None:
            raise ValueError("单标的研究必须指定 symbol")

        if self.oos_start is not None:
            if self.mode not in {"backtest", "compare"}:
                raise ValueError("只有策略回测可指定 oos_start")
            date_range(self.start, self.oos_start)
            date_range(self.oos_start, self.end)
        if self.variants and (self.formula or self.mode not in {"backtest", "compare"}):
            raise ValueError("只有均线策略可指定 variants")
        if self.formula and self.mode != "backtest":
            raise ValueError("自定义表达式仅用于单次回测")
        if self.mode in {"backtest", "compare"} and not self.formula:
            count = len(self.variants)
            if self.mode == "compare" and count < 2:
                raise ValueError("比较须有至少两组均线")
            if self.mode == "backtest" and count != 1:
                raise ValueError("单次回测应提供一组均线")
            if len({(v.fast, v.slow) for v in self.variants}) != count:
                raise ValueError("均线参数组合不能重复")
        return self


@dataclass(frozen=True)
class Node:
    """A statically registered operation with upstream task references."""

    task_id: str
    tool: str
    parents: tuple[str, ...] = ()
    variant: Variant | None = None


@dataclass(frozen=True)
class Invocation:
    """One resolved call with authorized in-memory inputs, never model-supplied paths."""

    plan: Plan
    node: Node
    inputs: Inputs = field(default_factory=dict)


@dataclass(frozen=True)
class Tool:
    """One tool manifest and its local implementation."""

    name: str
    description: str
    accepts: tuple[str, ...]
    produces: str
    handler: Callable[[Invocation], Tables]
    version: str = "1.0.0"


class ToolRegistry:
    """Compile registered functions into a checked, topologically ordered graph."""

    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {spec.name: spec for spec in tools}
        if len(tools) != len(self._tools):
            raise ValueError("工具名冲突")


    def __getitem__(self, name: str) -> Tool:
        if name not in self._tools:
            raise ValueError(f"未登记的工具 {name}")
        return self._tools[name]


    def catalog(self) -> list[dict]:
        """Return discoverable tool names, typed inputs, outputs and versions."""
        return [
            {
                "name": spec.name,
                "version": spec.version,
                "description": spec.description,
                "accepts": list(spec.accepts),
                "produces": spec.produces,
            }
            for spec in self._tools.values()
        ]


    def validate(self, nodes: list[Node]) -> list[Node]:
        """Verify types and dependencies before any data access or calculation.

        Args:
            nodes: Proposed calls in arbitrary order, without duplicate IDs.

        Returns:
            An execution order with each parent preceding its consumers.
        """
        by_id = {node.task_id: node for node in nodes}
        if not nodes or len(nodes) > 32 or len(by_id) != len(nodes):
            raise ValueError("任务图须有 1 至 32 个不同节点")
        for node in nodes:
            if not set(node.parents) <= by_id.keys():
                raise ValueError(f"{node.task_id} 引用了未知的上游任务")
            outputs = tuple(self[by_id[p].tool].produces for p in node.parents)
            expected = self[node.tool].accepts
            if expected == ("Ledger...",):
                expected = ("Ledger",) * len(outputs)
                if len(set(node.parents)) < 2:
                    raise ValueError("比较需要不同的回测账本")
            if outputs != expected:
                raise ValueError(f"{node.tool} 输入应为 {expected}，收到 {outputs}")

        graph = {node.task_id: node.parents for node in nodes}
        try:
            return [by_id[key] for key in TopologicalSorter(graph).static_order()]
        except CycleError as error:
            raise ValueError("任务图存在依赖环") from error


    def invoke(self, call: Invocation) -> Tables:
        """Execute one authorized call and verify table outputs.

        Args:
            call: Validated plan, task and its materialized upstream tables.

        Returns:
            Named tables, each with shape [observations, fields].
        """
        if set(call.inputs) != set(call.node.parents):
            raise ValueError("输入引用与任务图不符")
        result = self[call.node.tool].handler(call)
        if not result or any(not isinstance(frame, pd.DataFrame) for frame in result.values()):
            raise ValueError(f"{call.node.tool} 未按协议返回结果表")
        if "metrics" in result and len(result["metrics"]) != 1:
            raise ValueError("指标表必须恰有一行")
        return result
