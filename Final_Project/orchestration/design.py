"""Research design and bounded acyclic plans, independent of L2 tool names."""

from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
import re
from typing import Literal, Self

import pandas as pd
from pydantic import Field, model_validator

from financial_core.data import MarketDataStore, date_range, market_connection
from financial_core.selection import SECTORS
from research_tools.contracts import StrictModel, Variant

from .model import Model
from .planner import _local, _resolve_symbol


Strategy = Literal["moving_average_cross", "momentum", "buy_and_hold"]
Industry = Literal["银行", "医药", "科技"]
Objective = Literal[
    "prepare", "coverage", "market", "performance", "backtest", "comparison",
    "robustness", "sensitivity", "costs", "stress", "factor", "factors",
    "portfolio", "allocation", "risk", "attribution", "prediction", "event",
    "did", "custom",
]


class Scope(StrictModel):
    """Financial assumptions shared by all tasks, with costs in decimal units."""

    universe: list[str] = Field(default_factory=list, max_length=50)
    industries: list[Industry] = Field(default_factory=list, max_length=3)
    sample_size: int = Field(default=5, ge=1, le=30)
    treated_symbols: list[str] = Field(default_factory=list, max_length=49)
    intervention_date: str | None = None
    start: str
    end: str
    strategy: Strategy = "moving_average_cross"
    variants: list[Variant] = Field(default_factory=list, max_length=12)
    lookback: int = Field(default=20, ge=2, le=500)
    horizon: int = Field(default=5, ge=1, le=30)
    factor: Literal["low_volatility", "momentum"] = "low_volatility"
    direction: Literal["enter", "exit"] = "enter"
    window: int = Field(default=20, ge=0, le=60)
    commission: float = Field(default=0.0003, ge=0, le=0.05)
    slippage: float = Field(default=0.0002, ge=0, le=0.05)
    sell_tax: float = Field(default=0.001, ge=0, le=0.05)
    rebalance: Literal["daily", "weekly", "monthly"] = "daily"


    @model_validator(mode="after")
    def check_scope(self) -> Self:
        """Reject reversed dates, mixed stock-pool definitions and duplicate codes.

        Returns:
            The validated scope.
        """
        date_range(self.start, self.end)
        if len(set(self.universe)) != len(self.universe):
            raise ValueError("股票池中存在重复标的")
        if self.industries and (self.universe or len(set(self.industries)) != len(self.industries)):
            raise ValueError("分行业抽样和指定证券不可混用，行业不可重复")
        return self


class Task(StrictModel):
    """One research question with prerequisites, no executable instructions."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    goal: str = Field(min_length=1, max_length=500)
    objective: Objective
    parents: list[str] = Field(default_factory=list, max_length=16)
    industry: Industry | None = None
    strategy: Strategy | None = None


    @property
    def agent(self) -> str:
        """Return the role responsible for routing this objective."""
        return "Data" if self.objective in {"prepare", "coverage"} else "Tool"


class Design(StrictModel):
    """Validate the entire dependency structure before granting access to data."""

    scope: Scope
    tasks: list[Task] = Field(min_length=1, max_length=16)


    @model_validator(mode="after")
    def validate_graph(self) -> Self:
        """Check IDs, topology, upstream data grants and method prerequisites.

        Returns:
            A bounded plan with no external dependencies.
        """
        graph = {task.id: task.parents for task in self.tasks}
        if len(graph) != len(self.tasks):
            raise ValueError("任务 ID 不可重复")
        for task in self.tasks:
            if not set(task.parents) <= graph.keys() or len(set(task.parents)) != len(task.parents):
                raise ValueError(f"{task.id} 存在未知或重复依赖")
        try:
            order = list(TopologicalSorter(graph).static_order())
        except CycleError as error:
            raise ValueError("研究任务图存在循环依赖") from error
        datasets: set[str] = set()
        by_id = {task.id: task for task in self.tasks}
        for key in order:
            task = by_id[key]
            if task.objective == "prepare" or datasets.intersection(task.parents):
                datasets.add(key)
            if task.objective not in {"coverage", "event"} and key not in datasets:
                raise ValueError(f"{key} 缺少行情准备依赖")
        if datasets and not (self.scope.universe or self.scope.industries):
            raise ValueError("请提供股票池，例如 600519.SH、000858.SZ")
        for task in self.tasks:
            if task.industry and task.industry not in self.scope.industries:
                raise ValueError("不能访问研究范围外的行业")
            if task.objective == "did" and not (
                self.scope.intervention_date and self.scope.treated_symbols
                and set(self.scope.treated_symbols) < set(self.scope.universe)
            ):
                raise ValueError("DID 需要指定处理组、对照标的和干预日期")
        if all(task.objective == "prepare" for task in self.tasks):
            raise ValueError("研究缺少分析目标")
        return self


GOALS = {
    "prepare": "检查行情质量，冻结股票池与样本期",
    "coverage": "检查本地市场数据覆盖情况",
    "market": "比较股票池的区间表现",
    "performance": "分析个股历史表现",
    "backtest": "验证策略费后收益与持有基准",
    "comparison": "在相同样本期比较策略表现",
    "robustness": "综合检验策略稳健性",
    "sensitivity": "改变策略参数检验敏感性",
    "costs": "检验交易成本变化的影响",
    "stress": "测试压力情景",
    "factor": "检验因子的横截面预测能力",
    "factors": "比较低波动与动量因子",
    "portfolio": "分析组合收益与风险",
    "allocation": "估计组合配置权重",
    "risk": "度量样本风险",
    "attribution": "分解组合风险贡献",
    "prediction": "训练预测模型并核验样本外表现",
    "event": "比较 ST 事件与同业收益",
    "did": "估计干预前后的双重差分",
}


def _symbols(text: str) -> list[str]:
    """Resolve explicit codes and known security names in order of appearance.

    Args:
        text: Question in the current conversation.

    Returns:
        Unique exchange-qualified symbols. No implicit default stock.
    """
    codes = re.finditer(r"(?<!\d)\d{6}(?:\.(?:SH|SZ))?(?!\d)", text.upper())
    matches = [(match.start(), _resolve_symbol(match[0])) for match in codes]
    with market_connection() as connection:
        names = connection.execute(
            "SELECT DISTINCT stock_name FROM stock_names WHERE length(stock_name)>=3 "
            "AND contains(?, stock_name) ORDER BY length(stock_name) DESC",
            [text],
        ).fetchall()
    for (name,) in names:
        matches.append((text.index(name), _resolve_symbol(name)))
    return list(dict.fromkeys(code for _, code in sorted(matches)))


def _objectives(text: str, previous: list[Objective]) -> list[Objective]:
    """Infer research questions locally when no valid model plan is available.

    Args:
        text: Current request.
        previous: Goals to carry over when changing only the assumptions.

    Returns:
        Ordered primary and optional ancillary objectives.
    """
    if re.search("DID|双重差分", text, re.I):
        return ["did"]
    if any(word in text for word in ("自定义", "定制", "编写代码", "连续", "中性化", "RSI", "MACD", "回归")):
        return ["custom"]
    if "戴帽" in text or "摘帽" in text:
        return ["event"]
    if "数据覆盖" in text or "数据库" in text:
        return ["coverage"]
    goals: list[Objective] = []
    if "因子" in text:
        goals.append("factors" if "动量" in text and "波动" in text else "factor")
    elif "预测" in text:
        goals.append("prediction")
    elif "组合" in text and not re.search("均线|动量|回测|策略", text):
        goals.append("allocation" if "优化" in text else "portfolio")
    elif "稳健" in text or "全面评估" in text:
        goals.append("robustness")
    elif "策略" in text or re.search(r"均线|回测|动量|\d+[/／]\d+", text):
        compare = "动量" in text and "均线" in text or len(re.findall(r"\d+[/／]\d+", text)) > 1
        goals.append("comparison" if compare else "backtest")
    if "敏感" in text and "成本" not in text:
        goals.append("sensitivity")
    if "压力" in text:
        goals.append("stress")
    if re.search("成本|手续费", text) and re.search("不同|影响|敏感|测试", text):
        goals.append("costs")
    if not goals and re.search("持有|表现|走势|行情|收益", text):
        goals.append("performance")
    if "归因" in text:
        goals.append("attribution")
    elif "风险" in text:
        goals.append("risk")
    return goals or previous or ["performance"]


def _local_scope(text: str, previous: dict, cutoff: str) -> Scope:
    """Apply explicit changes to this conversation's latest research assumptions.

    Args:
        text: User request.
        previous: Scope from this thread only.
        cutoff: Last observed session.

    Returns:
        Checked interval, universe and financial assumptions.
    """
    settings = dict(previous)
    date_pattern = r"\d{4}-\d{2}-\d{2}"
    intervention = re.search(rf"(?:干预|政策|事件)(?:日期|日|时间)?[为是：:\s]*({date_pattern})", text)
    if intervention:
        settings["intervention_date"] = intervention[1]
    try:
        patch = _local(text.replace(intervention[0], "") if intervention else text, cutoff)
    except ValueError as error:
        if "无法识别" not in str(error):
            raise
        patch = {}
    symbols = _symbols(text)
    if symbols:
        if re.search("加入|增加|加上", text):
            symbols = list(dict.fromkeys(settings.get("universe", []) + symbols))
        settings["universe"] = symbols
        settings["industries"] = []
    elif "行业" in text and (groups := [name for name in SECTORS if name in text]):
        settings.update(industries=groups, universe=[])
        if size := re.search(r"前\s*(\d+)\s*[只名家]", text):
            settings["sample_size"] = int(size[1])
    if treatment := re.search(r"处理组[为是：:\s]*([^，,。\n]+)", text):
        settings["treated_symbols"] = _symbols(treatment[1])
    for key in ("start", "end", "variants", "horizon", "window"):
        if key in patch:
            settings[key] = patch[key]
    settings.setdefault("end", cutoff)
    default_start = pd.Timestamp(settings["end"]) - pd.DateOffset(years=2)
    settings.setdefault("start", default_start.date().isoformat())
    for key in ("commission", "slippage"):
        if f"{key}_bps" in patch:
            settings[key] = patch[f"{key}_bps"] / 10000
    if match := re.search(r"(\d+)\s*日动量", text):
        settings["lookback"] = int(match[1])
    if "均线" in text or "variants" in patch:
        settings["strategy"] = "moving_average_cross"
    elif "动量" in text:
        settings["strategy"] = "momentum"
    if "因子" in text:
        settings["factor"] = "momentum" if "动量" in text else "low_volatility"
        horizon = re.search(r"(\d+)日后", text)
        settings["horizon"] = int(horizon[1]) if horizon else 1
    if "摘帽" in text or "戴帽" in text:
        settings["direction"] = "exit" if "摘帽" in text else "enter"
    for label, period in (("每日", "daily"), ("每周", "weekly"), ("每月", "monthly")):
        if label in text:
            settings["rebalance"] = period
    return Scope.model_validate(settings)


def _bind_assumptions(question: str, scope: Scope, inferred: Design) -> Design:
    """Protect user-specified parameters from defaults supplied by the model.

    Args:
        question: Current request including any explicit changes.
        scope: Deterministically parsed scope.
        inferred: Semantically planned tasks and their proposed assumptions.

    Returns:
        A validated design with explicit dates, fees and windows preserved.
    """
    fields = set(inferred.scope.model_fields_set)
    protected = {"universe", "industries"}
    if re.search(r"\d{4}-\d{2}-\d{2}|近.+年", question):
        protected.update({"start", "end"})
    if re.search(r"\d+\s*[/／]\s*\d+", question):
        protected.add("variants")
    if re.search(r"\d+\s*日动量", question):
        protected.add("lookback")
    for label, key in (("滑点", "slippage"), ("佣金", "commission")):
        if re.search(label + r"[^，。]*\d+(?:\.\d+)?\s*(?:bp|个?基点)", question, re.I):
            protected.add(key)
    overrides = inferred.scope.model_dump(include=fields - protected)
    bound = Scope.model_validate({**scope.model_dump(), **overrides})
    return Design(scope=bound, tasks=inferred.tasks)


class PlannerAgent:
    """Decompose a research goal into a validated DAG, without choosing functions."""

    def __init__(self, model: Model) -> None:
        self.model = model


    def plan(self, question: str, previous: dict) -> tuple[Design, str]:
        """Build the next study from a single conversation's goals and assumptions.

        Args:
            question: Current research request.
            previous: Last valid design in this conversation, or an empty mapping.

        Returns:
            Validated research design and decision source.
        """
        cutoff = str(MarketDataStore().inspect()["end"])
        scope = _local_scope(question, previous.get("scope", {}), cutoff)
        inferred = self.model.decide(
            "Planner",
            "只规划研究问题和依赖，不选函数。每个需要行情的任务都须依赖 prepare。"
            "prepare 已含预热、行情冻结与缺失检查。coverage 仅用于询问全库覆盖。"
            "同一股票池比较多策略时只建一个 comparison，已含所有策略回测。"
            "一个 costs 可对全部比较组各做一次成本检验。等权风险用 risk。"
            "scope.strategy 是默认策略，必须保留输入值，绝不能为 null。"
            "仅在单策略任务上填写 tasks[].strategy，其他任务请省略此字段。"
            "无依赖的分析并行，分别直接依赖 prepare。"
            "event 仅限全市场 ST 戴帽或摘帽。其他事件定义或非标准算法用 custom，"
            "同一实验的定义、计算、校验和文件导出合为一个完整 custom 任务。"
            "沿用提供的证券代码，不能猜测股票池。费用为小数，时间为 YYYY-MM-DD。",
            {"question": question, "prior": previous, "scope": scope.model_dump(), "cutoff": cutoff},
            Design,
        )
        if inferred and not scope.industries and inferred.scope.universe == scope.universe:
            if not inferred.scope.industries and all(task.industry is None for task in inferred.tasks):
                objectives = [task.objective for task in inferred.tasks]
                if "event" in objectives and not re.search(r"摘帽|戴帽|\bST\b", question, re.I):
                    # This tool scans the entire ST universe, outside a custom stock grant.
                    return self.compose(scope, ["custom"], question), "本地规划"
                return _bind_assumptions(question, scope, inferred), "模型规划"

        previous_goals = list(dict.fromkeys(
            task["objective"] for task in previous.get("tasks", []) if task["objective"] != "prepare"
        ))
        goals = _objectives(question, previous_goals)
        if len(scope.universe) > 1 or scope.industries:
            goals = ["market" if goal == "performance" else goal for goal in goals]
        return self.compose(scope, goals, question), "本地规划"


    @staticmethod
    def compose(scope: Scope, goals: list[Objective], question: str) -> Design:
        """Build independent branches over a single immutable dataset.

        Args:
            scope: Research assumptions.
            goals: Research objectives, including any reviewer supplements.
            question: Original methodological specification.

        Returns:
            A new DAG. Prior rounds are never mutated.
        """
        tasks: list[Task] = []
        for group, industry in enumerate(scope.industries or [None]):
            prefix = f"group_{group}_" if industry else ""
            label = f"{industry} · " if industry else ""
            data_id = prefix + "data"
            if any(goal not in {"event", "coverage"} for goal in goals):
                tasks.append(Task(
                    id=data_id,
                    goal=label + GOALS["prepare"],
                    objective="prepare",
                    industry=industry,
                ))
            for index, goal in enumerate(goals):
                tasks.append(Task(
                    id=f"{prefix}study_{index}",
                    objective=goal,
                    goal=(label + GOALS.get(goal, question))[:500],
                    parents=[] if goal in {"event", "coverage"} else [data_id],
                    industry=industry,
                ))
        return Design(scope=scope, tasks=tasks)
