"""Research design and bounded acyclic plans, independent of L2 tool names."""

from __future__ import annotations

from collections import Counter
from graphlib import CycleError, TopologicalSorter
import re
from typing import Annotated, Literal, Self

import pandas as pd
from pydantic import Field, model_validator

from financial_core.data import MarketDataStore, date_range, market_connection
from financial_core.selection import SECTORS
from research_tools.contracts import StrictModel, Variant
from research_tools.strategies import Multiplier

from .model import Model


Strategy = Literal["moving_average_cross", "momentum", "buy_and_hold"]
Industry = Literal["银行", "医药", "科技"]
DATE = r"\d{4}-\d{2}-\d{2}"
CHANGE_VALUE = (
    r"(?:改[为成到至用]|调整[到为至]|设置?为|换成|(?:提高|降低|上调|下调|延长|缩短)[到至])"
)
ASSIGNMENT = rf"\s*(?:{CHANGE_VALUE}|为|是|[:：])?\s*"
HOLD_OTHER_SETTINGS = (
    r"(?:其余|其他|其它)(?:条件|参数|假设|设置)?(?:保持)?不变|(?:只|仅)(?:把|将|调整|修改|改变)"
)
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
    horizons: list[Annotated[int, Field(ge=1, le=120)]] = Field(default_factory=list, max_length=12)
    groups: int | None = Field(default=None, ge=2, le=20)
    include_composite: bool = False
    factor: Literal["low_volatility", "momentum"] = "low_volatility"
    direction: Literal["enter", "exit"] = "enter"
    window: int = Field(default=20, ge=0, le=60)
    commission: float = Field(default=0.0003, ge=0, le=0.05)
    slippage: float = Field(default=0.0002, ge=0, le=0.05)
    sell_tax: float = Field(default=0.001, ge=0, le=0.05)
    cost_multipliers: list[Multiplier] = Field(
        default_factory=lambda: [1.0, 2.0, 3.0],
        min_length=2,
        max_length=20,
    )
    rebalance: Literal["daily", "weekly", "monthly"] = "daily"
    max_weight: float = Field(default=1.0, gt=0, le=1)
    oos_start: str | None = None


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
        if len(set(self.horizons)) != len(self.horizons):
            raise ValueError("预测期限不得重复")
        if len(set(self.cost_multipliers)) != len(self.cost_multipliers):
            raise ValueError("成本倍数不得重复")
        if self.oos_start:
            date_range(self.oos_start, self.end)
            if self.oos_start <= self.start:
                raise ValueError("样本外起始日必须晚于估计样本起始日")
        return self


class Task(StrictModel):
    """One research question with prerequisites, no executable instructions."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    goal: str = Field(min_length=1, max_length=500)
    objective: Objective
    parents: list[str] = Field(default_factory=list, max_length=16)
    industry: Industry | None = None
    strategy: Strategy | None = None
    custom_predictor: str | None = Field(default=None, min_length=1, max_length=80)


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
            if task.custom_predictor and task.objective != "custom":
                raise ValueError("指定的非内置预测模型需要自定义研究任务")
            if task.industry and task.industry not in self.scope.industries:
                raise ValueError("不能访问研究范围外的行业")
            if any(by_id[parent].industry != task.industry for parent in task.parents):
                raise ValueError("各行业的任务不能读写其他行业的行情")
            if task.objective == "prediction" and any(day > 30 for day in self.scope.horizons):
                raise ValueError("机器学习预测期须在 1 至 30 个交易日内")
            if task.objective == "did" and not (
                self.scope.intervention_date and self.scope.treated_symbols
                and set(self.scope.treated_symbols) < set(self.scope.universe)
            ):
                raise ValueError("DID 需要指定处理组、对照标的和干预日期")
        if all(task.objective == "prepare" for task in self.tasks):
            raise ValueError("研究缺少分析目标")
        if self.scope.industries and any(task.industry for task in self.tasks):
            if {task.industry for task in self.tasks} != set(self.scope.industries):
                raise ValueError("分行业规划须完整覆盖所有行业")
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


def _resolve_symbol(symbol: str) -> str:
    """Resolve a ticker or security name to one exchange-qualified symbol.

    Args:
        symbol: Ticker with optional exchange or a stock name from market data.

    Returns:
        Unique SH or SZ symbol. Ambiguous matches raise a ValueError.
    """
    symbol = symbol.strip().upper()
    if re.fullmatch(r"\d{6}\.(?:SH|SZ)", symbol):
        return symbol
    rows = MarketDataStore().search(symbol)
    exact = [row for row in rows if symbol in (row["symbol"][:6], row["name"].upper())]
    if len(exact or rows) != 1:
        raise ValueError(f"无法唯一识别证券 {symbol}，请使用带交易所的沪深股票代码")
    return (exact or rows)[0]["symbol"]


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
    if "逻辑回归" in text and "预测" in text and "量价" in text:
        return ["prediction"]
    if "最小方差" in text and "样本外" in text:
        return ["allocation"]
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
    if re.search("成本|手续费", text) and re.search("不同|影响|敏感|测试|检验|倍", text):
        goals.append("costs")
    if not goals and re.search("持有|表现|走势|行情|收益", text):
        goals.append("performance")
    if "归因" in text:
        goals.append("attribution")
    elif "风险" in text:
        goals.append("risk")
    return goals or previous or ["performance"]


def _date_range_options(text: str, cutoff: str) -> dict[str, str]:
    """Separate the experiment period from intervention and holdout cutoffs.

    Args:
        text: Research question, possibly changing only one dated assumption.
        cutoff: Most recent available market session in YYYY-MM-DD format.

    Returns:
        Explicit date fields to merge into the conversation's research scope.
    """
    options: dict[str, str] = {}
    # A revised split can be the only date in the question. It must never
    # replace the start of the period from which the training sample is built.
    split = r"样本外(?:的)?(?:起始日期|起始日|开始日期|开始日|起点|起始|开始|切分点|日期|从)"
    for field, pattern in (
        ("intervention_date", rf"(?:干预|政策|事件)(?:日期|日|时间|时点)?{ASSIGNMENT}({DATE})"),
        ("oos_start", rf"{split}{ASSIGNMENT}({DATE})"),
        ("oos_start", rf"({DATE})\s*(?:起|开始)\s*(?:作为|为)?样本外"),
        ("end", rf"(?:截止日|结束日|终点|截至){ASSIGNMENT}({DATE})"),
    ):
        if match := re.search(pattern, text):
            options[field] = match[1]
            text = text[:match.start()] + text[match.end():]
    dates = re.findall(DATE, text)
    if dates:
        options["start"] = dates[0]
    if len(dates) >= 2:
        options["end"] = dates[1]
    if match := re.search(r"近([一二两三四五]|[0-9]+)年", text):
        digits = "一二三四五"
        token = match[1].replace("两", "二")
        years = int(token) if token.isdigit() else digits.index(token) + 1
        if not 1 <= years <= 100:
            raise ValueError("近几年应为 1 至 100 的整数")
        options["start"] = (pd.Timestamp(cutoff) - pd.DateOffset(years=years)).date().isoformat()
        options["end"] = cutoff
    return options


def _study_options(text: str) -> dict:
    """Extract numerical grids and holdout constraints stated in a question.

    Args:
        text: Current question with decimal multipliers and session counts.

    Returns:
        Only explicit fields, suitable for merging with an earlier design.
    """
    options: dict = {}
    for label, field in (
        ("滑点", "slippage"),
        ("佣金", "commission"),
        ("(?:卖出税费|印花税)", "sell_tax"),
    ):
        pattern = label + ASSIGNMENT + r"(\d+(?:\.\d+)?)\s*(?:bp|个?基点)"
        if cost := re.search(pattern, text, re.I):
            options[field] = float(cost[1]) / 10000

    separator = r"\s*(?:、|,|，|和|及|与)\s*"
    number = r"\d+(?:\.\d+)?"
    costs = re.search(
        rf"成本[^\d。]{{0,12}}({number}(?:{separator}{number})+)\s*倍", text
    )
    if costs:
        options["cost_multipliers"] = [float(item) for item in re.findall(number, costs[1])]
    lookback = r"(?:回看|回溯)(?:窗口|周期|期|天数)?|(?:因子|动量|低波动)(?:计算)?(?:窗口|周期)"
    if history := re.search(rf"(?:{lookback}){ASSIGNMENT}(\d+)", text):
        options["lookback"] = int(history[1])
    elif history := re.search(r"(\d+)\s*日(?:动量|低波动)", text):
        options["lookback"] = int(history[1])

    unit = r"\s*个?(?:交易)?[日天]"
    periods = rf"(\d+(?:(?:{unit})?{separator}\d+)*){unit}"
    horizons = re.search(rf"(?:未来|预测(?:期限|期|窗口|周期)?|前瞻期){ASSIGNMENT}{periods}", text)
    if not horizons and ("预测" in text or "因子" in text):
        horizons = re.search(periods + r"后", text)
    if not horizons and "预测" in text and "lookback" not in options:
        horizons = re.search(periods, text)
    if horizons:
        days = [int(item) for item in re.findall(r"\d+", horizons[1])]
        # The tool adapter gives the grid priority, even for a single-day revision.
        options["horizons"] = days
        if days[0] <= 30:
            options["horizon"] = days[0]
    if "戴帽" in text or "摘帽" in text:
        if window := re.search(r"(\d+)\s*个?(?:交易)?[日天]", text):
            options["window"] = int(window[1])
    if "因子" in text and (groups := re.search(r"(\d+|[二三四五六七八九十])\s*组", text)):
        token = groups[1]
        options["groups"] = int(token) if token.isdigit() else "一二三四五六七八九十".index(token) + 1
    if "因子" in text and re.search(r"等权(?:合成|复合)|(?:复合|合成)因子", text):
        options["include_composite"] = True
    if cap := re.search(r"(?:单股|单只)[^\d，。]{0,10}(\d+(?:\.\d+)?)\s*[%％]", text):
        options["max_weight"] = float(cap[1]) / 100
    return options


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
    settings.update(_date_range_options(text, cutoff))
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
    # A follow-up may name both groups just to say they are unchanged.
    if symbols and (treatment := re.search(r"处理组[为是：:\s]*([^，,。\n]+)", text)):
        treated = _symbols(treatment[1].split("对照组", 1)[0])
        if treated:
            settings["treated_symbols"] = treated
    settings.setdefault("end", cutoff)
    default_start = pd.Timestamp(settings["end"]) - pd.DateOffset(years=2)
    settings.setdefault("start", default_start.date().isoformat())
    pairs = re.findall(r"(?<!\d)(\d{1,3})\s*[/／]\s*(\d{1,4})(?!\d)", text)
    if pairs:
        settings["variants"] = [Variant(fast=int(fast), slow=int(slow)) for fast, slow in pairs]
    if "均线" in text or pairs:
        settings["strategy"] = "moving_average_cross"
    elif "动量" in text and "因子" not in text:
        settings["strategy"] = "momentum"
    if "因子" in text:
        if "动量" in text or "低波动" in text:
            settings["factor"] = "momentum" if "动量" in text else "low_volatility"
        settings.setdefault("horizon", 1)
    if "摘帽" in text or "戴帽" in text:
        settings["direction"] = "exit" if "摘帽" in text else "enter"
    for label, period in (("日", "daily"), ("周", "weekly"), ("月", "monthly")):
        if f"每{label}" in text or f"{label}频" in text:
            settings["rebalance"] = period
    settings.update(_study_options(text))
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
    protected = {"universe", "industries", *_study_options(question)}
    if re.search(HOLD_OTHER_SETTINGS, question):
        return Design(scope=scope, tasks=inferred.tasks)
    if scope.industries:
        protected.add("sample_size")
    if scope.treated_symbols:
        protected.update({"treated_symbols", "intervention_date"})
    if re.search("每[日周月]|[日周月]频", question):
        protected.add("rebalance")
    if re.search(rf"{DATE}|近.+年", question):
        protected.update({"start", "end"})
        protected.update(_date_range_options(question, scope.end))
    if re.search(r"\d+\s*[/／]\s*\d+", question):
        protected.add("variants")
    overrides = inferred.scope.model_dump(include=fields - protected)
    bound = Scope.model_validate({**scope.model_dump(), **overrides})
    return Design(scope=bound, tasks=inferred.tasks)


def _expand_industries(design: Design) -> Design:
    """Apply a shared model-designed DAG independently to each frozen industry.

    Args:
        design: Planner response with either a common graph or separate branches.

    Returns:
        A plan with unambiguous task IDs, parents and per-industry data grants.
    """
    groups = design.scope.industries
    if not groups or any(task.industry for task in design.tasks):
        return design
    tasks = []
    for index, industry in enumerate(groups):
        names = {node.id: f"group_{index}_{i}" for i, node in enumerate(design.tasks)}
        for node in design.tasks:
            fields = node.model_dump()
            fields.update(
                id=names[node.id],
                parents=[names[parent] for parent in node.parents],
                industry=industry,
                goal=f"{industry} · {node.goal}"[:500],
            )
            tasks.append(Task.model_validate(fields))
    return Design(scope=design.scope, tasks=tasks)


def _scope_methods(question: str, design: Design) -> Design:
    """Separate cross-sectional predictive power from classifier training.

    Args:
        question: The unmodified user request.
        design: Validated model proposal, before industry expansion.

    Returns:
        The requested factor and risk branches without an unrequested classifier.
        Explicit training requests remain separate and cannot be dropped.
    """
    objectives = {task.objective for task in design.tasks}
    if not objectives.intersection({"factor", "factors"}):
        return design
    explicit_model = re.search(r"逻辑回归|分类|训练|机器学习|预测模型|AUC|F1", question, re.I)
    attribution = "风险归因" in question and "attribution" not in objectives
    tasks = []
    for task in design.tasks:
        if task.objective == "prediction" and "因子" in question and not explicit_model:
            continue
        if task.objective == "risk" and attribution and "归因" in task.goal:
            task = task.model_copy(update={"objective": "attribution"})
        tasks.append(task)
    return Design(scope=design.scope, tasks=tasks)


def _replace_predictor(question: str, tasks: list[dict]) -> list[dict] | None:
    """Keep the requested classifier when revising a previous prediction.

    Args:
        question: Follow-up that may change both the estimator and its horizon.
        tasks: Serialized tasks from the previous design, never mutated.

    Returns:
        Revised tasks, or None if there is no explicit classifier change.
    """
    replacement = re.search(
        r"(?:模型|分类器)\s*(?:改用|换用|改为|改成|换成|换为|替换为)\s*([^，,。；;！？\n]+)",
        question,
    )
    if not replacement:
        return None
    targets = [
        i for i, task in enumerate(tasks)
        if task["objective"] == "prediction" or task.get("custom_predictor")
    ]
    if not targets:
        return None
    if len(targets) > 1:
        raise ValueError("上一轮有多个预测任务，请指定需要更换模型的研究。")

    name = replacement[1].strip()
    is_builtin = bool(re.fullmatch(r"(?:量价)?逻辑回归|logistic\s*regression", name, re.I))
    index = targets[0]
    revised = tasks.copy()
    revised[index] = {
        **tasks[index],
        "objective": "prediction" if is_builtin else "custom",
        "custom_predictor": None if is_builtin else name,
        "goal": f"用{name}进行量价涨跌预测，按指定期限进行扩张窗口样本外验证",
    }
    return revised


def _parameter_revision(question: str, previous: dict, scope: Scope) -> Design | None:
    """Recognize a controlled rerun of the preceding study.

    Args:
        question: Current request, including any explicit change in assumptions.
        previous: A preceding experiment's serialized design, or an empty mapping.
        scope: Locally resolved settings after applying the user's changes.

    Returns:
        The original graph under the revised settings, or None for a new design.
    """
    if not previous.get("tasks") or re.search("新增|另外|另做|追加|增加|加入|改做|同时做", question):
        return None
    before = previous["scope"]
    changed = {key for key, value in scope.model_dump().items() if before.get(key) != value}
    if changed.intersection({"universe", "industries", "treated_symbols", "strategy"}):
        return None
    if revised := _replace_predictor(question, previous["tasks"]):
        return Design.model_validate({"scope": scope, "tasks": revised})
    if not re.search(HOLD_OTHER_SETTINGS, question) and not re.search(CHANGE_VALUE, question):
        if changed not in ({"oos_start"}, {"intervention_date"}):
            return None
    if not changed and not _study_options(question):
        return None

    return Design.model_validate({"scope": scope, "tasks": previous["tasks"]})


def _branches(design: Design) -> Counter:
    """Identify equivalent tasks independently of generated names and ordering.

    Args:
        design: Single-sample or industry-expanded research graph.

    Returns:
        Multiplicity of each branch and its immediate prerequisite objectives.
    """
    by_id = {task.id: task.objective for task in design.tasks}
    return Counter(
        (
            task.industry,
            task.objective,
            task.strategy,
            task.custom_predictor,
            tuple(sorted(by_id[parent] for parent in task.parents)),
        )
        for task in design.tasks
    )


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
        revision = _parameter_revision(question, previous, scope)
        inferred = self.model.decide(
            "Planner",
            "只规划研究问题和依赖，不选函数。每个需要行情的任务都须依赖 prepare。"
            "prepare 已含预热、行情冻结与缺失检查。coverage 仅用于询问全库覆盖。"
            "同一股票池比较多策略时只建一个 comparison，已含所有策略回测。"
            "一个 costs 可对全部比较组各做一次成本检验。等权风险用 risk。"
            "有多个行业时只输出一份通用任务图，tasks 的 industry 均省略，系统会按行业展开。"
            "下列标准能力已内置，请勿拆分为 custom 或重复计算："
            "factors 一次完成动量、低波动与可选横截面标准化等权合成因子的所有 horizons 的 "
            "IC、Rank IC、分组收益与图。"
            "等权风险归因独立用 attribution。因子预测力仅指截面检验，不可附加分类器。"
            "prediction 只支持一个证券，明确要求分类训练时才使用，一次覆盖所有 horizons 的量价逻辑回归、"
            "去除越界标签、扩张窗口训练、逐折和基准评估。"
            "指定其他预测模型时必须用 custom，在 custom_predictor 中填写模型名称，"
            "仅调整预测期限时保留此前指定的模型。其他任务省略 custom_predictor。"
            "did 含日收益双重差分、干预前趋势、中点安慰剂和图。"
            "allocation 含最小方差、单股约束，提供 oos_start 时还包含样本外等权对比、"
            "风险贡献和图，无须另建风险或组合任务。"
            "保留输入 scope 的数值、样本、费用和窗口，尤其是 horizons 和 cost_multipliers。"
            "若用户仅调整实验参数，沿用 prior 中原有任务类型和依赖，更新目标中的相关数值。"
            "scope.strategy 是默认策略，必须保留输入值，绝不能为 null。"
            "仅在单策略任务上填写 tasks[].strategy，其他任务请省略此字段。"
            "无依赖的分析并行，分别直接依赖 prepare。"
            "event 仅限全市场 ST 戴帽或摘帽。其他事件定义或非标准算法用 custom，"
            "同一实验的定义、计算、校验和文件导出合为一个完整 custom 任务。"
            "沿用提供的证券代码，不能猜测股票池。费用为小数，时间为 YYYY-MM-DD。",
            {"question": question, "prior": previous, "scope": scope.model_dump(), "cutoff": cutoff},
            Design,
        )
        if (
            inferred
            and set(inferred.scope.universe) == set(scope.universe)
            and set(inferred.scope.industries) == set(scope.industries)
        ):
            if revision:
                # A request such as “change prediction horizons” can belong to
                # a factor study. Never silently substitute a new classifier DAG.
                candidate = _expand_industries(inferred)
                if _branches(candidate) == _branches(revision):
                    return Design(scope=scope, tasks=candidate.tasks), "模型规划"
                return revision, "本地规划"
            objectives = [task.objective for task in inferred.tasks]
            if "event" in objectives and not re.search(r"摘帽|戴帽|\bST\b", question, re.I):
                # This tool scans the entire ST universe, outside a custom stock grant.
                return self.compose(scope, ["custom"], question), "本地规划"
            bound = _bind_assumptions(question, scope, inferred)
            return _expand_industries(_scope_methods(question, bound)), "模型规划"

        if revision:
            return revision, "本地规划"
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
