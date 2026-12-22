"""Research design and bounded acyclic plans, independent of L2 tool names."""

from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
import json
import re
from typing import Annotated, Literal, Self

import pandas as pd
from pydantic import Field, JsonValue, ValidationError, model_validator

from financial_core.data import MarketDataStore, date_range, market_connection
from financial_core.selection import SECTORS
from research_tools import RESEARCH_REGISTRY
from research_tools.contracts import StrictModel, Variant
from research_tools.strategies import Multiplier, Strategy
from research_tools.universe import Industry

from .event_plans import EventPlan, event_options
from .market_plans import ROLLING_QUESTION, SERIES_QUESTION, TREE_MODELS, market_steps, tree_name
from .model import Model


DATE = r"\d{4}-\d{2}-\d{2}"
ASOF_QUERY = re.compile(r"时点查询|时点取数|严格早于|as[_ -]?of|最近有效观测", re.I)
FACTOR_GROUPS = (
    "因子预测中的 N 组收益默认指每个因子按当日横截面排名分 N 组，分别计算各组未来平均收益，"
    "与 IC、Rank IC、各期限和图表同属一个因子实验。除非明确要求，不构建因子组合或净值。"
    "若另要求独立等权组合归因，使用整个冻结股票池等权，不依赖因子排名、分组或持仓。"
)
CHANGE_VALUE = (
    r"(?:改[为成到至用]|调整?[到为至]|设置?为|换成|(?:提高|降低|上调|下调|延长|缩短)[到至])"
)
ASSIGNMENT = rf"\s*(?:{CHANGE_VALUE}|为|是|[:：])?\s*"
HOLD_OTHER_SETTINGS = (
    r"(?:其余|其他|其它)(?:条件|参数|假设|设置)?(?:保持)?不变|(?:只|仅)(?:把|将|调整|修改|改变)"
)
Objective = Literal[
    "prepare", "coverage", "market", "performance", "backtest", "comparison",
    "robustness", "sensitivity", "costs", "stress", "factor", "factors",
    "portfolio", "allocation", "risk", "attribution", "prediction", "event",
    "did", "custom", "study", "limits", "benchmark", "quality", "asof",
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
    event_windows: list[Annotated[int, Field(ge=0, le=60)]] = Field(default_factory=list, max_length=9)
    events: EventPlan | None = None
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
        if self.event_windows and max(self.event_windows) != self.window:
            raise ValueError("事件窗口应覆盖所有要求的期限")
        if len(set(self.cost_multipliers)) != len(self.cost_multipliers):
            raise ValueError("成本倍数不得重复")
        if self.oos_start:
            date_range(self.oos_start, self.end)
            if self.oos_start <= self.start:
                raise ValueError("样本外起始日必须晚于估计样本起始日")
        return self


class Step(StrictModel):
    """One registered operation proposed by Tool Agent."""

    tool: str
    inputs: dict[str, JsonValue] = Field(default_factory=dict)


class Experiment(StrictModel):
    """A method and a prospective test, independent of the implementation."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    goal: str = Field(min_length=1, max_length=500)
    validation: str = Field(min_length=1, max_length=300)
    source: Literal["prices", "coverage", "st_events", "market_events"] = "prices"
    parents: list[str] = Field(default_factory=list, max_length=15)
    custom_predictor: str | None = Field(default=None, min_length=1, max_length=80)


class ExperimentPlan(StrictModel):
    """A set of experiments to meet the current round's evidence requirements."""

    experiments: list[Experiment] = Field(min_length=1, max_length=16)
    scope_updates: dict[str, JsonValue] = Field(default_factory=dict)


class Task(StrictModel):
    """A question, its dependencies and an optional registry route, never source code."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    # Each proposal is bounded by Experiment. One executable task can serve
    # multiple proposals, preserving their distinct goals and validation criteria.
    goal: str = Field(min_length=1, max_length=16 * 502)
    objective: Objective
    parents: list[str] = Field(default_factory=list, max_length=16)
    industry: Industry | None = None
    strategy: Strategy | None = None
    custom_predictor: str | None = Field(default=None, min_length=1, max_length=80)
    validation: str | None = Field(
        default=None,
        max_length=16 * 302,
        exclude_if=lambda value: value is None,
    )
    route: list[Step] | None = Field(
        default=None,
        max_length=6,
        exclude_if=lambda value: value is None,
    )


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
            tools = {step.tool for step in task.route or []}
            if task.objective == "event" and (self.scope.universe or self.scope.industries):
                raise ValueError("全市场事件研究不能混用指定证券或行业抽样，请单独提出全市场研究。")
            if task.route is not None and task.objective != ("study" if tools else "custom"):
                raise ValueError("工具选择与任务授权不一致")
            if task.custom_predictor and task.objective != "custom":
                raise ValueError("指定的非内置预测模型需要自定义研究任务")
            if task.industry and task.industry not in self.scope.industries:
                raise ValueError("不能访问研究范围外的行业")
            if any(by_id[parent].industry != task.industry for parent in task.parents):
                raise ValueError("各行业的任务不能读写其他行业的行情")
            if (task.objective == "prediction" or tools & {"train_predictor", *TREE_MODELS}) and any(
                day > 30 for day in self.scope.horizons
            ):
                raise ValueError("机器学习预测期须在 1 至 30 个交易日内")
            if (task.objective == "did" or "estimate_did" in tools) and not (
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
    "event": "研究全市场事件与对照组的相对表现",
    "limits": "核对涨跌停价与触板记录",
    "benchmark": "计算股票池日频基准",
    "quality": "检查逐股行情覆盖、停牌和极端收益",
    "asof": "核对截止日前的最近有效观测",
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
    """Infer research questions for the offline planner.

    Args:
        text: Current request.
        previous: Goals to carry over when changing only the assumptions.

    Returns:
        Ordered primary and optional ancillary objectives.
    """
    if re.search("数据质量|行情质量|缺失检查", text):
        return ["quality"]
    if ASOF_QUERY.search(text):
        return ["asof"]
    if "基准" in text and re.search("构建|编制|市值加权|等权基准", text) and not re.search("策略|回测", text):
        return ["benchmark"]
    if re.search("涨停价|跌停价|一字板", text):
        return ["limits"]
    event_followup = "event" in previous and re.search("匹配|安慰剂|DID|双重差分|事件窗口", text, re.I)
    if event_options(text) or event_followup:
        return ["event"]
    if re.search("DID|双重差分", text, re.I):
        return ["did"]
    if "逻辑回归" in text and "预测" in text and "量价" in text:
        return ["prediction"]
    if "最小方差" in text and "样本外" in text:
        return ["allocation"]
    if any(word in text for word in ("自定义", "定制", "编写代码", "连续", "中性化", "RSI", "MACD", "回归")):
        return ["custom"]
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
    if not goals and re.search("持有|表现|走势|行情|收益|年化波动率|最大回撤|夏普比率", text):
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
    dates = re.findall(DATE, text)
    if ASOF_QUERY.search(text) and len(dates) == 1:
        # The only date in a point-in-time question is the exclusive cutoff.
        return {"end": dates[0]}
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
    # Resolve a unique internal holdout boundary named after the sample range.
    if "样本外" in text and len(dates) >= 3:
        splits = {date for date in dates[2:] if dates[0] < date < dates[1]}
        if len(splits) == 1:
            options.setdefault("oos_start", splits.pop())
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
    # In an explicit "from X to Y" revision the old value is context, not the
    # requested constraint. Preserve ranges and grids that have no change verb.
    number = r"\d+(?:\.\d+)?"
    text = re.sub(
        rf"(?:从|由)?\s*{number}\s*(?:[%％]|bp|个?基点|个?交易日|日)\s*(?={CHANGE_VALUE}\s*\d)",
        "",
        text,
        flags=re.I,
    )
    for label, field in (
        ("滑点", "slippage"),
        ("佣金", "commission"),
        ("(?:卖出税费|印花税)", "sell_tax"),
    ):
        pattern = label + ASSIGNMENT + r"(\d+(?:\.\d+)?)\s*(?:bp|个?基点)"
        if cost := re.search(pattern, text, re.I):
            options[field] = float(cost[1]) / 10000

    separator = r"\s*(?:、|,|，|和|及|与)\s*"
    costs = re.search(
        rf"成本[^\d。]{{0,12}}({number}(?:{separator}{number})+)\s*倍", text
    )
    if costs:
        options["cost_multipliers"] = [float(item) for item in re.findall(number, costs[1])]
    lookback = r"(?:回看|回溯)(?:窗口|周期|期|天数)?|(?:因子|动量|低波动)(?:计算)?(?:窗口|周期)"
    # Forecast estimation windows are separate from the shorter signal lookback.
    if not SERIES_QUESTION.search(text):
        history = re.search(rf"(?:{lookback}){ASSIGNMENT}(\d+)", text)
        history = history or re.search(r"(\d+)\s*日(?:动量|低波动)", text)
        if history:
            options["lookback"] = int(history[1])

    unit = r"\s*个?(?:交易)?[日天]"
    periods = rf"(\d+(?:(?:{unit})?{separator}\d+)*){unit}"
    horizons = re.search(rf"(?:未来|预测(?:期限|期|窗口|周期)?|前瞻期){ASSIGNMENT}{periods}", text)
    if not horizons and ("预测" in text or "因子" in text):
        horizons = re.search(periods + r"后", text)
    if not horizons and "预测" in text and "lookback" not in options and not SERIES_QUESTION.search(text):
        horizons = re.search(periods, text)
    if horizons:
        days = [int(item) for item in re.findall(r"\d+", horizons[1])]
        # The tool adapter gives the grid priority, even for a single-day revision.
        options["horizons"] = days
        if days[0] <= 30:
            options["horizon"] = days[0]
    if event_options(text) or "事件窗口" in text:
        # A suspension length or a sample period is not a post-event horizon.
        event_text = re.sub(DATE, "", text)
        window = re.search(rf"(?:事件窗口|后){ASSIGNMENT}{periods}", event_text)
        if not window:
            window = re.search(periods, re.sub(rf"停牌\s*\d+{unit}", "", event_text))
        if window:
            days = list(dict.fromkeys(int(item) for item in re.findall(r"\d+", window[1])))
            options.update(window=max(days), event_windows=days if len(days) > 1 else [])
    if "因子" in text and (groups := re.search(r"(\d+|[二三四五六七八九十])\s*组", text)):
        token = groups[1]
        options["groups"] = int(token) if token.isdigit() else "一二三四五六七八九十".index(token) + 1
    if "因子" in text and re.search(r"等权(?:合成|复合)|(?:复合|合成)因子", text):
        options["include_composite"] = True
    bound = r"(?:单股|单只(?:股票|证券)?)(?:的)?(?:持仓)?(?:权重)?(?:上限|最高|不得超过|不超过|最多)"
    if cap := re.search(rf"{bound}{ASSIGNMENT}({number})\s*[%％]", text):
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
    groups = [name for name in SECTORS if name in text] if "行业" in text else []
    if symbols:
        if re.search("加入|增加|加上", text):
            symbols = list(dict.fromkeys(settings.get("universe", []) + symbols))
        settings["universe"] = symbols
        settings["industries"] = []
    elif groups:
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
    # A ratio such as a 1/6 risk share is not a pair of moving average windows.
    pairs = []
    if previous.get("variants") or re.search(r"均线|回测|策略|窗口|\bMA\b", text, re.I):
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
    if not previous and ROLLING_QUESTION.search(text):
        settings["lookback"] = 252
    settings.update(_study_options(text))
    if event_options(text) and not (symbols or groups) and "全市场" in text:
        settings.update(universe=[], industries=[])
    has_pool = settings.get("universe") or settings.get("industries")
    settings["events"] = None if has_pool else event_options(text, previous.get("events"))
    return Scope.model_validate(settings)


def _bind_scope(question: str, scope: Scope, updates: dict) -> Scope:
    """Protect explicit user constraints while allowing semantic parameter parsing.

    Args:
        question: Current request including any explicit changes.
        scope: Deterministically parsed scope.
        updates: Proposed updates to the parsed assumptions.

    Returns:
        Bound scope with explicit dates, fees and windows preserved.
    """
    # Strategy is the legacy default for moving average vs momentum only.
    # The online tool route explicitly declares its method on every task.
    protected = {"universe", "industries", "strategy", "events", "event_windows", *_study_options(question)}
    if scope.event_windows:
        protected.add("window")
    if not scope.events and SERIES_QUESTION.search(question):
        protected.update({"window", "lookback"})
    if ROLLING_QUESTION.search(question):
        # A trading-session interval and a per-notional fee belong to each
        # rolling scenario, independently of the legacy signal calendar.
        protected.update({"rebalance", "window", "cost_multipliers"})
    if re.search(HOLD_OTHER_SETTINGS, question):
        return scope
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
    # An expanding-window evaluation does not imply a separate holdout date.
    split = updates.get("oos_start")
    if not isinstance(split, str) or split not in question or not scope.start < split <= scope.end:
        protected.add("oos_start")
    # An empty model-supplied grid carries no new assumption. Preserve the
    # validated defaults or inherited horizons, windows and cost scenarios.
    overrides = {
        key: value for key, value in updates.items()
        if key in Scope.model_fields and key not in protected and value not in (None, [])
    }
    return Scope.model_validate({**scope.model_dump(), **overrides})


def _industry_template(record: dict) -> dict:
    """Show the planner a single template for identical historical industry branches.

    Args:
        record: Serialized prior design, potentially from an older version.

    Returns:
        A planning view with local dependency IDs. Heterogeneous graphs are preserved.
    """
    groups = record.get("scope", {}).get("industries", [])
    tasks = record.get("tasks", [])
    if not groups or not tasks or any(task.get("industry") not in groups for task in tasks):
        return record

    template = []
    for group in groups:
        branch = [task for task in tasks if task["industry"] == group]
        names = {task["id"]: f"template_{i}" for i, task in enumerate(branch)}
        normalized = [
            {
                **task,
                "id": names[task["id"]],
                "parents": [names[parent] for parent in task["parents"]],
                "goal": task["goal"].removeprefix(f"{group} · "),
                "industry": None,
            }
            for task in branch
        ]
        if not normalized or (template and normalized != template):
            return record
        template = normalized
    return {**record, "tasks": template}


def _merge_equivalent_tasks(design: Design) -> Design:
    """Coalesce identical registered computations before replicating the graph.

    Args:
        design: Validated, routed experiments sharing a frozen scope.

    Returns:
        A DAG with every surviving edge redirected to the retained computation.
        Custom programs cannot be compared by their empty routes and remain distinct.
    """
    from .operators import _expand_route

    tasks = {task.id: task for task in design.tasks}
    order = TopologicalSorter({key: task.parents for key, task in tasks.items()})
    aliases: dict[str, str] = {}
    seen: dict[tuple, str] = {}
    for key in order.static_order():
        task = tasks[key]
        parents = list(dict.fromkeys(aliases.get(parent, parent) for parent in task.parents))
        tasks[key] = task.model_copy(update={"parents": parents})
        if not task.route:
            continue
        try:
            operations = _expand_route(design.scope, task.route)
        except ValueError:
            # Leave invalid calls to the execution and repair loop for diagnostics.
            continue
        calls = tuple(json.dumps(call.model_dump(), sort_keys=True) for call in operations)
        # Reversed signal grids have the same effect on frozen prices. Preserve
        # order for any composition that consumes a preceding step's artifact.
        if all("dataset_id" in RESEARCH_REGISTRY[call.tool].model.model_fields for call in operations):
            calls = tuple(sorted(set(calls)))
        signature = (task.industry, frozenset(parents), calls)
        representative = seen.setdefault(signature, key)
        if representative == key:
            continue
        aliases[key] = representative
        retained = tasks[representative]
        combined = {}
        for field in ("goal", "validation"):
            values = [getattr(retained, field), getattr(task, field)]
            combined[field] = "。".join(dict.fromkeys(filter(None, values))) or None
        tasks[representative] = retained.model_copy(update=combined)
    return Design(scope=design.scope, tasks=[node for key, node in tasks.items() if key not in aliases])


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
                goal=f"{industry} · {node.goal}",
            )
            tasks.append(Task.model_validate(fields))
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
        or any(step["tool"] in {"train_predictor", *TREE_MODELS} for step in task.get("route") or [])
    ]
    if not targets:
        return None
    if len(targets) > 1:
        raise ValueError("上一轮有多个预测任务，请指定需要更换模型的研究。")

    name = replacement[1].strip()
    is_builtin = bool(re.fullmatch(r"(?:量价)?逻辑回归|logistic\s*regression", name, re.I))
    tree = tree_name(name)
    index = targets[0]
    revised = tasks.copy()
    revised[index] = {
        **tasks[index],
        "objective": "study" if tree else "prediction" if is_builtin else "custom",
        "route": [{"tool": "compare_tree_models", "inputs": {"models": [tree]}}] if tree else None,
        "custom_predictor": None if is_builtin or tree else name,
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
    if changed.intersection({"universe", "industries", "treated_symbols", "strategy", "events"}):
        return None
    if revised := _replace_predictor(question, previous["tasks"]):
        return Design.model_validate({"scope": scope, "tasks": revised})
    if not re.search(HOLD_OTHER_SETTINGS, question) and not re.search(CHANGE_VALUE, question):
        if changed not in ({"oos_start"}, {"intervention_date"}):
            return None
    if not changed and not _study_options(question):
        return None

    return Design.model_validate({"scope": scope, "tasks": previous["tasks"]})


class PlannerAgent:
    """Decompose a research goal into a validated DAG, without choosing functions."""

    def __init__(self, model: Model) -> None:
        self.model = model


    def adapt(
        self,
        question: str,
        previous: dict,
        state: dict,
    ) -> Design:
        """Design a new experiment graph using the requested outputs and evidence.

        Args:
            question: Original request including any clarification.
            previous: Last reviewed design from the selected conversation.
            state: Current research intent, historical findings and review feedback.

        Returns:
            Validated graph with a Tool Agent decision for each experiment.
        """
        # Operators depend on the graph contracts in this module.
        from .operators import ToolAgent

        original = state.get("design") or {}
        if original:
            scope = Scope.model_validate(original["scope"])
        else:
            cutoff = str(MarketDataStore().inspect()["end"])
            scope = _local_scope(question, previous.get("scope", {}), cutoff)

        rounds = state.get("rounds") or []
        current = rounds[-1]["experiment"] if rounds else question
        proposal = self.model.decide(
            "Planner",
            "为 current_experiment 设计最少且充分的计算实验。question 是完整用户约束，"
            "如有先后阶段，本轮不得提前执行后续阶段。"
            "若当前 followup 为 conditional 或 counterexample，只做前置测量，后续实验由审查结果决定。"
            "围绕 research.requirements 中本轮需完成的要求，goal 写方法、参数和所需观察量。"
            "calculation 直接计算指定值，validation 说明如何核对口径和数值，无需假设或另设对照。"
            "study 的 validation 只写如何用已有观察量检验假设，"
            "不得自行新增输出、统计检验或明细要求，描述性比较无需显著性检验。"
            "复用已核验的 evidence。补充实验只填补证据缺口，修复时依据错误重做被排除的整轮实验。"
            "严禁根据收益择优调参。原问题仅调整参数时继承 prior 的方法、样本和其他条件。"
            "能力摘要供参考，允许提出任意新方法，不指定工具名，不编写程序。"
            "同一方法的多期限、对照组、作图和 CSV 合为一项。基准比较与额外敏感性实验分开。"
            "单项能力已覆盖的主检验、验证、诊断与图表必须合并为一个实验。"
            "不需要额外建图表或文字解释任务，识别局限、证据解读交给报告员。"
            "独立的组合风险归因与其他研究分别建任务。普通组合风险分析不附加归因或收益研究。"
            f"{FACTOR_GROUPS}"
            "成本检验不附加历史最差窗口，策略对比不附加买入持有对照，除非用户明确要求。"
            "优先遵守用户原文，不为分组毛收益添加费后回测，不为已有图表另做自定义图。"
            "parents 仅可引用本轮其他 experiments 的 id，不填历史任务、数据或工具，默认 []。"
            "禁止将准备行情、划分预热、冻结样本、检查缺失或数据覆盖作为分析实验或其 parents。"
            "仅当用户单独查询全库覆盖时才安排 coverage。"
            "允许预热时，实验明确使用评分期前的可用行情，不能在窗口计算前截断。"
            "Data 已依据 scope 完成选股、冻结和质量检查，分行业时只针对单个已冻结行业撰写目标与验证，"
            "系统自动复制到所有行业。历史证据按行业分列，禁止按行业重复建任务。"
            "量价方向预测内置逻辑回归、决策树、随机森林、GBDT，可按共同时间折对比、消融或校准。"
            "这些分类器、时间序列预测和组合配置均不填 custom_predictor。"
            "仅未注册的分类器须填 custom_predictor 模型名。"
            "收益率自回归与波动率预测的训练窗口只写在 goal 中，scope.window 专用于事件研究。"
            "滚动资产配置的回看期用 lookback。样本外起始日统一写入 oos_start。"
            "滚动配置的每组调仓间隔（交易日数）、买卖费率（基点）必须写进 goal，"
            "不得填入 scope_updates 的 rebalance、commission 或 cost_multipliers。"
            "source 默认 prices，全库覆盖查询用 coverage。全市场戴帽、摘帽、复牌、涨跌停、"
            "极端上涨或下跌用 market_events，全部事件类别放在一个实验。"
            "默认 ST 用逐日行业对照，明确匹配时用条件 Logit，其余事件用最近邻。"
            "该事件实验自动完成检测、特征、匹配、窗口对比及指定的 DID，无需单独建任务。"
            "首轮 scope_updates 须补足完整 question 明确给出而 scope 未识别的参数，"
            "包括条件触发的后续阶段，费用用小数。仅明确指定独立切分日才填 oos_start。"
            "不得自选证券、修改用户的样本或虚构数据。后续轮 scope 已冻结，请留空 scope_updates。"
            "需要子样本或不同检验口径时在实验目标中明确，不改变原始样本和主检验口径。",
            {
                "question": question,
                "current_experiment": current,
                "prior": _industry_template(previous) if not original else {},
                "scope": scope.model_dump(),
                "research": {**state, "design": _industry_template(original)} if original else state,
                "capabilities": [
                    {
                        "method": item["description"],
                        "included": item["capabilities"],
                        "outputs": item["artifacts"],
                    }
                    for item in RESEARCH_REGISTRY.catalog()
                    if item["category"] != "data"
                ],
            },
            ExperimentPlan,
        )
        if proposal is None:
            raise ValueError("未收到有效的本轮实验计划，无法确认方法和检验标准。")
        if not original:
            scope = _bind_scope(question, scope, proposal.scope_updates)
        try:
            graph = self._graph(question, scope, proposal)
        except ValidationError as error:
            revised = self.model.decide(
                "Planner",
                "仅修复本轮任务图结构。保留原实验目的和口径。parents 只能引用同一轮的"
                "其他实验 id，独立实验填 []，系统自动添加数据依赖。不允许跨轮依赖。",
                {
                    "experiments": [item.model_dump() for item in proposal.experiments],
                    "error": error.errors(include_input=False, include_url=False)[0]["msg"],
                },
                ExperimentPlan,
            )
            if revised is None:
                raise ValueError("未能修复研究任务图，请核对实验依赖") from error
            graph = self._graph(question, scope, revised)
        routed = ToolAgent(self.model).route(question, graph, current)
        return _expand_industries(_merge_equivalent_tasks(routed))


    @staticmethod
    def _graph(question: str, scope: Scope, proposal: ExperimentPlan) -> Design:
        """Translate method proposals into a bounded DAG with explicit data grants.

        Args:
            question: Original user authorization.
            scope: Immutable sample and common assumptions.
            proposal: Experimental dependencies without implementation choices.

        Returns:
            A single graph ready for capability matching, before industry expansion.
        """
        tasks: list[Task] = []
        if any(item.source == "prices" for item in proposal.experiments):
            tasks.append(Task(id="frozen_prices", objective="prepare", goal=GOALS["prepare"]))
        for item in proposal.experiments:
            parents = list(item.parents)
            if item.source == "prices":
                if "frozen_prices" not in parents:
                    parents.insert(0, "frozen_prices")
                objective = "custom" if item.custom_predictor else "study"
            elif item.source in {"st_events", "market_events"}:
                if not scope.events:
                    raise ValueError("本次研究未指定全市场事件类型")
                objective = "event"
            else:
                objective = "coverage"
            tasks.append(Task(
                id=item.id,
                goal=item.goal,
                validation=item.validation,
                objective=objective,
                parents=parents,
                custom_predictor=item.custom_predictor,
            ))
        return Design(scope=scope, tasks=tasks)


    def plan(self, question: str, previous: dict) -> Design:
        """Build an offline graph with no model calls or code delegation.

        Args:
            question: Current research request.
            previous: Last valid design in this conversation, or an empty mapping.

        Returns:
            Validated offline research design.
        """
        cutoff = str(MarketDataStore().inspect()["end"])
        scope = _local_scope(question, previous.get("scope", {}), cutoff)
        if revision := _parameter_revision(question, previous, scope):
            return revision
        steps = market_steps(question, scope.universe)
        if steps:
            task = Task(
                id="analysis",
                objective="study",
                goal=question,
                parents=["data"],
                route=[Step(tool=tool, inputs=inputs) for tool, inputs in steps],
            )
            data = Task(id="data", goal=GOALS["prepare"], objective="prepare")
            return _expand_industries(Design(scope=scope, tasks=[data, task]))
        previous_goals = list(dict.fromkeys(
            task["objective"] for task in previous.get("tasks", []) if task["objective"] != "prepare"
        ))
        goals = _objectives(question, previous_goals)
        if (scope.universe or scope.industries) and re.search(
            r"(?:涨停|跌停).{0,6}(?:次数|几次|记录|日期|天数)|(?:几次|多少次).{0,4}(?:涨停|跌停)",
            question,
        ):
            goals = ["limits"]
        if len(scope.universe) > 1 or scope.industries:
            goals = ["market" if goal == "performance" else goal for goal in goals]
        return self.compose(scope, goals, question)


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
        if any(goal not in {"event", "coverage"} for goal in goals):
            tasks.append(Task(id="data", goal=GOALS["prepare"], objective="prepare"))
        for index, goal in enumerate(goals):
            tasks.append(Task(
                id=f"study_{index}",
                objective=goal,
                goal=GOALS.get(goal, question)[:500],
                parents=[] if goal in {"event", "coverage"} else ["data"],
            ))
        return _expand_industries(Design(scope=scope, tasks=tasks))
