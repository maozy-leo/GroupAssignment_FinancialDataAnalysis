"""Registered, composable research tools. Only the data nodes touch the live database."""

import pandas as pd

from financial_core import BacktestConfig, backtest, baseline, predict
from financial_core.data import MarketDataStore
from financial_core.events import study_st

from .contracts import Invocation, Node, Plan, Tables, Tool, ToolRegistry


def warmup_days(plan: Plan) -> int:
    """Return required preceding sessions for a validated plan."""
    warmup = 300 if plan.mode == "predict" else 1
    if plan.formula:
        from execution import lookback

        warmup = lookback(plan.formula)
    elif plan.mode in {"backtest", "compare"}:
        warmup = max(item.slow for item in plan.variants)
    return warmup


def _prepare(call: Invocation) -> Tables:
    plan = call.plan
    frame = MarketDataStore().prices(
        [plan.symbol],
        plan.start,
        plan.end,
        warmup=warmup_days(plan),
    )
    return {"prices": frame}


def _signal(call: Invocation) -> Tables:
    from execution import evaluate_signal

    return {"signal": evaluate_signal(call.inputs["data"]["prices"], call.plan.formula)}


def _backtest(call: Invocation) -> Tables:
    plan = call.plan
    windows = call.node.variant.model_dump() if call.node.variant else {}
    config = BacktestConfig(
        commission_bps=plan.commission_bps,
        sell_tax_bps=plan.sell_tax_bps,
        slippage_bps=plan.slippage_bps,
        annual_risk_free_rate=plan.annual_risk_free_rate,
        oos_start=plan.oos_start,
        **windows,
    )
    return backtest(
        call.inputs["data"]["prices"],
        plan.start,
        plan.end,
        config,
        signal=call.inputs.get("signal", {}).get("signal"),
    )


def _compare(call: Invocation) -> Tables:
    """Compare only identical daily dates, symbols, splits and benchmarks.

    Args:
        call: Two or more backtests sharing the same plan and snapshot.

    Returns:
        Summary table with one row per variant, without selecting a winner.
    """
    columns = ["date", "symbol", "segment", "net_buy_hold_equity"]
    index = next(iter(call.inputs.values()))["equity"][columns]
    summaries: list[pd.DataFrame] = []
    for task_id, result in call.inputs.items():
        if not result["equity"][columns].equals(index):
            raise ValueError("INCOMPARABLE_WINDOW · 标的、评分日、分段或基准不一致")
        summaries.append(result["metrics"].assign(variant=task_id))
    return {"comparison": pd.concat(summaries, ignore_index=True)}


def _predict(call: Invocation) -> Tables:
    return predict(
        call.inputs["data"]["prices"],
        call.plan.start,
        call.plan.end,
        horizon=call.plan.horizon,
    )


def _baseline(call: Invocation) -> Tables:
    return baseline(call.inputs["data"]["prices"], call.plan.start, call.plan.end)


def _event(call: Invocation) -> Tables:
    return study_st(
        call.plan.start,
        call.plan.end,
        direction=call.plan.mode.removeprefix("st_"),
        window=call.plan.window,
    )


REGISTRY = ToolRegistry([
    Tool(
        "data.prepare",
        "读取一个标的的评分区间与预热行情",
        (),
        "MarketData",
        _prepare,
    ),
    Tool(
        "market.baseline",
        "计算区间收益、波动率和回撤",
        ("MarketData",),
        "Baseline",
        _baseline,
    ),
    Tool(
        "signal.formula",
        "在独立进程校验并计算受限信号表达式",
        ("MarketData",),
        "Signal",
        _signal,
    ),
    Tool(
        "strategy.ma_backtest",
        "日频双均线择时回测",
        ("MarketData",),
        "Ledger",
        _backtest,
    ),
    Tool(
        "strategy.signal_backtest",
        "用已核验的自定义信号回测",
        ("MarketData", "Signal"),
        "Ledger",
        _backtest,
    ),
    Tool(
        "experiment.compare",
        "验证日期及计费基准后比较多个账本",
        ("Ledger...",),
        "Comparison",
        _compare,
    ),
    Tool(
        "prediction.walk_forward",
        "单标的时序交叉验证及上涨概率",
        ("MarketData",),
        "Forecast",
        _predict,
    ),
    Tool(
        "event.st_study",
        "全市场 ST 戴帽或摘帽的同行业比较",
        (),
        "EventStudy",
        _event,
    ),
])


def compile_plan(plan: Plan) -> list[Node]:
    """Expand one study into a bounded DAG of named, typed calls.

    Args:
        plan: One validated plan with explicit financial assumptions.

    Returns:
        A sequence ready for execution in dependency order.
    """
    if plan.mode.startswith("st_"):
        return REGISTRY.validate([Node("event", "event.st_study")])

    nodes = [Node("data", "data.prepare")]
    if plan.mode == "baseline":
        nodes.append(Node("baseline", "market.baseline", ("data",)))
    elif plan.mode == "predict":
        nodes.append(Node("predict", "prediction.walk_forward", ("data",)))
    elif plan.formula:
        nodes.append(Node("signal", "signal.formula", ("data",)))
        nodes.append(Node("custom", "strategy.signal_backtest", ("data", "signal")))
    else:
        ledgers: list[str] = []
        for variant in plan.variants:
            name = f"ma_{variant.fast}_{variant.slow}"
            ledgers.append(name)
            node = Node(
                task_id=name,
                tool="strategy.ma_backtest",
                parents=("data",),
                variant=variant,
            )
            nodes.append(node)
        if plan.mode == "compare":
            nodes.append(Node("compare", "experiment.compare", tuple(ledgers)))
    return REGISTRY.validate(nodes)
