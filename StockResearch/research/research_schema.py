"""Typed ports and fully specified, independently discoverable research primitives."""

from __future__ import annotations

from copy import deepcopy
from graphlib import CycleError, TopologicalSorter

from jsonschema import Draft202012Validator


def _number(default: float, minimum: float, maximum: float) -> dict:
    return {"type": "number", "minimum": minimum, "maximum": maximum, "default": default}


def _integer(default: int, minimum: int, maximum: int) -> dict:
    return {"type": "integer", "minimum": minimum, "maximum": maximum, "default": default}


def _choice(default: str, *choices: str) -> dict:
    return {"type": "string", "enum": [default, *choices], "default": default}


def _tool(
    output_type: str,
    description: str,
    inputs: dict[str, str],
    parameters: dict[str, dict],
) -> dict:
    return {
        "output_type": output_type,
        "description": description,
        "inputs": {
            name: {"type": kind.rstrip("?"), "required": not kind.endswith("?")}
            for name, kind in inputs.items()
        },
        "parameters": {"type": "object", "properties": parameters, "additionalProperties": False},
    }


TOOLS = {
    "tail_risk": _tool(
        "signal",
        "逐股估计每日历史模拟预期损失 ES。高值代表尾部损失更大，低风险选股应按升序。输出当日 VaR、ES、偏度、超额峰度及 JB 检验。",
        {"prices": "market"},
        {"window": _integer(126, 20, 756), "probability": _number(0.05, 0.01, 0.25)},
    ),
    "stationarity": _tool(
        "diagnostics",
        "对期末各股的连续对数价格或对数收益做 ADF 与 KPSS 检验，附一阶自相关、实际样本及缺失原因。",
        {"prices": "market"},
        {"window": _integer(126, 30, 756), "series": _choice("log_return", "log_price")},
    ),
    "optimize_factors": _tool(
        "signal",
        "仅用已到期的截面 Rank IC 估计因子均值与收缩协方差，在单因子上限和多头约束下滚动求解组合。输入为已统一好坏方向的因子，输出逐股综合信号、因子权重和拟合审计。",
        {
            "prices": "market",
            "factor_1": "signal",
            "factor_2": "signal",
            "factor_3": "signal?",
            "factor_4": "signal?",
        },
        {
            "window": _integer(126, 20, 756),
            "horizon": _integer(5, 1, 63),
            "refit_every": _integer(21, 1, 126),
            "min_observations": _integer(20, 5, 756),
            "risk_aversion": _number(4, 0.01, 100),
            "shrinkage": _number(0.2, 0, 1),
            "max_weight": _number(1, 0.25, 1),
        },
    ),
    "factor": _tool(
        "signal",
        "从本地因子库取得开源或研究者发布的逐日逐股因子。provider 与 name 取自因子目录；"
        "如 qlib/roc20 或 research/momentum。library_revision 固定本地发布，factor_snapshot_id 固定行情对齐后的快照。",
        {"prices": "market"},
        {
            "provider": {"type": "string", "minLength": 1},
            "name": {"type": "string", "minLength": 1},
            "factor_snapshot_id": {"type": "string", "minLength": 1},
            "library_revision": {"type": "string", "pattern": "^fl_[0-9a-f]{64}$"},
        },
    ),
    "learn": _tool(
        "signal",
        "从上游自定义的1至4个因子训练股票池联合模型，滚动重估；只使用已实现的持有期标签，输出年化算术预期收益和训练审计。",
        {
            "prices": "market",
            "feature_1": "signal",
            "feature_2": "signal?",
            "feature_3": "signal?",
            "feature_4": "signal?",
        },
        {
            "method": _choice("ridge", "gradient_boosting", "elastic_net"),
            "elastic_alpha": _number(0.0001, 0.0000001, 1),
            "l1_ratio": _number(0.5, 0.001, 1),
            "window": _integer(126, 10, 756),
            "horizon": _integer(5, 1, 63),
            "refit_every": _integer(21, 1, 126),
            "min_observations": _integer(40, 10, 5000),
            "ridge_penalty": _number(2, 0.0001, 10000),
            "trees": _integer(50, 5, 200),
            "max_depth": _integer(2, 1, 6),
            "learning_rate": _number(0.05, 0.001, 1),
        },
    ),
    "factor_code": _tool(
        "signal",
        "在固定日线模板上计算已试算的因子函数体，可由 generate_factor 生成。",
        {"prices": "market"},
        {"body": {"type": "string", "minLength": 1, "maxLength": 4000}},
    ),
    "expression": _tool(
        "signal",
        "自定义时点可见的股票因子表达式。示例：rank(ret(close, 20)) - rank(std(ret(close, 1), 20))。",
        {"prices": "market"},
        {
            "formula": {
                "type": "string",
                "minLength": 1,
                "maxLength": 1000,
                "description": "字段 close（前复权收盘价）、volume（股）；算术 + - * /，比较 < <= > >=；"
                "lag/diff/ret/mean/std/ema/zscore(x,窗口), corr(x,y,窗口), rank(x) 截面百分位, "
                "log(x), abs(x), clip(x,下界,上界), where(条件,真值,假值)。窗口是历史交易日。",
                "default": "rank(ret(close, 20))",
            }
        },
    ),
    "signal": _tool(
        "signal",
        "从当时可见的复权行情估计趋势、反转、波动或下一持有期的预测收益。",
        {"prices": "market"},
        {
            "method": _choice(
                "momentum",
                "reversal",
                "trend",
                "volatility",
                "ewma",
                "ar1",
                "autoregression",
                "ridge",
                "capm",
                "garch",
            ),
            "window": _integer(60, 5, 756),
            "ar_order": _integer(3, 1, 10),
            "horizon": _integer(5, 1, 63),
            "refit_every": _integer(20, 1, 126),
            "ridge_penalty": _number(2, 0.0001, 10000),
            "risk_free_rate": _number(0.02, -0.2, 1),
            "market_premium": _number(0.06, -0.5, 1),
        },
    ),
    "transform": _tool(
        "signal",
        "对当日股票截面做排名、标准化或数值变换。",
        {"signal": "signal"},
        {
            "method": _choice(
                "rank",
                "zscore",
                "negate",
                "clip",
            ),
            "bound": _number(3, 0.001, 1000),
        },
    ),
    "combine": _tool(
        "signal",
        "在共同日期与标的上合并两条预测。",
        {"left": "signal", "right": "signal"},
        {"left_weight": _number(0.5, -10, 10), "right_weight": _number(0.5, -10, 10)},
    ),
    "strategy": _tool(
        "weights",
        "按 direction 对合格股票的 score 排序选前 K 只。低估值或低波动偏好用 ascending 选择最低分；"
        "强动量或高预测收益用 descending 选择最高分，旧图默认 descending。"
        "可将因子接入 gate 进行择时，仅当 gate > threshold 才持仓。"
        "同一因子可同时连接 score 和 gate。equal 等权；proportional 须搭配 descending，按正分数比例分配。"
        "单股仓位受限，未分配预算持现。无股票合格时生成清仓目标，交给 backtest 次日开盘执行。",
        {"prices": "market", "score": "signal", "gate": "signal?"},
        {
            "mode": _choice("equal", "proportional"),
            "direction": _choice("descending", "ascending"),
            "threshold": _number(0, -1e12, 1e12),
            "top_k": _integer(5, 1, 1000),
            "max_weight": _number(1, 0.001, 1),
            "gross_exposure": _number(1, 0, 1),
            "frequency": _choice("daily", "weekly", "monthly"),
        },
    ),
    "timing_overlay": _tool(
        "weights",
        "在基础组合调仓日按逐股信号择时。信号为正时保留原权重，其余预算持现。",
        {"weights": "weights", "gate": "signal"},
        {},
    ),
    "allocate": _tool(
        "weights",
        "以可用预测及历史或预测协方差构建受限目标权重。",
        {"prices": "market", "alpha": "signal?", "risk": "signal?"},
        {
            "method": _choice(
                "mean_variance",
                "equal",
                "top_k",
                "min_variance",
                "risk_parity",
                "max_sharpe",
                "black_litterman",
            ),
            "frequency": _choice("weekly", "daily", "monthly"),
            "lookback": _integer(60, 10, 756),
            "max_weight": _number(0.35, 0.001, 1),
            "top_k": _integer(3, 1, 1000),
            "risk_aversion": _number(4, 0.01, 1000),
            "alpha_mode": _choice("rank", "annual_return"),
            "view_confidence": _number(0.5, 0, 1),
            "alpha_strength": _number(0.12, 0, 2),
            "cov_shrinkage": _number(0.20, 0, 1),
            "target_volatility": _number(0, 0, 3),
            "gross_exposure": _number(1, 0.01, 1),
            "max_turnover": _number(2, 0.001, 2),
            "risk_free_rate": _number(0.02, -0.2, 1),
        },
    ),
    "backtest": _tool(
        "backtest",
        "按下一交易日开盘执行目标，逐笔核算现金、股份、费用及滑点。",
        {"prices": "market", "weights": "weights"},
        {
            "initial_capital": _number(1_000_000, 1000, 1e12),
            "commission_bps": _number(2.5, 0, 100),
            "minimum_commission": _number(5, 0, 1000),
            "slippage_bps": _number(5, 0, 100),
            "other_fee_bps": _number(0.1, 0, 100),
            "stamp_tax": {"type": "boolean", "default": True},
            "max_participation": _number(0.05, 0.0001, 1),
            "risk_free_rate": _number(0.02, -0.2, 1),
        },
    ),
    "compare": _tool(
        "comparison",
        "按相同样本对照两个账本并计算主动风险与相对净值。",
        {"left": "backtest", "right": "backtest"},
        {},
    ),
    "evaluate": _tool(
        "diagnostics",
        "用已实现的未来收益核验截面 Rank IC、分位数组收益和覆盖率。",
        {"prices": "market", "signal": "signal"},
        {"horizon": _integer(5, 1, 63), "groups": _integer(3, 2, 10)},
    ),
}


TOOLS["factor_code"]["parameters"]["required"] = ["body"]
TOOLS["factor"]["parameters"]["required"] = ["provider", "name"]


# Proportional sizing uses the positive score itself as a portfolio preference.
TOOLS["strategy"]["parameters"]["not"] = {
    "properties": {"direction": {"const": "ascending"}, "mode": {"const": "proportional"}},
    "required": ["direction", "mode"],
}


def tool_catalog() -> list[dict]:
    """Return a fresh list of JSON tool schemas with input port types and parameter defaults."""
    return [{"name": name, **deepcopy(spec)} for name, spec in TOOLS.items()]


def ordered_nodes(plan: dict) -> list[dict]:
    """Validate an arbitrary research DAG and return topologically sorted nodes.

    Args:
        plan: JSON object containing a name and nodes. Each node binds named inputs
            to a producer's ID. The built-in market input is named market.

    Returns:
        Ordered copies with parameter defaults applied.

    Raises:
        ValueError: An ID, parameter, edge type or graph dependency is invalid.
    """
    import math
    import re

    if (
        not isinstance(plan, dict)
        or not isinstance(plan.get("name"), str)
        or not plan["name"].strip()
    ):
        raise ValueError("研究计划需要非空名称。")
    nodes = plan.get("nodes")
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 48:
        raise ValueError("研究计划应包含 1 至 48 个节点。")
    registered: dict[str, dict] = {}
    for node in nodes:
        if not isinstance(node, dict) or set(node) - {"id", "tool", "inputs", "params"}:
            raise ValueError("节点只接受 id、tool、inputs 和 params。")
        name = node.get("id")
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,63}", name)
            or name == "market"
            or name in registered
        ):
            raise ValueError(f"节点 ID 无效或重复：{name!r}。")
        tool = node.get("tool")
        if not isinstance(tool, str) or tool not in TOOLS:
            raise ValueError(f"节点 {name} 调用了未登记的工具 {tool!r}。")
        spec = TOOLS[tool]
        params = node.get("params", {})
        error = next(Draft202012Validator(spec["parameters"]).iter_errors(params), None)
        if error or any(isinstance(v, float) and not math.isfinite(v) for v in params.values()):
            raise ValueError(f"节点 {name} 参数无效：{error.message if error else '数值必须有限'}")
        inputs = node.get("inputs")
        ports = spec["inputs"]
        if (
            not isinstance(inputs, dict)
            or set(inputs) - set(ports)
            or any(p not in inputs for p, definition in ports.items() if definition["required"])
        ):
            raise ValueError(f"节点 {name} 的输入端口无效，可用端口 {list(ports)}。")
        defaults = {
            k: v["default"] for k, v in spec["parameters"]["properties"].items() if "default" in v
        }
        registered[name] = {**node, "inputs": dict(inputs), "params": {**defaults, **params}}
        if tool == "optimize_factors":
            factors = [v for k, v in inputs.items() if k.startswith("factor_")]
            if len(set(v for v in factors if isinstance(v, str))) != len(factors):
                raise ValueError(f"节点 {name} 的因子输入须互不重复。")
            if registered[name]["params"]["max_weight"] * len(factors) < 1 - 1e-10:
                raise ValueError(f"节点 {name} 的单因子上限不足以构成满权重组合。")
        if tool == "allocate" and registered[name]["params"]["method"] == "black_litterman":
            if "alpha" not in inputs:
                raise ValueError(f"节点 {name} 的 Black–Litterman 配置需要上游 alpha 观点。")
        if tool == "factor_code":
            from StockResearch.models.factor_code import check_factor_code

            check_factor_code(params["body"])
        if tool == "expression":
            from StockResearch.expressions import validate_formula

            validate_formula(registered[name]["params"]["formula"])
    graph = {}
    for name, node in registered.items():
        graph[name] = set()
        for port, parent in node["inputs"].items():
            if not isinstance(parent, str) or parent != "market" and parent not in registered:
                raise ValueError(f"节点 {name} 引用了未知输入 {parent!r}。")
            kind = (
                "market" if parent == "market" else TOOLS[registered[parent]["tool"]]["output_type"]
            )
            if kind != TOOLS[node["tool"]]["inputs"][port]["type"]:
                raise ValueError(f"{name}.{port} 与 {parent} 的类型 {kind} 不匹配。")
            if parent != "market":
                graph[name].add(parent)
    try:
        return [registered[name] for name in TopologicalSorter(graph).static_order()]
    except CycleError as error:
        raise ValueError("研究计划存在循环依赖。") from error


def validate_plan(plan: dict) -> None:
    """Check node schemas and graph edges before a study can be run."""
    ordered_nodes(plan)
