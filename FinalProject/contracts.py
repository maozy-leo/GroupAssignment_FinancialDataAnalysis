"""Validated request and result contracts shared by Dash, CLI, and research tools."""

import math
import json
from copy import deepcopy
from datetime import date
from typing import Any

from jsonschema import Draft202012Validator


STOCKS = ["600036.SH", "600690.SH", "601117.SH", "601318.SH", "300253.SZ"]
ETF = "510050.SH"
BOND = "511520.SH"
INDEX = "000300.SH"
MARKET = "course_and_assignment1_v1"
SIMULATED = "simulated_v1"

TASK_LABELS = {
    "portfolio_comparison": "五股组合优化",
    "strategy_backtest": "ETF 策略回测",
    "volatility_forecast": "波动率预测",
    "combined_allocation": "股债配置对照",
}
COMMON = {"risk_free_rate_annual": 0.02, "cost_bps_per_side": 10}
PRESETS = {
    "portfolio_comparison": (
        "B",
        STOCKS,
        "weekly",
        "2019-01-01",
        "2024-11-03",
        {
            **COMMON,
            "lookback_bars": 104,
            "rebalance_frequency": "monthly",
            "max_weight": 0.3,
            "mean_shrinkage": 0.0,
        },
    ),
    "strategy_backtest": (
        "C",
        [ETF],
        "daily",
        "2025-01-02",
        "2026-10-16",
        {
            **COMMON,
            "fast_window": 20,
            "slow_window": 120,
            "probability_threshold": 0.5,
            "lookback_bars": 120,
            "forecast_horizon": 1,
            "classifier": "logistic",
        },
    ),
    "volatility_forecast": (
        "D",
        [INDEX],
        "daily",
        "2025-01-02",
        "2026-10-16",
        {"lookback_bars": 120, "interval_level": 0.90, "forecast_horizon": 1},
    ),
    "combined_allocation": (
        "B",
        [ETF, BOND],
        "daily",
        "2025-01-02",
        "2026-10-16",
        {
            **COMMON,
            "lookback_bars": 120,
            "rebalance_frequency": "weekly",
            "max_weight": 1.0,
            "mean_shrinkage": 0.0,
            "risk_budget": 0.10,
            "probability_threshold": 0.50,
        },
    ),
}
PARAMETER_RULES = {
    "lookback_bars": {"type": "integer", "minimum": 20, "maximum": 1000},
    "fast_window": {"type": "integer", "minimum": 2, "maximum": 200},
    "slow_window": {"type": "integer", "minimum": 3, "maximum": 500},
    "risk_free_rate_annual": {"type": "number", "minimum": -0.2, "maximum": 0.5},
    "cost_bps_per_side": {"type": "number", "minimum": 0, "maximum": 100},
    "max_weight": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
    "mean_shrinkage": {"type": "number", "minimum": 0, "maximum": 1},
    "risk_budget": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
    "probability_threshold": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
    "interval_level": {"type": "number", "minimum": 0.50, "maximum": 0.99},
    "forecast_horizon": {"type": "integer", "minimum": 1, "maximum": 20},
    "classifier": {"enum": ["logistic", "decision_tree"]},
    "rebalance_frequency": {"enum": ["weekly", "monthly"]},
}
REQUIRED_RESULT = {"agent", "as_of", "universe", "params", "metrics", "conclusion", "risk"}


class ResearchError(ValueError):
    """An expected research failure with a machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def preset(task: str) -> dict:
    """Build a fresh request for a supported research task.

    Args:
        task: Registered task name.

    Returns:
        Independently editable JSON-compatible request.
    """
    if task not in PRESETS:
        raise ResearchError("INVALID_REQUEST", f"未知研究任务 {task!r}")
    topic, instruments, frequency, start, end, parameters = PRESETS[task]
    return {
        "schema_version": "1.0",
        "query": TASK_LABELS[task],
        "topic": topic,
        "task": task,
        "instruments": list(instruments),
        "frequency": frequency,
        "start": start,
        "end": end,
        "snapshot_id": MARKET,
        "parameters": deepcopy(parameters),
        "allow_simulated_fallback": False,
    }


def validate_request(request: dict) -> dict:
    """Normalize a research request and check constraints before submission.

    Args:
        request: JSON object using the published preset fields.

    Returns:
        Normalized request with explicit effective defaults.

    Raises:
        ResearchError: An input, date, or portfolio constraint is invalid.
    """
    if not isinstance(request, dict) or not isinstance(request.get("task"), str):
        raise ResearchError("INVALID_REQUEST", "请选择研究任务。")
    result = preset(request["task"])
    if set(request) - set(result):
        raise ResearchError("INVALID_REQUEST", "请求含未登记字段。")
    parameters = request.get("parameters", {})
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {k: PARAMETER_RULES[k] for k in result["parameters"]},
    }
    errors = list(Draft202012Validator(schema).iter_errors(parameters))
    if errors:
        raise ResearchError(
            "INVALID_REQUEST", f"参数错误 {errors[0].json_path} {errors[0].message}"
        )
    if any(isinstance(v, float) and not math.isfinite(v) for v in parameters.values()):
        raise ResearchError("INVALID_REQUEST", "数值参数必须有限。")
    for key in ("frequency", "topic", "schema_version"):
        if request.get(key, result[key]) != result[key]:
            raise ResearchError("INVALID_REQUEST", f"{key} 与任务预设不一致。")
    result.update({k: deepcopy(v) for k, v in request.items() if k != "parameters"})
    result["parameters"].update(parameters)
    try:
        start = date.fromisoformat(result["start"])
        end = date.fromisoformat(result["end"])
    except (ValueError, TypeError) as error:
        raise ResearchError("INVALID_REQUEST", "日期须为 YYYY-MM-DD。") from error
    if start >= end:
        raise ResearchError("INVALID_REQUEST", "结束日期须晚于开始日期。")
    if start.isoformat() != result["start"] or end.isoformat() != result["end"]:
        raise ResearchError("INVALID_REQUEST", "日期格式应为 YYYY-MM-DD。")
    symbols = result["instruments"]
    if not isinstance(symbols, list) or not symbols or not all(isinstance(s, str) for s in symbols):
        raise ResearchError("INVALID_REQUEST", "请提供非空标的代码列表。")
    valid = {
        "portfolio_comparison": STOCKS,
        "strategy_backtest": [ETF],
        "volatility_forecast": [ETF, INDEX],
        "combined_allocation": [ETF, BOND],
    }
    task = result["task"]
    if len(set(symbols)) != len(symbols) or set(symbols) - set(valid[task]):
        raise ResearchError("INVALID_REQUEST", f"请从 {', '.join(valid[task])} 中选择互异标的。")
    if task == "combined_allocation" and symbols != [ETF, BOND]:
        raise ResearchError("INVALID_REQUEST", "股债实验需要依次选择 50ETF 和政金债 ETF。")
    if task in {"volatility_forecast", "strategy_backtest"} and len(symbols) != 1:
        raise ResearchError("INVALID_REQUEST", "每次请选择一个标的。")
    if result["snapshot_id"] not in (MARKET, SIMULATED):
        raise ResearchError("INVALID_REQUEST", "快照未登记。")
    if not isinstance(result["allow_simulated_fallback"], bool):
        raise ResearchError("INVALID_REQUEST", "模拟数据降级选项应为布尔值。")
    if not isinstance(result["query"], str) or not 0 < len(result["query"].strip()) <= 1500:
        raise ResearchError("INVALID_REQUEST", "研究问题须包含 1 至 1500 个字符。")
    params = result["parameters"]
    if "max_weight" in params and params["max_weight"] * len(symbols) < 1 - 1e-10:
        raise ResearchError("INFEASIBLE_CONSTRAINTS", "单资产权重上限之和小于 100%，无法满仓。")
    if "fast_window" in params and params["fast_window"] >= params["slow_window"]:
        raise ResearchError("INVALID_REQUEST", "短均线窗口必须小于长均线窗口。")
    return result


def validate_result(result: dict[str, Any]) -> None:
    """Check required course fields before publishing an analysis.

    Args:
        result: Individual tool result with finite scalar metrics.

    Returns:
        None on success.
    """
    if not isinstance(result, dict) or not REQUIRED_RESULT.issubset(result):
        raise ResearchError("TOOL_FAILED", "分析工具须返回七字段 JSON 对象。")
    if not all(isinstance(result[k], str) and result[k] for k in ("agent", "as_of", "conclusion")):
        raise ResearchError("TOOL_FAILED", "分析标识、时点和结论须为非空文本。")
    if not all(
        isinstance(result[k], list)
        and result[k]
        and all(isinstance(item, str) and item for item in result[k])
        for k in ("universe", "risk")
    ):
        raise ResearchError("TOOL_FAILED", "标的列表和风险列表须包含有效文本。")
    if (
        not isinstance(result["params"], dict)
        or not isinstance(result["metrics"], dict)
        or not result["metrics"]
    ):
        raise ResearchError("TOOL_FAILED", "分析结果字段、指标或风险说明缺失。")
    for name, value in result["metrics"].items():
        if isinstance(value, (int, float)) and not math.isfinite(value):
            raise ResearchError("UNDEFINED_REQUIRED_METRIC", f"{name} 为非有限值。")
    try:
        json.dumps(result, allow_nan=False)
    except (ValueError, TypeError) as error:
        raise ResearchError("TOOL_FAILED", "分析结果无法序列化为标准 JSON。") from error
