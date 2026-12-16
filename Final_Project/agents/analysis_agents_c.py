#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 【C 选题】量化策略与机器学习 —— 本文件属于 C 选题，不是 E 选题
"""C 选题（量化策略与机器学习）——分析 Agents（7 个必需字段 + topic=C）。

结构说明：
  - 核心计算在 ../c_analysis/scripts/c_core.py（数据读取、指标、回测、ML 的 CV）；
  - 本文件只做 @tool 包装：参数校验、异常转换、7 个必需字段 + topic=C 输出；
  - 默认标的：510050.SH（50ETF），默认读取 ../c_analysis/data/price_510050.csv；
    也可传入 csv_path 使用其他 CSV，或在本地没有数据时回退读取 DuckDB。

三个 Agent：
  baseline_market : 区间收益 / 年化波动 / 最大回撤
  ma_backtest     : 20/120 双均线（含交易成本 + IS/OOS 过拟合判断）
  ml_predict      : 未来 5 日涨跌方向（walk-forward 时序 CV，AUC/F1）
"""
from __future__ import annotations

import sys
from pathlib import Path

# 让本文件在单独运行/被导入时都能找到 ../scripts/c_core.py
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _PROJECT_ROOT / "c_analysis" / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import c_core  # noqa: E402

DEFAULT_SYMBOL = c_core.DEFAULT_SYMBOL
DEFAULT_FAST = c_core.DEFAULT_FAST
DEFAULT_SLOW = c_core.DEFAULT_SLOW
DEFAULT_HORIZON = c_core.DEFAULT_HORIZON
DEFAULT_MIN_TRAIN = c_core.DEFAULT_MIN_TRAIN
DEFAULT_SPLITS = c_core.DEFAULT_SPLITS

TOOL_REGISTRY: dict = {}
validate_analysis_output = c_core.validate_analysis_output


def tool(fn):
    """注册分析函数；如果处于原 Final_Project 的 agents 包中，同时写入共享注册表。"""
    TOOL_REGISTRY[fn.__name__] = fn
    runtime = sys.modules.get("agents.tool_runtime")
    if runtime is not None and hasattr(runtime, "TOOL_REGISTRY"):
        runtime.TOOL_REGISTRY[fn.__name__] = fn
    return fn


@tool
def baseline_market(
    symbol: str = DEFAULT_SYMBOL,
    start: str | None = None,
    end: str | None = None,
    csv_path: str | None = None,
) -> str:
    """计算标的区间累计收益、年化波动率与最大回撤（通用基线）。

    Args:
        symbol: 标的代码，如 "510050.SH"（50ETF）或 "600519.SH"。
        start: 起始日期 "YYYY-MM-DD"，省略表示数据最早日期。
        end: 结束日期 "YYYY-MM-DD"，省略表示数据最新日期。
        csv_path: 可选。传入本地日线 CSV 时读取该 CSV；省略时优先读取
            ../c_analysis/data/price_510050.csv（50ETF），否则回退到 DuckDB 的 prices 表。
    Returns:
        JSON 字符串，7 字段 agent/as_of/universe/params/metrics/conclusion/risk；
        失败返回 {"error": "可读原因"}。
    """
    try:
        payload = c_core.compute_baseline(symbol, start, end, csv_path)
        return c_core.finalize(payload)
    except c_core.ToolInputError as exc:
        return c_core.error_json(str(exc))
    except Exception as exc:
        return c_core.error_json(f"baseline_market 运行失败：{type(exc).__name__}: {exc}")


@tool
def ma_backtest(
    symbol: str = DEFAULT_SYMBOL,
    start: str | None = None,
    end: str | None = None,
    fast: int = DEFAULT_FAST,
    slow: int = DEFAULT_SLOW,
    commission: float = 0.0003,
    stamp_duty: float = 0.001,
    slippage: float = 0.0002,
    risk_free: float = 0.02,
    is_ratio: float = 0.7,
    csv_path: str | None = None,
) -> str:
    """20/120 双均线策略回测：含交易成本，输出 Sharpe/MDD/Calmar，并做样本内外稳定性判断。

    Args:
        symbol: 标的代码，如 "510050.SH"。
        start: 起始日期 "YYYY-MM-DD"，省略表示数据最早日期。
        end: 结束日期 "YYYY-MM-DD"，省略表示数据最新日期。
        fast: 快线窗口，默认 20；须 >= 2。
        slow: 慢线窗口，默认 120；须 > fast。
        commission: 单边佣金费率，默认 0.0003（万三）。
        stamp_duty: 卖出印花税率，默认 0.001（千一）。
        slippage: 单边滑点费率，默认 0.0002。
        risk_free: 年化无风险利率，默认 0.02；用于 Sharpe。
        is_ratio: 样本内比例，默认 0.7（前 70% 样本内，后 30% 样本外）。
        csv_path: 可选。本地日线 CSV；省略时优先读取 ../c_analysis/data/price_510050.csv。
    Returns:
        JSON 字符串，7 字段 agent/as_of/universe/params/metrics/conclusion/risk；
        metrics 含 CAGR/年化波动/Sharpe/MDD/Calmar/换手及样本内外指标；
        失败返回 {"error": "可读原因"}。
    """
    try:
        payload, _ = c_core.compute_ma_backtest(
            symbol=symbol,
            start=start,
            end=end,
            fast=fast,
            slow=slow,
            commission=commission,
            stamp_duty=stamp_duty,
            slippage=slippage,
            risk_free=risk_free,
            is_ratio=is_ratio,
            csv_path=csv_path,
        )
        return c_core.finalize(payload)
    except c_core.ToolInputError as exc:
        return c_core.error_json(str(exc))
    except Exception as exc:
        return c_core.error_json(f"ma_backtest 运行失败：{type(exc).__name__}: {exc}")


@tool
def ml_predict(
    symbol: str = DEFAULT_SYMBOL,
    start: str | None = None,
    end: str | None = None,
    horizon: int = DEFAULT_HORIZON,
    min_train: int = DEFAULT_MIN_TRAIN,
    n_splits: int = DEFAULT_SPLITS,
    l2: float = 1.0,
    csv_path: str | None = None,
) -> str:
    """用价量特征预测未来 horizon 日涨跌方向，并按 walk-forward 时序交叉验证报告 AUC/F1。

    Args:
        symbol: 标的代码，如 "510050.SH"。
        start: 起始日期 "YYYY-MM-DD"，省略表示数据最早日期。
        end: 结束日期 "YYYY-MM-DD"，省略表示数据最新日期。
        horizon: 预测未来几个交易日的涨跌方向，默认 5。
        min_train: 第一个训练窗口的最少样本数（交易日），默认 250。
        n_splits: 时序 CV 折数，默认 5；须 >= 2。
        l2: 逻辑回归 L2 惩罚系数，默认 1.0。
        csv_path: 可选。本地日线 CSV；省略时优先读取 ../c_analysis/data/price_510050.csv。
    Returns:
        JSON 字符串，7 字段 agent/as_of/universe/params/metrics/conclusion/risk；
        metrics 含 AUC/F1/准确率及基准；失败返回 {"error": "可读原因"}。
    """
    try:
        payload, _ = c_core.compute_ml_predict(
            symbol=symbol,
            start=start,
            end=end,
            horizon=horizon,
            min_train=min_train,
            n_splits=n_splits,
            l2=l2,
            csv_path=csv_path,
        )
        return c_core.finalize(payload)
    except c_core.ToolInputError as exc:
        return c_core.error_json(str(exc))
    except Exception as exc:
        return c_core.error_json(f"ml_predict 运行失败：{type(exc).__name__}: {exc}")


__all__ = [
    "TOOL_REGISTRY",
    "baseline_market",
    "ma_backtest",
    "ml_predict",
    "validate_analysis_output",
]
