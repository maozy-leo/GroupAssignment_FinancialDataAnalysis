"""A bounded signal language. No user-provided Python code is accepted or executed."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .formula import Program


MAX_ROWS = 10_000
WORKER = Path(__file__).resolve().with_name("_worker.py")


def lookback(formula: str) -> int:
    """Validate a formula and determine the pre-scoring rows it needs.

    Args:
        formula: Comparison over close/volume and trailing mean, lag, ret or vol.

    Returns:
        Minimum number of sessions before scoring, including the first decision.
    """
    return Program.parse(formula).warmup


def _compute(payload: dict) -> dict:
    """Pass numeric data and opcodes to a clean, time-limited Python process.

    Args:
        payload: Fields, validated instructions and independent prefix cutoff.

    Returns:
        JSON-safe arrays from a completed worker. Worker failures stop the study.
    """
    if sys.platform == "win32":
        raise RuntimeError("当前系统缺少 POSIX 资源限制，信号执行已停用")
    try:
        with TemporaryDirectory() as directory:
            completed = subprocess.run(
                [sys.executable, "-I", "-B", str(WORKER)],
                cwd=directory,
                env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                input=json.dumps(payload, allow_nan=False),
                capture_output=True,
                text=True,
                timeout=10,
            )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError("信号计算超时，已终止工作进程") from error

    if completed.returncode:
        raise RuntimeError(f"信号工作进程失败，退出码 {completed.returncode}")
    reply = json.loads(completed.stdout)
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply


def evaluate_signal(prices: pd.DataFrame, formula: str) -> pd.DataFrame:
    """Generate an external signal, checking labels and truncated-history consistency.

    Args:
        prices: Daily frame [sessions, fields] for one symbol. Only requested
            numeric fields are sent, with close mapped to the adjusted close.
        formula: Boolean expression, e.g. mean(close, 20) > mean(close, 120).

    Returns:
        Dated long table [valid decision dates, 3] with date, symbol and
        binary float value. Rows before full warmup are excluded.
    """
    program = Program.parse(formula)
    if not program.warmup < len(prices) <= MAX_ROWS:
        raise ValueError(
            f"信号需要 {program.warmup} 个预热日及后续行情，"
            f"最多 {MAX_ROWS} 行，实际 {len(prices)} 行"
        )
    if not {"symbol", "date"}.issubset(prices.columns):
        raise ValueError("行情缺少 symbol 或 date")
    days = pd.DatetimeIndex(prices["date"])
    if days.hasnans or not days.is_monotonic_increasing or not days.is_unique:
        raise ValueError("信号行情需按唯一交易日升序排列")
    if prices["symbol"].isna().any() or prices["symbol"].nunique() != 1:
        raise ValueError("信号仅支持单标的行情")

    fields: dict[str, list[float]] = {}
    for column in sorted(program.columns):
        source = "adj_close" if column == "close" else column
        if source not in prices:
            raise ValueError(f"信号缺少 {source} 字段")
        values = prices[source].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"信号输入 {source} 包含无效数值")
        fields[column] = values.tolist()

    offset = program.warmup - 1
    cutoff = offset + (len(prices) - offset) // 2
    reply = _compute({"steps": program.steps, "fields": fields, "cutoff": cutoff})
    signal = reply.get("values")
    if (
        not isinstance(signal, list)
        or len(signal) != len(prices) - offset
        or any(type(item) is not int or item not in (0, 1) for item in signal)
    ):
        raise ValueError("信号输出长度或取值错误")
    if reply.get("prefix") != signal[: cutoff - offset]:
        raise ValueError("截断未来样本后历史信号发生变化，拒绝回测")

    result = prices[["date", "symbol"]].iloc[offset:].reset_index(drop=True)
    result["value"] = np.asarray(signal, dtype=float)
    return result
