"""Interpret generated factor bodies over immutable, aligned daily market inputs."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
from textwrap import dedent

import numpy as np
import pandas as pd

from .expressions import FUNCTION_ARITY, _check, _PanelEvaluator


BAR_COLUMNS = {
    "open": "adj_open",
    "high": "adj_high",
    "low": "adj_low",
    "volume": "volume",
    "amount": "amount",
}
INPUT_NAMES = {"close", *BAR_COLUMNS}
TEMPLATE = """def compute_factor(close, open, high, low, volume, amount):
    momentum = ret(close, 20)
    return rank(momentum)
"""


@dataclass(frozen=True)
class FactorProgram:
    """Single-assignment expressions followed by a return over date-by-stock panels."""

    steps: tuple[tuple[str, ast.expr], ...]
    output: ast.expr
    inputs: frozenset[str]

    @classmethod
    def parse(cls, body: str) -> FactorProgram:
        """Validate a factor body before loading any market data.

        Args:
            body: Unindented function body, or one expression for a simple factor.

        Returns:
            A bounded program referencing only earlier assignments and market fields.
        """
        if not isinstance(body, str) or not 0 < len(body.strip()) <= 4000:
            raise ValueError("因子代码应为 1 至 4000 个字符。")
        try:
            tree = ast.parse(dedent(body).strip())
        except (SyntaxError, RecursionError, ValueError) as error:
            raise ValueError(f"因子代码语法错误：{error}") from error
        if not 1 <= len(tree.body) <= 17 or sum(1 for _ in ast.walk(tree)) > 320:
            raise ValueError("最多使用 16 个中间变量和 320 个语法节点。")
        *statements, final = tree.body
        if not isinstance(final, (ast.Return, ast.Expr)) or final.value is None:
            raise ValueError("最后一行应返回因子面板。")
        known = INPUT_NAMES.copy()
        inputs: set[str] = set()
        steps: list[tuple[str, ast.expr]] = []
        for statement in statements:
            if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
                raise ValueError("中间步骤应为局部变量赋值。")
            target = statement.targets[0]
            if not isinstance(target, ast.Name) or target.id in known | FUNCTION_ARITY.keys():
                raise ValueError("请使用新的局部变量名。")
            _check(statement.value, known)
            steps.append((target.id, statement.value))
            known.add(target.id)
        _check(final.value, known)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in INPUT_NAMES:
                inputs.add(node.id)
        if not inputs:
            raise ValueError("因子代码需要引用行情字段。")
        return cls(tuple(steps), final.value, frozenset(inputs))

    def compute(self, prices: pd.DataFrame, bars: pd.DataFrame | None) -> pd.DataFrame:
        """Compute the generated signal on a research snapshot.

        Args:
            prices: Adjusted closes [trading dates, symbols].
            bars: Snapshot observations [stock-days, fields], aligned by date and symbol.

        Returns:
            Float factor values with the same shape, labels and price coverage as prices.
        """
        fields: dict[str, pd.DataFrame | float] = {"close": prices}
        for name in self.inputs - {"close"}:
            column = BAR_COLUMNS[name]
            if bars is None or column not in bars:
                raise ValueError(f"行情快照缺少因子所需字段 {column}。")
            values = bars.pivot(index="date", columns="symbol", values=column)
            values.index = pd.to_datetime(values.index)
            fields[name] = values.reindex_like(prices)
        evaluator = _PanelEvaluator(prices, fields)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for name, expression in self.steps:
                fields[name] = evaluator.visit(expression)
            output = evaluator.visit(self.output)
        if not isinstance(output, pd.DataFrame):
            raise ValueError("返回值须为逐日逐股因子面板。")
        return output.astype(float).replace([np.inf, -np.inf], np.nan).where(prices.notna())


@lru_cache(maxsize=64)
def check_factor_code(body: str) -> int:
    """Run a deterministic numerical and prefix-invariance check before plan acceptance.

    Args:
        body: Proposed body for the fixed factor template.

    Returns:
        Number of finite observations in the test run on 1,600 sessions and three stocks.
    """
    program = FactorProgram.parse(body)
    dates = pd.bdate_range("2010-01-04", periods=1600, name="date")
    rng = np.random.default_rng(42)
    prices = pd.DataFrame(
        20 * np.exp(rng.normal(0, 0.01, (len(dates), 3)).cumsum(axis=0)),
        index=dates,
        columns=pd.Index(["A", "B", "C"], name="symbol"),
    )
    prices.iloc[7, 0] = np.nan
    bars = prices.stack().rename("adj_open").reset_index()
    bars["adj_open"] *= np.exp(rng.normal(0, 0.004, len(bars)))
    bars["adj_high"] = np.maximum(bars.adj_open, prices.stack().to_numpy()) * 1.01
    bars["adj_low"] = np.minimum(bars.adj_open, prices.stack().to_numpy()) * 0.99
    bars["volume"] = rng.integers(100, 10000, len(bars))
    bars["amount"] = bars.volume * bars.adj_open
    try:
        values = program.compute(prices, bars)
        prefix = program.compute(prices.iloc[:-37], bars[bars.date <= dates[-38]])
        pd.testing.assert_frame_equal(values.iloc[:-37], prefix)
    except (TypeError, ArithmeticError, AssertionError) as error:
        raise ValueError(f"因子试算失败：{error}") from error
    valid = int(values.count().sum())
    if valid == 0:
        raise ValueError("因子在 1600 日测试窗口内没有有效值，请检查窗口、条件和分母。")
    return valid
