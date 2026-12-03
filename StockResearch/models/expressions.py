"""Causal, vectorized factor expressions over dated stock panels."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


WINDOW_FUNCTIONS = {"lag", "diff", "ret", "mean", "std", "ema", "zscore", "ts_min", "ts_max", "ts_sum"}
FUNCTION_ARITY = {
    **dict.fromkeys(WINDOW_FUNCTIONS, 2),
    "rank": 1,
    "abs": 1,
    "log": 1,
    "corr": 3,
    "clip": 3,
    "where": 3,
}
OPERATORS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide}
COMPARISONS = {
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
}


def _literal(node: ast.expr) -> float:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_literal(node.operand)
    if not isinstance(node, ast.Constant) or type(node.value) not in (int, float):
        raise ValueError("窗口和 clip 边界须使用数值常量。")
    if abs(node.value) > 1e9 or not math.isfinite(node.value):
        raise ValueError("常量超出数值范围。")
    return node.value


def _check(node: ast.expr, names: set[str]) -> None:
    """Validate the grammar recursively, including temporal and numeric constraints."""
    if isinstance(node, ast.Name) and node.id in names:
        return
    if isinstance(node, ast.Constant):
        _literal(node)
        return
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
        _check(node.operand, names)
        return
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        _check(node.left, names)
        _check(node.right, names)
        return
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARISONS:
        _check(node.left, names)
        _check(node.comparators[0], names)
        return
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise ValueError("表达式仅支持已登记的时序、截面和算术运算。")
    name = node.func.id
    if FUNCTION_ARITY.get(name) != len(node.args) or node.keywords:
        raise ValueError(f"算子 {name!r} 未登记或参数数量不符。")
    for child in node.args:
        _check(child, names)
    if name in WINDOW_FUNCTIONS or name == "corr":
        window = _literal(node.args[-1])
        minimum = 2 if name in {"std", "zscore", "corr"} else 1
        if type(window) is not int or not minimum <= window <= 756:
            raise ValueError(f"{name} 窗口须为 {minimum} 到 756 的正整数。")
    if name == "clip" and _literal(node.args[1]) > _literal(node.args[2]):
        raise ValueError("clip 下界不能大于上界。")


def _parse(formula: str) -> ast.expr:
    if not isinstance(formula, str) or not 0 < len(formula.strip()) <= 1600:
        raise ValueError("因子表达式长度须为 1 到 1600 个字符。")
    try:
        expression = ast.parse(formula.strip(), mode="eval").body
    except (SyntaxError, RecursionError) as error:
        raise ValueError("因子表达式语法有误。") from error
    if sum(1 for _ in ast.walk(expression)) > 160:
        raise ValueError("表达式过长，请拆成多个信号节点。")
    _check(expression, {"close", "volume"})
    if not any(
        isinstance(n, ast.Name) and n.id in {"close", "volume"} for n in ast.walk(expression)
    ):
        raise ValueError("表达式至少要引用 close 或 volume。")
    return expression


def validate_formula(formula: str) -> None:
    """Check that a custom factor is a causal expression in the supported grammar.

    Args:
        formula: Expression referencing close or volume with nonnegative-time operators.

    Returns:
        None on success. Invalid formulas raise ValueError.
    """
    _parse(formula)


@dataclass
class _PanelEvaluator:
    prices: pd.DataFrame
    fields: dict[str, pd.DataFrame | float]

    def panel(self, value: float | pd.DataFrame) -> pd.DataFrame:
        if isinstance(value, pd.DataFrame):
            return value
        return pd.DataFrame(value, index=self.prices.index, columns=self.prices.columns)

    def visit(self, node: ast.expr) -> pd.DataFrame | float:
        if isinstance(node, ast.Constant):
            return _literal(node)
        if isinstance(node, ast.Name):
            if node.id not in self.fields:
                raise ValueError(f"此因子需要实际行情字段 {node.id}。")
            return self.fields[node.id]
        if isinstance(node, ast.UnaryOp):
            result = self.visit(node.operand)
            return -result if isinstance(node.op, ast.USub) else result
        if isinstance(node, ast.BinOp):
            return OPERATORS[type(node.op)](self.visit(node.left), self.visit(node.right))
        if isinstance(node, ast.Compare):
            left = self.panel(self.visit(node.left))
            right = self.panel(self.visit(node.comparators[0]))
            compared = COMPARISONS[type(node.ops[0])](left, right).astype("boolean")
            return compared.mask(left.isna() | right.isna())
        args = [self.visit(argument) for argument in node.args]
        frame = self.panel(args[0])
        name = node.func.id
        if name == "rank":
            return frame.rank(axis=1, pct=True)
        if name == "abs":
            return frame.abs()
        if name == "log":
            return np.log(frame.where(frame > 0))
        if name == "clip":
            return frame.clip(lower=args[1], upper=args[2])
        if name == "where":
            if not all(pd.api.types.is_bool_dtype(dtype) for dtype in frame.dtypes):
                raise ValueError("where 的第一个参数必须是比较条件。")
            return (
                self.panel(args[1])
                .where(frame.fillna(False), self.panel(args[2]))
                .mask(frame.isna())
            )
        window = int(args[-1])
        if name == "lag":
            return frame.shift(window)
        if name == "diff":
            return frame.diff(window)
        if name == "ret":
            return frame.div(frame.shift(window)).sub(1)
        if name == "ema":
            return frame.ewm(span=window, min_periods=window, adjust=False).mean()
        rolling = frame.rolling(window, min_periods=window)
        if name == "corr":
            return rolling.corr(self.panel(args[1]), pairwise=False)
        if name == "mean":
            return rolling.mean()
        if name in {"ts_min", "ts_max", "ts_sum"}:
            return getattr(rolling, name[3:])()
        if name == "std":
            return rolling.std()
        return (frame - rolling.mean()).div(rolling.std().replace(0, np.nan))


def evaluate_formula(
    formula: str, prices: pd.DataFrame, bars: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Compute a user-defined feature at each close using only available bars.

    Args:
        formula: Registered expression, for example rank(ret(close, 20)).
        prices: Adjusted closing prices [observations, stocks] indexed by date.
        bars: Optional long-form actual market data containing date, symbol and volume.

    Returns:
        Float signal panel aligned exactly with prices, including warmup missing values.
    """
    expression = _parse(formula)
    volumes = None
    uses_volume = any(isinstance(n, ast.Name) and n.id == "volume" for n in ast.walk(expression))
    if uses_volume and bars is not None:
        volume_data = bars.loc[:, ["date", "symbol", "volume"]].copy()
        volume_data["date"] = pd.to_datetime(volume_data["date"])
        volumes = volume_data.pivot(index="date", columns="symbol", values="volume").reindex_like(
            prices
        )
    fields = {"close": prices}
    if volumes is not None:
        fields["volume"] = volumes
    evaluator = _PanelEvaluator(prices, fields)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = evaluator.panel(evaluator.visit(expression))
    return values.astype(float).replace([np.inf, -np.inf], np.nan).where(prices.notna())
