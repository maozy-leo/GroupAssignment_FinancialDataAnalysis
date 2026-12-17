"""Compile a bounded, non-executable expression grammar into typed stack operations."""

import ast
from dataclasses import dataclass, field


WINDOWS = {"mean", "lag", "ret", "vol"}
BINARY = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.Gt: "gt",
    ast.GtE: "ge",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Eq: "eq",
    ast.NotEq: "ne",
}


@dataclass
class Program:
    """Only these operations and numeric operands cross the process boundary."""

    columns: set[str] = field(default_factory=set)
    steps: list[tuple[str, int | float, int]] = field(default_factory=list)
    warmup: int = 0


    def _emit(self, node: ast.expr, boolean: bool) -> int:
        """Append a checked operation and calculate required past observations.

        Args:
            node: A node from a syntactically valid Python expression.
            boolean: True for logical contexts, False for numeric operands.

        Returns:
            Number of rows including the signal date needed by this subtree.
        """
        argument: int | float = 0
        if isinstance(node, ast.BoolOp) and boolean:
            operation = "and" if isinstance(node.op, ast.And) else "or"
            history = self._emit(node.values[0], True)
            for value in node.values[1:]:
                history = max(history, self._emit(value, True))
                self.steps.append((operation, argument, history))
            return history
        if isinstance(node, ast.Compare) and boolean and len(node.ops) == 1:
            operation = BINARY.get(type(node.ops[0]))
            history = max(self._emit(node.left, False), self._emit(node.comparators[0], False))
        elif isinstance(node, ast.BinOp) and not boolean:
            operation = BINARY.get(type(node.op))
            history = max(self._emit(node.left, False), self._emit(node.right, False))
        elif isinstance(node, ast.UnaryOp):
            allowed = {ast.Not: "not"} if boolean else {ast.USub: "negative"}
            operation = allowed.get(type(node.op))
            history = self._emit(node.operand, boolean)
        elif isinstance(node, ast.Name) and not boolean and node.id in {"close", "volume"}:
            self.columns.add(node.id)
            operation, history = node.id, 1
        elif isinstance(node, ast.Constant) and not boolean:
            if type(node.value) not in (int, float) or not abs(node.value) <= 1e12:
                raise ValueError("只接受绝对值不超过 1e12 的有限数值常量")
            operation, argument, history = "constant", node.value, 1
        elif isinstance(node, ast.Call) and not boolean:
            if not isinstance(node.func, ast.Name) or node.func.id not in WINDOWS:
                raise ValueError("只允许 mean、lag、ret、vol 函数")
            operation = node.func.id
            if node.keywords or len(node.args) != 2 or not isinstance(node.args[1], ast.Constant):
                raise ValueError(f"{operation} 需要两个位置参数，第二个为正整数")
            argument = node.args[1].value
            minimum = 2 if operation == "vol" else 1
            if type(argument) is not int or not minimum <= argument <= 1000:
                raise ValueError(f"{operation} 窗口应为 {minimum} 至 1000 的整数")
            history = self._emit(node.args[0], False) + argument - int(operation == "mean")
        else:
            raise ValueError("信号必须是比较或逻辑表达式，数值字段仅允许 close、volume")

        if not operation:
            raise ValueError("表达式包含不支持的运算符")
        self.steps.append((operation, argument, history))
        return history


    @classmethod
    def parse(cls, formula: str) -> "Program":
        """Translate a numeric comparison or boolean combination, never running it.

        Args:
            formula: A bounded signal expression with trailing operators.

        Returns:
            A validated program with explicit field dependencies and warmup.
        """
        if not isinstance(formula, str) or not 0 < len(formula) <= 600:
            raise ValueError("formula 需要 1 至 600 个字符")
        try:
            tree = ast.parse(formula.strip(), mode="eval")
        except (SyntaxError, ValueError, RecursionError) as error:
            raise ValueError("formula 语法错误") from error
        if sum(1 for _ in ast.walk(tree)) > 100:
            raise ValueError("formula 过于复杂，最多允许 100 个语法节点")

        program = cls()
        program.warmup = program._emit(tree.body, True)
        if not program.columns or program.warmup > 1000:
            raise ValueError("formula 必须引用行情，且合计预热需求不得超过 1000 日")
        return program
