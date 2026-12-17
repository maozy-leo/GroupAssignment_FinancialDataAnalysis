"""One-shot numeric worker. stdin contains only checked opcodes and numeric columns."""

import json
import operator
import resource
import sys

import numpy as np
import pandas as pd


BINARY = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
    "gt": operator.gt,
    "ge": operator.ge,
    "lt": operator.lt,
    "le": operator.le,
    "eq": operator.eq,
    "ne": operator.ne,
    "and": operator.and_,
    "or": operator.or_,
}


def _transform(values: pd.Series, operation: str, window: int) -> pd.Series:
    """Apply one allowed unary or strictly trailing operation.

    Args:
        values: Operand [sessions], float64 for numeric and bool for logical inputs.
        operation: Checked opcode.
        window: Integer lag or window for trailing transforms.

    Returns:
        Series [sessions] with unavailable leading values left missing.
    """
    if operation == "negative":
        return -values
    if operation == "not":
        return ~values
    if operation == "mean":
        return values.rolling(window).mean()
    if operation == "lag":
        return values.shift(window)
    if operation == "ret":
        return values.pct_change(window, fill_method=None)
    if operation == "vol":
        return values.pct_change(fill_method=None).rolling(window).std()
    raise ValueError("未知操作")


def _interpret(frame: pd.DataFrame, steps: list[list]) -> list[int]:
    """Run the precompiled signal operations without any Python compilation.

    Args:
        frame: Input matrix [sessions, selected fields], float64.
        steps: Postfix operations with a numeric parameter and required rows.

    Returns:
        Binary signal [sessions - warmup + 1] starting at the first valid close.
    """
    stack: list[pd.Series] = []
    for operation, argument, warmup in steps:
        if operation in {"close", "volume"}:
            result = frame[operation]
        elif operation == "constant":
            result = pd.Series(float(argument), index=frame.index)
        elif operation in BINARY:
            right = stack.pop()
            result = BINARY[operation](stack.pop(), right)
        else:
            result = _transform(stack.pop(), operation, argument)
        if not np.isfinite(result.iloc[warmup - 1 :]).all():
            raise ValueError(f"{operation} 的运算结果无效，请检查除零或缺失数据")
        stack.append(result)
        # Darwin rejects RLIMIT_DATA. Bound shapes before launching and also
        # stop on excessive resident memory between operations (Linux uses KiB).
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if rss * (1 if sys.platform == "darwin" else 1024) > 512 * 1024 * 1024:
            raise ValueError("信号计算超过内存预算")
    return stack[0].iloc[steps[-1][2] - 1 :].astype(int).tolist()


def main() -> None:
    """Cap worker resources and return both full and truncated-history results.

    Returns:
        None. Writes one JSON reply to stdout and exits.
    """
    for category, maximum in (
        (resource.RLIMIT_CPU, 5),
        (resource.RLIMIT_NOFILE, 64),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_CORE, 0),
    ):
        soft, hard = resource.getrlimit(category)
        if soft == resource.RLIM_INFINITY or soft > maximum:
            resource.setrlimit(category, (maximum, hard))

    payload = json.load(sys.stdin)
    frame = pd.DataFrame(payload["fields"], dtype=float)
    steps = payload["steps"]
    try:
        result = _interpret(frame, steps)
        prefix = _interpret(frame.iloc[: payload["cutoff"]], steps)
    except ValueError as error:
        print(json.dumps({"error": str(error)}))
        return
    print(json.dumps({"values": result, "prefix": prefix}))


if __name__ == "__main__":
    main()
