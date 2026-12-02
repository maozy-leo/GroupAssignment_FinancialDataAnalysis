"""Editable starting graph for an equity research session."""


def example_plan(symbol_count: int = 8) -> dict:
    """Build an editable forecast, portfolio, ledger and benchmark comparison.

    Args:
        symbol_count: Number of selected stocks used to size the per-name limit.

    Returns:
        A JSON plan using the same public tool catalog as agent-generated graphs.
    """
    if not isinstance(symbol_count, int) or symbol_count < 1:
        raise ValueError("股票数必须为正整数。")
    cap = max(1 / symbol_count, 0.25)
    plan = {
        "name": "收益预测与风险约束组合",
        "nodes": [
            {
                "id": "forecast",
                "tool": "signal",
                "inputs": {"prices": "market"},
                "params": {"method": "ar1", "window": 60},
            },
            {
                "id": "momentum",
                "tool": "signal",
                "inputs": {"prices": "market"},
                "params": {"method": "momentum", "window": 60},
            },
            {
                "id": "forecast_rank",
                "tool": "transform",
                "inputs": {"signal": "forecast"},
                "params": {"method": "rank"},
            },
            {
                "id": "momentum_rank",
                "tool": "transform",
                "inputs": {"signal": "momentum"},
                "params": {"method": "rank"},
            },
            {
                "id": "alpha",
                "tool": "combine",
                "inputs": {"left": "forecast_rank", "right": "momentum_rank"},
                "params": {"left_weight": 0.6, "right_weight": 0.4},
            },
            {
                "id": "risk",
                "tool": "signal",
                "inputs": {"prices": "market"},
                "params": {"method": "ewma", "window": 30},
            },
            {
                "id": "portfolio",
                "tool": "allocate",
                "inputs": {"prices": "market", "alpha": "alpha", "risk": "risk"},
                "params": {"method": "mean_variance", "max_weight": cap},
            },
            {
                "id": "equal",
                "tool": "allocate",
                "inputs": {"prices": "market"},
                "params": {"method": "equal", "max_weight": 1},
            },
            {
                "id": "strategy",
                "tool": "backtest",
                "inputs": {"prices": "market", "weights": "portfolio"},
                "params": {},
            },
            {
                "id": "benchmark",
                "tool": "backtest",
                "inputs": {"prices": "market", "weights": "equal"},
                "params": {},
            },
            {
                "id": "comparison",
                "tool": "compare",
                "inputs": {"left": "strategy", "right": "benchmark"},
                "params": {},
            },
            {
                "id": "quality",
                "tool": "evaluate",
                "inputs": {"prices": "market", "signal": "alpha"},
                "params": {},
            },
        ],
    }
    if symbol_count < 3:
        plan["nodes"].pop()  # Rank IC needs at least three distinct stock observations.
    return plan
