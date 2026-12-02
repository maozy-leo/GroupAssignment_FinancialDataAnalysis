"""Discover and execute versioned financial study tools."""

from collections.abc import Callable

import pandas as pd

from ..contracts import PRESETS, TASK_LABELS, PARAMETER_RULES, validate_request


def list_tools() -> list[dict]:
    """Return descriptions and input schemas for all directly callable research tasks."""
    return [
        {
            "name": name,
            "version": "1.0",
            "description": TASK_LABELS[name],
            "parameters": {
                "type": "object",
                "properties": {key: PARAMETER_RULES[key] for key in config[-1]},
                "additionalProperties": False,
            },
        }
        for name, config in PRESETS.items()
    ]


def execute_research(
    prices: pd.DataFrame,
    benchmark: pd.Series | None,
    request: dict,
) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    """Dispatch a validated request on warmup-inclusive prices.

    Args:
        prices: Positive close matrix [observations, assets], sorted DatetimeIndex.
        benchmark: Optional market close series on its source dates.
        request: Serialized research request.

    Returns:
        Course analysis records and named, serializable result tables.
    """
    from ..analytics.combined import run_combined
    from ..analytics.portfolio import run_portfolio
    from ..analytics.strategies import run_strategy
    from ..analytics.timeseries import run_volatility

    runners: dict[str, Callable] = {
        "portfolio_comparison": run_portfolio,
        "combined_allocation": run_combined,
        "strategy_backtest": run_strategy,
        "volatility_forecast": run_volatility,
    }
    normalized = validate_request(request)
    return runners[normalized["task"]](prices, benchmark, normalized)
