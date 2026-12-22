"""Performance summaries for individual return series and portfolio evidence."""

import pandas as pd

from .performance import performance
from .types import PerformanceMetrics


def evaluate(returns: pd.Series, annual_risk_free_rate: float = 0.02) -> PerformanceMetrics:
    """Evaluate a daily return series from initial unit capital.

    Args:
        returns: Decimal returns [days] ordered by trading session.
        annual_risk_free_rate: Annualized decimal risk-free rate.

    Returns:
        Typed compounded, risk-adjusted and drawdown statistics.
    """
    values = performance(returns, annual_risk_free_rate)
    values["annual_return"] = values.pop("cagr")
    return PerformanceMetrics(**values)
