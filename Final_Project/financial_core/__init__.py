"""Notebook-friendly financial calculations independent of model and agent code."""

from .backtest import backtest, run_backtest
from .features import (
    compare_factor_horizons,
    factor_analysis,
    moving_average,
    price_volume_features,
    trend_signal,
)
from .performance import baseline, drawdown, performance
from .prediction import predict
from .types import (
    BacktestConfig,
    BacktestResult,
    DataSnapshot,
    FeatureMatrix,
    MarketData,
    PerformanceMetrics,
    PortfolioWeights,
    Signal,
    StatisticalResult,
    Universe,
)


__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "DataSnapshot",
    "FeatureMatrix",
    "MarketData",
    "PerformanceMetrics",
    "PortfolioWeights",
    "Signal",
    "StatisticalResult",
    "Universe",
    "backtest",
    "baseline",
    "compare_factor_horizons",
    "drawdown",
    "factor_analysis",
    "moving_average",
    "performance",
    "predict",
    "price_volume_features",
    "run_backtest",
    "trend_signal",
]
