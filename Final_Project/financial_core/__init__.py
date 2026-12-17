"""Pure financial calculations over explicit price frames, independent of storage."""

from .backtest import BacktestConfig, backtest
from .features import moving_average, price_volume_features, trend_signal
from .performance import baseline, drawdown, performance
from .prediction import predict

__all__ = [
    "BacktestConfig",
    "backtest",
    "baseline",
    "drawdown",
    "moving_average",
    "performance",
    "predict",
    "price_volume_features",
    "trend_signal",
]
