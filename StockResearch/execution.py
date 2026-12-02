"""Compatibility import for the backtesting.execution implementation."""

import sys

from .backtesting import execution as _implementation

sys.modules[__name__] = _implementation
