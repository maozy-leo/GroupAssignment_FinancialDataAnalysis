"""Compatibility import for the portfolio.strategies implementation."""

import sys

from .portfolio import strategies as _implementation

sys.modules[__name__] = _implementation
