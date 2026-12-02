"""Compatibility import for the portfolio.allocation implementation."""

import sys

from .portfolio import allocation as _implementation

sys.modules[__name__] = _implementation
