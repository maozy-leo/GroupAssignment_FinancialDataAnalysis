"""Compatibility import for the interface.visuals implementation."""

import sys

from .interface import visuals as _implementation

sys.modules[__name__] = _implementation
