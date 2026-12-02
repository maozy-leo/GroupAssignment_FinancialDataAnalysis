"""Compatibility import for the interface.studio implementation."""

import sys

from .interface import studio as _implementation

sys.modules[__name__] = _implementation
