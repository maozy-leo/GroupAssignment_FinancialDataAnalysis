"""Compatibility import for the interface.views implementation."""

import sys

from .interface import views as _implementation

sys.modules[__name__] = _implementation
