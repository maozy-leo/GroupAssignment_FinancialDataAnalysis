"""Compatibility import for the models.expressions implementation."""

import sys

from .models import expressions as _implementation

sys.modules[__name__] = _implementation
