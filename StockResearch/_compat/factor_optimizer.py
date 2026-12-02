"""Compatibility import for the models.factor_optimizer implementation."""

import sys

from .models import factor_optimizer as _implementation

sys.modules[__name__] = _implementation
