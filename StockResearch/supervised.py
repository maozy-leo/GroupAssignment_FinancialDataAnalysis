"""Compatibility import for the models.supervised implementation."""

import sys

from .models import supervised as _implementation

sys.modules[__name__] = _implementation
