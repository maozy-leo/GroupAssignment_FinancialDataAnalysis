"""Compatibility import for the models.signals implementation."""

import sys

from .models import signals as _implementation

sys.modules[__name__] = _implementation
