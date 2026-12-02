"""Compatibility import for the workspace.planner implementation."""

import sys

from .workspace import planner as _implementation

sys.modules[__name__] = _implementation
