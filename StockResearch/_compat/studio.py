"""Compatibility import for the workspace.studio implementation."""

import sys

from .workspace import studio as _implementation

sys.modules[__name__] = _implementation
