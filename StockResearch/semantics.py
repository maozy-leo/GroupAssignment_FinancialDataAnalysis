"""Compatibility import for the workspace.semantics implementation."""

import sys

from .workspace import semantics as _implementation

sys.modules[__name__] = _implementation
