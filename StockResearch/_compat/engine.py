"""Legacy import for StockResearch.research.engine."""

import sys

from StockResearch.research import engine as _implementation

sys.modules[__name__] = _implementation
