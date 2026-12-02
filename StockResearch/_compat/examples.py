"""Legacy import for StockResearch.research.examples."""

import sys

from StockResearch.research import examples as _implementation

sys.modules[__name__] = _implementation
