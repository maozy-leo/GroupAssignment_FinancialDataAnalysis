"""Legacy import for StockResearch.storage.factors."""

import sys

from StockResearch.storage import factors as _implementation

sys.modules[__name__] = _implementation
