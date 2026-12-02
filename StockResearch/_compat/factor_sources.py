"""Legacy import for StockResearch.storage.factor_sources."""

import sys

from StockResearch.storage import factor_sources as _implementation

sys.modules[__name__] = _implementation
