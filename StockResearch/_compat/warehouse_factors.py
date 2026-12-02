"""Legacy import for StockResearch.storage.warehouse_factors."""

import sys

from StockResearch.storage import warehouse_factors as _implementation

sys.modules[__name__] = _implementation
