"""Legacy import for StockResearch.storage.warehouse."""

import sys

from StockResearch.storage import warehouse as _implementation

sys.modules[__name__] = _implementation
