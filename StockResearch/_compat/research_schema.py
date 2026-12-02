"""Legacy import for StockResearch.research.research_schema."""

import sys

from StockResearch.research import research_schema as _implementation

sys.modules[__name__] = _implementation
