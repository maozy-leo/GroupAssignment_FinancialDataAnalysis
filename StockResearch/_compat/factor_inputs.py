"""Legacy import for StockResearch.research.factor_inputs."""

import sys

from StockResearch.research import factor_inputs as _implementation

sys.modules[__name__] = _implementation
