"""Legacy import for StockResearch.interface.http_api."""

import sys

from StockResearch.interface import http_api as _implementation

sys.modules[__name__] = _implementation
