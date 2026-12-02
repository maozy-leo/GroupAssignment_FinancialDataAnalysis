"""Legacy import for StockResearch.feeds.provider_session."""

import sys

from StockResearch.feeds import provider_session as _implementation

sys.modules[__name__] = _implementation
