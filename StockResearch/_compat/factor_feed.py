"""Legacy import for StockResearch.feeds.factor_feed."""

import sys

if __name__ == "__main__":
    from runpy import run_module

    run_module("StockResearch.feeds.factor_feed", run_name="__main__")
else:
    from StockResearch.feeds import factor_feed as _implementation

    sys.modules[__name__] = _implementation
