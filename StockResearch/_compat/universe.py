"""Legacy import for StockResearch.feeds.universe."""

import sys

if __name__ == "__main__":
    from runpy import run_module

    run_module("StockResearch.feeds.universe", run_name="__main__")
else:
    from StockResearch.feeds import universe as _implementation

    sys.modules[__name__] = _implementation
