"""Legacy import for StockResearch.storage.market."""

import sys

if __name__ == "__main__":
    from runpy import run_module

    run_module("StockResearch.storage.market", run_name="__main__")
else:
    from StockResearch.storage import market as _implementation

    sys.modules[__name__] = _implementation
