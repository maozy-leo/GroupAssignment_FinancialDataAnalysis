"""Legacy import for StockResearch.storage.capacity."""

import sys

if __name__ == "__main__":
    from runpy import run_module

    run_module("StockResearch.storage.capacity", run_name="__main__")
else:
    from StockResearch.storage import capacity as _implementation

    sys.modules[__name__] = _implementation
