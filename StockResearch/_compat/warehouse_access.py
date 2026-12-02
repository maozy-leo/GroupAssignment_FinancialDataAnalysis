"""Legacy import for StockResearch.storage.warehouse_access."""

import sys

if __name__ == "__main__":
    from runpy import run_module

    run_module("StockResearch.storage.warehouse_access", run_name="__main__")
else:
    from StockResearch.storage import warehouse_access as _implementation

    sys.modules[__name__] = _implementation
