"""Materialize the Quant Lab factor catalog once per complete stock history."""

from __future__ import annotations

import numpy as np
import pandas as pd

from StockResearch.storage.factor_sources import DEFINITIONS, NATIVE_FIELDS, local_values


FACTOR_KEYS = tuple(sorted(DEFINITIONS))
SOURCE_KEYS = tuple(f"baostock.{name}" for name in NATIVE_FIELDS)
LOCAL_KEYS = tuple(key for key in FACTOR_KEYS if key not in SOURCE_KEYS)


def compute_daily_factors(bars: pd.DataFrame) -> pd.DataFrame:
    """Calculate one batch of stock histories in the same units as stored factor snapshots.

    Args:
        bars: One full warehouse interval per stock [stock-days, daily fields], with
            raw and adjusted bars, activity flags, and the five reported source ratios.

    Returns:
        A wide table [stock-days, 26] containing date, symbol and 24 nullable float64
        factors. Halted days and undefined or uninitialized indicators retain NULL.
    """
    required = {
        "date",
        "symbol",
        "adj_close",
        "adj_open",
        "high",
        "low",
        "close",
        "volume",
        "tradable",
        *SOURCE_KEYS,
    }
    if bars.empty or not required.issubset(bars):
        raise ValueError(f"因子计算需要有记录的完整行情，缺少字段 {sorted(required - set(bars))}。")
    indexed = bars.set_index(["date", "symbol"]).sort_index()
    if not indexed.index.is_unique:
        raise ValueError("因子输入中存在重复的股票和日期。")

    source = indexed.loc[:, list(SOURCE_KEYS)].astype(float)
    indicators = local_values(indexed, list(LOCAL_KEYS))
    wide = pd.concat([source, indicators], axis=1).loc[:, list(FACTOR_KEYS)]
    wide = wide.where(indexed["tradable"], axis=0)
    if np.isinf(wide.to_numpy()).any():
        raise ValueError("因子结果中含无穷值，未写入此批次。")
    return wide.reset_index()
