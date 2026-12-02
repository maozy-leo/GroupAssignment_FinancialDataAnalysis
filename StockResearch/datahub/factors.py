"""Read native and historical factor observations and continue trained indicators after the freeze."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..warehouse_factors import FACTOR_KEYS, SOURCE_KEYS
from .hub import _period, _stock_filter

if TYPE_CHECKING:
    from .hub import DataHub


def read_factors(
    hub: DataHub,
    symbols: list[str] | None,
    start: str,
    end: str,
    keys: list[str] | None,
) -> pd.DataFrame:
    """Read [stock-dates, date/symbol and selected factors], preserving unavailable NULLs.

    Frozen factors win at overlapping dates. Beyond the freeze, technical indicators
    are calculated over the entire verified stock history in bounded stock batches.
    Without proven history the five native observations and the single-day candle
    body are available. Rolling indicators stay unknown.
    """
    _period(start, end)
    selected = list(FACTOR_KEYS) if keys is None else keys
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(FACTOR_KEYS):
        raise ValueError("因子列须来自已登记的目录且不重复。")
    columns = ", ".join(f'"{key}"' for key in selected)
    base = hub._window(
        symbols,
        start,
        end,
        "daily_factors",
        f"date,symbol,{columns}",
    )
    tail, params = _stock_filter(symbols)
    raw_columns = ", ".join(f'"{key}"' for key in SOURCE_KEYS)
    with hub.side.connection() as db:
        raw = db.execute(
            f"""SELECT date,symbol,{raw_columns},
                CASE WHEN tradable THEN (close-open)/open END AS "qlib.kmid"
                FROM bars WHERE date BETWEEN ? AND ? {tail} ORDER BY date,symbol""",
            [start, end, *params],
        ).df()
    ids = ["date", "symbol"]
    if raw.empty:
        return base if len(base.columns) else pd.DataFrame(columns=[*ids, *selected])
    raw = raw.set_index(ids)
    if len(base):
        base = base.set_index(ids)
        raw = raw.loc[~raw.index.isin(base.index)]
    if raw.empty:
        return base.reset_index()
    single_day_keys = {*SOURCE_KEYS, "qlib.kmid"}
    for key in set(selected) - single_day_keys:
        raw[key] = np.nan
    derived = [k for k in selected if k not in single_day_keys]
    scope = hub._scope()
    if derived and (not scope or end > scope[1]):
        from .derived import extend

        future = (
            raw.loc[raw.index.get_level_values("date") > pd.Timestamp(scope[1])] if scope else raw
        )
        values = extend(
            hub,
            future,
            derived,
            end,
        )
        raw.loc[values.index, derived] = values
    result = pd.concat([base[selected], raw[selected]]) if len(base) else raw[selected]
    return result.sort_index().reset_index()
