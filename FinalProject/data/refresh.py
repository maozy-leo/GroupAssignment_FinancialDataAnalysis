"""Optional live close-price check using the existing course data library."""

from dataclasses import dataclass

import pandas as pd

from FinalProject.contracts import BOND, ETF, INDEX, MARKET, ResearchError
from FinalProject.data.repository import MarketRepository, _date_bound
from utils import findata_lib


@dataclass(frozen=True)
class CloseHistory:
    """Close series [dates] and provenance for one explicit online data request."""

    prices: pd.Series
    access_mode: str
    source: str
    warning: str = ""


def fetch_or_cache_closes(
    repository: MarketRepository,
    instrument_id: str,
    start: str,
    end: str,
) -> CloseHistory:
    """Fetch daily closes for supported ETFs or CSI300 with a pinned cache fallback.

    Args:
        repository: Repository for reproducible cached observations.
        instrument_id: 510050.SH, 511520.SH or 000300.SH.
        start: Inclusive first date, YYYY-MM-DD.
        end: Inclusive last date, YYYY-MM-DD.

    Returns:
        CloseHistory with a float64 series [observed dates], source and access mode.

    Raises:
        ResearchError: Unsupported instrument, invalid range or empty fallback.

    Notes:
        Live results do not modify the published research database.
    """
    if _date_bound(end) < _date_bound(start) or instrument_id not in {ETF, BOND, INDEX}:
        raise ResearchError("INVALID_REQUEST", "请检查实时查询的标的和日期区间。")
    try:
        if instrument_id == INDEX:
            prices = findata_lib.get_index_close("sh000300", start, end)
            source = "findata_lib.get_index_close"
        else:
            prices = findata_lib.get_etf_price(instrument_id[:6], start, end)
            source = "findata_lib.get_etf_price"
        prices = prices.loc[start:end].sort_index()
        if prices.empty:
            raise findata_lib.DataSourceError("No observations in requested date range.")
        return CloseHistory(prices, "online", source)
    except findata_lib.DataSourceError as error:
        panel = repository.prices(
            instruments=[instrument_id],
            frequency="daily",
            end=end,
            snapshot_id=MARKET,
        )
        prices = panel.loc[start:end, instrument_id]
        if prices.empty:
            raise ResearchError(
                "INSUFFICIENT_DATA", "在线数据源失败，指定范围内缓存为空。"
            ) from error
        return CloseHistory(
            prices=prices,
            access_mode="cache",
            source=MARKET,
            warning="在线数据源暂不可用，返回已登记的实际覆盖区间。",
        )
