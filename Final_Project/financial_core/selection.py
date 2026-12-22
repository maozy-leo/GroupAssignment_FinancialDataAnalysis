"""Explicit pre-period stock pools for comparisons across domestic industries."""

import pandas as pd

from .data import market_connection
from .features import trading_date


SECTORS = {
    "银行": "J66货币金融服务",
    "医药": "C27医药制造业",
    "科技": "I65软件和信息技术服务业",
}


def industry_sample(industry: str, start: str, size: int) -> pd.DataFrame:
    """Freeze a sample by prior-session capitalization without using end membership.

    Args:
        industry: Named sector proxy from SECTORS.
        start: First evaluation date in YYYY-MM-DD format.
        size: Number of securities selected from 1 to 30.

    Returns:
        [securities, 4] prior date, symbol, industry, total market cap. Historical
        valuation fields have no verified publication timestamps in this database.
    """
    if industry not in SECTORS or type(size) is not int or not 1 <= size <= 30:
        raise ValueError("industry 应为银行、医药或科技，size 应为 1 到 30 的整数")
    start_date = trading_date(start, "start").date()
    with market_connection() as connection:
        sample = connection.execute(
            """
            SELECT date, symbol, industry, total_market_cap
            FROM fundamentals JOIN prices USING (date, symbol)
            WHERE date=(SELECT max(date) FROM prices WHERE date < ?)
                AND industry=? AND total_market_cap > 0 AND isfinite(total_market_cap)
                AND tradable AND NOT is_st
            ORDER BY total_market_cap DESC, symbol LIMIT ?
            """,
            [start_date, SECTORS[industry], size],
        ).df()
    if len(sample) < size:
        raise ValueError(f"{industry} 在期初前一交易日只有 {len(sample)} 个可用标的，需要 {size} 个")
    return sample
