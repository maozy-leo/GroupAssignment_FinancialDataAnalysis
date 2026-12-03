"""Recent general and issuer news with a bounded process-local cache."""

from functools import lru_cache
from time import time

from .sources import PublicNews


@lru_cache(maxsize=128)
def cached_feed(symbol: str, name: str, interval: int) -> dict:
    """Fetch and cache a seven-day headline window.

    Args:
        symbol: Canonical issuer code, or empty for general news.
        name: Verified issuer name, or empty for general news.
        interval: Five-minute cache bucket.

    Returns:
        Latest first, with source coverage and Shanghai publication times.
    """
    provider = PublicNews(symbol, name, 7)
    sources = ["eastmoney", "cninfo", "sina"] if symbol else ["sina", "eastmoney", "chinanews"]
    articles, coverage = provider.collect(sources)
    if all(row["status"] == "error" for row in coverage.values()):
        raise ValueError("新闻来源暂时不可用，请稍后重试。")
    if not symbol:
        # Require a material event in the headline, rather than a macro keyword in an excerpt.
        events = ("国务院", "政治局", "中央经济工作", "财政部", "央行", "人民银行", "美联储",
                  "降准", "降息", "加息", "关税", "制裁", "停火", "紧急", "统计局", "GDP",
                  "重大突破", "利率决议", "通胀率", "失业率", "贸易协定", "财政预算")
        articles = [row for row in articles if any(term in row["title"] for term in events)]
    return {
        "articles": sorted(articles, key=lambda row: row["published_at"], reverse=True),
        "coverage": coverage,
        "available_at": provider.now.isoformat(),
        "scope": symbol or "general",
    }


def latest(symbol: str, name: str) -> dict:
    """Return current general or issuer news for the resolved symbol and name."""
    return cached_feed(symbol, name, int(time() // 300))
