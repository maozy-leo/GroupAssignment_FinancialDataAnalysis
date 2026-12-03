"""Searchable stock choices shared by research and market pages."""

from functools import lru_cache

from pypinyin import Style, lazy_pinyin


@lru_cache(maxsize=12000)
def stock_option(symbol: str, name: str) -> dict[str, str]:
    """Build a Dash option searchable by symbol, company name, initials or pinyin."""
    spelling = "".join(lazy_pinyin(name))
    initials = "".join(lazy_pinyin(name, style=Style.FIRST_LETTER))
    label = f"{name} · {symbol}"
    return {"label": label, "value": symbol, "search": f"{label} {initials} {spelling}"}
