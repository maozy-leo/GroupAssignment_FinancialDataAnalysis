"""Versioned definitions for exchange fields, Qlib expressions, ta indicators and research outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any

import pandas as pd

from ..factor_sources import DEFINITIONS, NATIVE_FIELDS, TA_URL


KEY_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,47}\.[a-z][a-z0-9_]{0,79}")
CLOSE_POLICY = "历史日频估值和收盘信号按上海交易日 23:59 可用于次日交易；此时间为研究约定。"
EXTRA_TA = {
    "ta.ema20": (
        "20 日指数移动平均",
        "元",
        "ta.trend.EMAIndicator(adj_close, window=20).ema_indicator()",
    ),
    "ta.williams_r14": (
        "14 日威廉指标",
        "−100 至 0",
        "ta.momentum.WilliamsRIndicator(adj_high, adj_low, adj_close, lbp=14).williams_r()",
    ),
}


@dataclass(frozen=True)
class Definition:
    """Describe one immutable factor formula; version changes carry semantic changes."""

    factor_key: str
    version: str
    label: str
    description: str
    formula: str
    unit: str
    source: str
    availability: str
    source_url: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.factor_key, str) or not KEY_PATTERN.fullmatch(self.factor_key):
            raise ValueError("factor_key 应为 namespace.name 形式的小写英文、数字或下划线。")
        for key, value in asdict(self).items():
            if key != "source_url" and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{key} 应为非空文本。")
        if not isinstance(self.source_url, str):
            raise ValueError("source_url 应为字符串。")

    def metadata(self) -> dict[str, Any]:
        """Return the protocol document and fields consumed by existing research selectors."""
        provider, name = self.factor_key.split(".")
        original = DEFINITIONS[self.factor_key].metadata() if self.factor_key in DEFINITIONS else {}
        return {
            **original,
            **asdict(self),
            "provider": provider,
            "name": name,
            "provider_label": original.get("provider_label", self.source),
            "method": original.get("method", "native_library" if provider == "ta" else "published"),
        }


def _formula(key: str) -> str:
    if key.startswith("baostock."):
        return f"BaoStock.query_history_k_data_plus: {NATIVE_FIELDS[key.split('.')[1]]}"
    if key == "qlib.kmid":
        return "(adj_close - adj_open) / adj_open"
    if key.startswith("qlib."):
        name = key.split(".")[1]
        family = name.rstrip("0123456789")
        operator = {"ma": "Mean", "std": "Std", "roc": "Ref"}[family]
        return f"{operator}($close, {name[len(family) :]}) / $close"
    return {
        "ta.rsi14": "RSIIndicator(adj_close, window=14).rsi()",
        "ta.mfi14": "MFIIndicator(high, low, close, volume, window=14).money_flow_index()",
        "ta.bollinger_p20": "BollingerBands(adj_close, window=20, window_dev=2).bollinger_pband()",
    }[key]


def builtin_definitions() -> dict[str, Definition]:
    """Return the warehouse catalog and the additional indicators calculated by native ta."""
    definitions = {}
    for key, original in DEFINITIONS.items():
        info = original.metadata()
        provider = info["provider"]
        versions = {"baostock": "daily-v1", "qlib": "v0.9.7", "ta": "0.11.0"}
        definitions[key] = Definition(
            factor_key=key,
            version=versions[provider],
            label=original.label,
            description=original.description,
            formula=_formula(key),
            unit=original.unit,
            source=info["provider_label"],
            availability=CLOSE_POLICY,
            source_url=info["source_url"],
        )
    for key, (label, unit, formula) in EXTRA_TA.items():
        definitions[key] = Definition(
            factor_key=key,
            version="0.11.0",
            label=label,
            description=f"{label}，使用前复权价格与完整历史预热，停牌日留空。",
            formula=formula,
            unit=unit,
            source="Technical Analysis Library",
            availability=CLOSE_POLICY,
            source_url=TA_URL,
        )
    return definitions


BUILTINS = builtin_definitions()


def native_extra(bars: pd.DataFrame, key: str) -> pd.DataFrame:
    """Calculate one selected native ta indicator over complete, ordered stock histories.

    Args:
        bars: Warehouse bars [stock-days, daily fields] including adjusted OHLC and tradable.
        key: Registered extended ta factor.

    Returns:
        Long frame [stock-days, date/symbol/value/available_at] retaining warmup and halt NULLs.
    """
    from ta.momentum import WilliamsRIndicator
    from ta.trend import EMAIndicator

    if key not in EXTRA_TA:
        raise ValueError(f"未知 ta 实现 {key}。")
    blocks = []
    for _, stock in bars.sort_values(["symbol", "date"]).groupby("symbol", sort=False):
        if key == "ta.ema20":
            values = EMAIndicator(stock.adj_close, window=20).ema_indicator()
        else:
            values = WilliamsRIndicator(
                stock.adj_high,
                stock.adj_low,
                stock.adj_close,
                lbp=14,
            ).williams_r()
        block = stock[["date", "symbol"]].copy()
        block["value"] = values.where(stock.tradable)
        blocks.append(block)
    result = pd.concat(blocks, ignore_index=True)
    result["available_at"] = nightly_time(result["date"])
    return result


def nightly_time(dates: pd.Series) -> pd.Series:
    """Return the documented Shanghai nightly decision cutoff for date-labelled observations."""
    return pd.to_datetime(dates).dt.normalize().dt.tz_localize("Asia/Shanghai") + pd.Timedelta(
        hours=23, minutes=59
    )
