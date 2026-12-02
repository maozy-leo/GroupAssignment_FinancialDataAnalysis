"""Dated factor definitions and native library adapters over verified A-share prices."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from StockResearch.feeds.provider_session import fetch_baostock


QLIB_URL = "https://github.com/microsoft/qlib/blob/v0.9.7/qlib/contrib/data/loader.py"
TA_URL = "https://github.com/bukosabino/ta/tree/0.11.0"
BAOSTOCK_URL = "https://baostock.com/mainContent?file=DailyUpdates.md"
NATIVE_FIELDS = {
    "pe_ttm": "peTTM",
    "pb_mrq": "pbMRQ",
    "ps_ttm": "psTTM",
    "pcf_ncf_ttm": "pcfNcfTTM",
    "turn": "turn",
}


@dataclass(frozen=True)
class FactorDefinition:
    """Names, units and origin of a factor registered with the research planner."""

    factor_key: str
    label: str
    unit: str
    description: str

    def metadata(self) -> dict[str, str]:
        """Return field definitions suitable for inspection by the agent and clients."""
        provider, name = self.factor_key.split(".")
        origins = {
            "baostock": ("remote_daily", BAOSTOCK_URL, "BaoStock 日频估值与换手"),
            "qlib": ("local_formula", QLIB_URL, "Microsoft Qlib Alpha158 子集"),
            "ta": ("native_library", TA_URL, "Technical Analysis Library"),
        }
        method, url, provider_label = origins[provider]
        return {
            **asdict(self),
            "name": name,
            "provider": provider,
            "provider_label": provider_label,
            "method": method,
            "source_url": url,
        }


def catalog_definitions() -> dict[str, FactorDefinition]:
    """Return available remote fields, published Qlib formulas, and native ta functions."""
    rows = [
        ("baostock.pe_ttm", "滚动市盈率", "倍", "供应商日频 peTTM，市值除以滚动净利润，可为负值。"),
        ("baostock.pb_mrq", "市净率", "倍", "日频 pbMRQ，使用最近披露的账面权益。"),
        ("baostock.ps_ttm", "滚动市销率", "倍", "日频 psTTM，市值除以滚动营业收入。"),
        ("baostock.pcf_ncf_ttm", "滚动市现率", "倍", "日频 pcfNcfTTM，使用滚动现金流量净额。"),
        ("baostock.turn", "换手率", "%", "供应商原始百分数，1 表示当天流通股换手 1%。"),
        ("qlib.kmid", "K 线实体", "比率", "Alpha158 KMID，收盘到开盘的差值除以开盘价。"),
        ("ta.rsi14", "相对强弱 RSI14", "0–100", "ta.momentum.RSIIndicator，14 个观察日。"),
        (
            "ta.mfi14",
            "资金流量 MFI14",
            "0–100",
            "ta.volume.MFIIndicator，使用未复权高低收和实际股数估算成交资金流。",
        ),
        (
            "ta.bollinger_p20",
            "布林带相对位置",
            "比率",
            "ta.volatility.BollingerBands，20 日、两倍标准差，带外可超过 [0,1]。",
        ),
    ]
    for window in (5, 10, 20, 30, 60):
        rows.extend(
            [
                (
                    f"qlib.roc{window}",
                    f"相对价格 ROC{window}",
                    "比率",
                    f"{window} 日前的前复权收盘价除以当日收盘价，值越低表示期间涨幅越大。",
                ),
                (
                    f"qlib.ma{window}",
                    f"均线比 MA{window}",
                    "比率",
                    f"近 {window} 个观察日的平均收盘价除以当前收盘价。",
                ),
                (
                    f"qlib.std{window}",
                    f"价格离散度 STD{window}",
                    "比率",
                    f"近 {window} 个观察日收盘价样本标准差除以当前收盘价。",
                ),
            ]
        )
    return {row[0]: FactorDefinition(*row) for row in rows}


DEFINITIONS = catalog_definitions()


def _local_values(group: pd.DataFrame, key: str) -> pd.Series:
    """Evaluate one registered factor in ascending trading-date order for one stock."""
    close = group["adj_close"]
    if key == "qlib.kmid":
        return (close - group["adj_open"]) / group["adj_open"]
    if key.startswith("qlib."):
        name = key.split(".")[1]
        family = name.rstrip("0123456789")
        window = int(name[len(family) :])
        if family == "roc":
            return close.shift(window) / close
        # Qlib's rolling operators accept a partial initial window; Std uses sample ddof=1.
        rolling = close.rolling(window, min_periods=1)
        statistic = rolling.mean() if family == "ma" else rolling.std(ddof=1)
        return statistic / close

    from ta.momentum import RSIIndicator
    from ta.volatility import BollingerBands
    from ta.volume import MFIIndicator

    if key == "ta.rsi14":
        return RSIIndicator(close, window=14).rsi()
    if key == "ta.bollinger_p20":
        return BollingerBands(close, window=20, window_dev=2).bollinger_pband()
    return MFIIndicator(
        high=group["high"],
        low=group["low"],
        close=group["close"],
        volume=group["volume"],
        window=14,
    ).money_flow_index()


def local_values(bars: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Compute the selected open-source indicators independently for each stock.

    Args:
        bars: Price observations indexed by (date, symbol), sorted by date.
        keys: Registered local indicator identifiers.

    Returns:
        Aligned float64 observations [stock-date rows, selected indicators].
    """
    blocks = []
    for _, group in bars.groupby(level="symbol", sort=False):
        computed = {key: _local_values(group, key) for key in keys}
        blocks.append(pd.DataFrame(computed, index=group.index))
    return pd.concat(blocks).reindex(bars.index)


def remote_values(bars: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Download vendor-calculated fields, verifying the keys and raw closing-price vintage.

    Args:
        bars: Market snapshot data indexed by (date, symbol).
        keys: Requested registered BaoStock factor identifiers.

    Returns:
        Raw daily values [stock-date rows, requested factors], blanks preserved as NaN.
    """
    native = {NATIVE_FIELDS[key.split(".")[1]]: key for key in keys}
    dates = bars.index.get_level_values("date")
    symbols = sorted(bars.index.get_level_values("symbol").unique())
    payload = {
        "symbols": symbols,
        "start": dates.min().date().isoformat(),
        "end": dates.max().date().isoformat(),
        "fields": sorted(native),
    }
    response = fetch_baostock("factor_feed", payload, min(1800, 60 + 20 * len(symbols)))
    remote = pd.DataFrame(response["rows"])
    remote["date"] = pd.to_datetime(remote["date"]).astype("datetime64[ns]")
    remote = remote.set_index(["date", "symbol"]).sort_index()
    if not remote.index.is_unique or not remote.index.equals(bars.index):
        raise ValueError("因子源返回的股票和日期与固定行情快照不一致，请刷新后重新选择。")
    if not np.allclose(
        pd.to_numeric(remote["close"]),
        bars["close"],
        rtol=0,
        atol=1e-7,
    ):
        raise ValueError("因子源的未复权收盘价与固定行情版本不同，请重新刷新行情。")
    return remote[list(native)].replace("", np.nan).apply(pd.to_numeric).rename(columns=native)
