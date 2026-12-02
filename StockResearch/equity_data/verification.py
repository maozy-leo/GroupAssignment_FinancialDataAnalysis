"""Archive independent end-of-day Tencent equity figures using the quote's own timestamp."""

from __future__ import annotations

from datetime import date, datetime, time
from decimal import Decimal, InvalidOperation
import re
from time import sleep

import pandas as pd
import requests

from .source import SourceDenied
from .store import EquityStore


COMPARE_FIELDS = {
    "tencent_circulating_a_market_cap": (44, 100_000_000),
    "tencent_total_market_cap": (45, 100_000_000),
    "tencent_circulating_a_shares": (72, 1),
    "tencent_total_shares": (73, 1),
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS tencent_close(
    date DATE,symbol VARCHAR,quote_time TIMESTAMP,captured_at TIMESTAMPTZ DEFAULT now(),
    tencent_circulating_a_market_cap DOUBLE,tencent_total_market_cap DOUBLE,
    tencent_circulating_a_shares BIGINT,tencent_total_shares BIGINT,
    PRIMARY KEY(date,symbol));
"""


def quote_number(value: str, unit: int) -> int | None:
    """Return a scaled integer share count or market value (CNY), retaining missing values."""
    if value in {"", "--", "-"}:
        return None
    try:
        amount = Decimal(value) * unit
    except InvalidOperation as error:
        raise ValueError("腾讯股本或市值字段无法解析。") from error
    if not amount.is_finite() or amount < 0 or amount != amount.to_integral_value():
        raise ValueError("腾讯股本或市值字段超出范围或单位不符合预期。")
    return int(amount)


def parse_quotes(text: str, day: str, symbols: set[str]) -> list[dict]:
    """Select requested real close snapshots with a provider timestamp on the target date.

    Args:
        text: Original GBK-decoded Tencent market quote response.
        day: Requested local trading date.
        symbols: Eligible stocks in the current network batch.

    Returns:
        Raw reported share counts and rounded market caps in CNY, one row per dated stock.
    """
    records = []
    seen = set()
    for line in text.splitlines():
        if not line.strip() or line.startswith("v_pv_none_match="):
            continue
        match = re.fullmatch(r'v_(sh|sz)([0-9]{6})="([^"]*)";?', line.strip())
        if not match:
            raise ValueError("腾讯行情快照格式已改变，未写入。")
        exchange, code, value = match.groups()
        symbol = f"{code}.{exchange.upper()}"
        if symbol not in symbols or symbol in seen:
            raise ValueError(f"腾讯返回请求范围外或重复的股票 {symbol}。")
        seen.add(symbol)
        if not value:
            continue
        fields = value.split("~")
        if len(fields) <= 73 or fields[2] != code:
            raise ValueError(f"{symbol} 的腾讯行情缺少校验字段。")
        timestamp = datetime.strptime(fields[30], "%Y%m%d%H%M%S")
        if timestamp.date().isoformat() != day or timestamp.time() < time(15, 0):
            continue
        records.append(
            {
                "symbol": symbol,
                "date": day,
                "quote_time": timestamp,
                **{
                    key: quote_number(fields[index], scale)
                    for key, (index, scale) in COMPARE_FIELDS.items()
                },
            }
        )
    return records


class QuoteArchive:
    """Keep independently timestamped, immutable closing measurements for cross-source audits."""

    def __init__(self, store: EquityStore) -> None:
        self.store = store
        with store.connect(write=True) as db:
            db.execute(SCHEMA)

    def observations(self, day: str) -> pd.DataFrame:
        """Read dated Tencent observations as [stocks, identifiers, source fields]."""
        day = date.fromisoformat(day).isoformat()
        with self.store.connect() as db:
            return db.execute(
                "SELECT symbol,"
                + ",".join(COMPARE_FIELDS)
                + " FROM tencent_close WHERE date=?",
                [day],
            ).df()

    def capture(self, day: str) -> dict:
        """Archive currently available matching close snapshots, resuming missing stock batches.

        Args:
            day: Local day on a verified exchange calendar.

        Returns:
            Number of verified snapshots, eligible stocks, and complete/partial/unpublished status.
        """
        day = date.fromisoformat(day).isoformat()
        if day not in self.store.hub.sessions(day, day):
            raise ValueError(f"{day} 缺少已核实的交易日历。")
        symbols = set(self.store.hub.symbols(day).symbol)
        if not symbols:
            raise ValueError(f"{day} 缺少当日股票清单。")
        known = set(self.observations(day).symbol)
        pending = sorted(symbols - known)
        for index in range(0, len(pending), 150):
            batch = pending[index : index + 150]
            codes = ",".join(symbol[-2:].lower() + symbol[:6] for symbol in batch)
            response = requests.get(f"https://qt.gtimg.cn/q={codes}", timeout=(6, 20))
            if response.status_code in {401, 403, 429}:
                raise SourceDenied(
                    f"腾讯行情返回 HTTP {response.status_code}，本次核验源同步已停止。"
                )
            response.raise_for_status()
            records = parse_quotes(response.content.decode("gbk"), day, set(batch))
            if not records:
                continue
            with self.store.connect(write=True) as db:
                db.register("stock_quotes", pd.DataFrame(records))
                db.execute(
                    "INSERT OR IGNORE INTO tencent_close BY NAME SELECT * FROM stock_quotes"
                )
            if index + 150 < len(pending):
                sleep(0.1)
        observed = len(self.observations(day))
        state = (
            "complete"
            if observed == len(symbols)
            else "partial"
            if observed
            else "unpublished"
        )
        return {
            "date": day,
            "expected": len(symbols),
            "observed": observed,
            "state": state,
        }
