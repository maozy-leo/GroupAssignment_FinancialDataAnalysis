"""Bounded local research reads with explicit provenance for published and reconstructed rows."""

from __future__ import annotations

import json

import pandas as pd

from ..datahub.hub import _period, _stock_filter
from .store import EquityStore
from .gap_prices import available_closes


FIELDS = {
    "total_shares": {
        "unit": "股",
        "description": "发行人总股本，可能包含其他上市股份类别",
    },
    "circulating_a_shares": {
        "unit": "股",
        "description": "已上市流通 A 股，含可流通的大股东持股",
    },
    "total_market_cap": {
        "unit": "元人民币",
        "description": "东方财富总市值，补充记录按总股本乘 A 股不复权收盘价",
    },
    "circulating_a_market_cap": {"unit": "元人民币", "description": "流通 A 股市值"},
    "source_close": {
        "unit": "元/股",
        "description": "price_source 指明的当日不复权收盘价",
    },
    "source_pb": {
        "unit": "倍",
        "description": "东方财富日频 PB_MRQ，仅原始日频记录有值",
    },
    "observation_basis": {
        "description": "published（东方财富日频原值）或 disclosure（公告股本，市值推导）"
    },
    "effective_date": {"description": "补充股本变动生效日期，YYYY-MM-DD"},
    "notice_date": {"description": "补充股本公告日期，YYYY-MM-DD，必须早于使用日"},
    "source_document": {"description": "供应商提供的原公告编号，未提供时为空"},
    "price_source": {
        "description": "Eastmoney、BaoStock 或 Tencent，未取得真实价格时为空"
    },
}


class CapitalResearch:
    """Read stable market pages, optionally recovering declared shares for historical gaps."""

    def __init__(self, store: EquityStore) -> None:
        self.store = store

    def page(
        self,
        start: str,
        end: str,
        symbols: list[str] | None,
        basis: str,
        limit: int,
        offset: int,
    ) -> dict:
        """Read ordered eligible stock-days with explicit field units, provenance and coverage.

        Args:
            start: Inclusive first date, YYYY-MM-DD.
            end: Inclusive last date, YYYY-MM-DD.
            symbols: Optional valid Shanghai/Shenzhen share identifiers.
            basis: published or with_disclosures, where direct vendor data always takes precedence.
            limit: Page size, 1–1000.
            offset: Nonnegative offset relative to chronological date/stock order.

        Returns:
            Total matching rows and one date/stock-ordered page with explicit source attribution.
        """
        if not 1 <= limit <= 1000 or offset < 0:
            raise ValueError("limit 应在 1 至 1000 之间，offset 应非负。")
        frame, total = self._read(
            start,
            end,
            symbols,
            basis,
            (limit, offset),
        )
        return {
            "protocol": 1,
            "start": start,
            "end": end,
            "basis": basis,
            "cash_unit": "CNY",
            "share_unit": "shares",
            "total": total,
            "limit": limit,
            "offset": offset,
            "columns": list(frame),
            "coverage": self.store.receipt(start) if start == end else None,
            "rows": json.loads(frame.to_json(orient="records", double_precision=15)),
        }

    def observations(self, start: str, end: str, symbols: list[str] | None) -> pd.DataFrame:
        """Read capital indicators including dated disclosures for selected stocks.

        Args:
            start: Inclusive first trading date in ISO format.
            end: Inclusive last trading date in ISO format.
            symbols: Canonical codes, or None for the full cross section.

        Returns:
            Chronological stock-day rows with original units and price provenance.
        """
        frame, _ = self._read(
            start,
            end,
            symbols,
            "with_disclosures",
            None,
        )
        return frame

    def history(
        self,
        start: str,
        end: str,
        symbol: str,
        basis: str = "published",
    ) -> pd.DataFrame:
        """Read one stock's chronological acknowledged observations for a reproducible CSV export.

        Args:
            start: Inclusive first ISO trading date.
            end: Inclusive last ISO trading date.
            symbol: One canonical Shanghai/Shenzhen equity code.
            basis: published or with_disclosures.

        Returns:
            Frame [fetched stock-days, capital fields and source attribution], with ISO dates.
        """
        frame, _ = self._read(
            start,
            end,
            [symbol],
            basis,
            None,
        )
        return frame

    def _read(
        self,
        start: str,
        end: str,
        symbols: list[str] | None,
        basis: str,
        paging: tuple[int, int] | None,
    ) -> tuple[pd.DataFrame, int]:
        """Query one capital snapshot and hydrate the requested page from actual local prices."""
        _period(start, end)
        if basis not in {"published", "with_disclosures"}:
            raise ValueError("basis 应为 published 或 with_disclosures。")
        tail, stock_params = _stock_filter(symbols)
        statement = (
            """SELECT capital.*, 'published' AS observation_basis, NULL::DATE AS effective_date,
            NULL::DATE AS notice_date,NULL::VARCHAR AS source_document,'Eastmoney' AS price_source
            FROM capital WHERE date BETWEEN ? AND ?"""
            + tail
        )
        params = [start, end, *stock_params]
        if basis == "with_disclosures":
            # Restrict reconstruction to primary provider dates actually examined, and equity listing intervals.
            statement += (
                """ UNION ALL SELECT i.symbol,d.date,i.total_shares,i.circulating_a_shares,
                NULL::DOUBLE,NULL::DOUBLE,NULL::DOUBLE,NULL::DOUBLE,'disclosure',
                i.effective_date,i.notice_date,i.source_document,NULL::VARCHAR
                FROM disclosure_intervals i JOIN days d ON d.date BETWEEN i.valid_from AND i.valid_to
                WHERE d.date BETWEEN ? AND ? AND NOT EXISTS(
                SELECT 1 FROM capital c WHERE c.symbol=i.symbol AND c.date=d.date)"""
                + tail
            )
            params.extend([start, end, *stock_params])
        with self.store.connect() as db:
            db.begin()
            read = "SELECT * FROM (" + statement + ") observations ORDER BY date,symbol"
            if paging:
                total = db.execute(
                    "SELECT count(*) FROM (" + statement + ") observations", params
                ).fetchone()[0]
                frame = db.execute(read + " LIMIT ? OFFSET ?", [*params, *paging]).df()
            else:
                frame = db.execute(read, params).df()
                total = len(frame)
            db.commit()

        if frame.observation_basis.eq("disclosure").any():
            self._derive_market_cap(frame)
        for key in ["date", "effective_date", "notice_date"]:
            frame[key] = pd.to_datetime(frame[key]).dt.strftime("%Y-%m-%d")
        return frame, total

    def _derive_market_cap(self, frame: pd.DataFrame) -> None:
        """Attach actual raw closes to a bounded result page and calculate share count times price."""
        subset = frame.loc[frame.observation_basis.eq("disclosure")]
        symbols = sorted(subset.symbol.unique())
        start = subset.date.min().date().isoformat()
        end = subset.date.max().date().isoformat()
        quotes = available_closes(
            self.store,
            start,
            end,
            symbols,
        )
        prices = subset[["date", "symbol"]].merge(
            quotes,
            on=["date", "symbol"],
            how="left",
            validate="one_to_one",
        )
        prices.index = subset.index
        # Historical rows without a local raw close retain their disclosed share counts and NULL market caps.
        frame.loc[subset.index, "source_close"] = prices.close
        frame.loc[subset.index, "price_source"] = prices.price_source
        frame.loc[subset.index, "total_market_cap"] = subset.total_shares * prices.close
        frame.loc[subset.index, "circulating_a_market_cap"] = (
            subset.circulating_a_shares * prices.close
        )
