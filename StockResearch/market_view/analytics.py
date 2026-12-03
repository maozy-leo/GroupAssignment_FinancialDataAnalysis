"""Market breadth, cross-sectional rankings and point-in-time industry index construction."""

from __future__ import annotations

from bisect import bisect_right
from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SOURCE = "BaoStock 沪深普通 A 股收盘日线"
INDUSTRY_METHOD = (
    "逐日采用截至当日最近一次已核验的整期行业分类；对有行情且前收有效的成分等权，停牌计零。"
    "日收益按交易所收盘价与当日前收计算，区间首个有效交易日前基点为 100。"
    "成交量为已覆盖成分股数之和，成交额为人民币。覆盖变动会影响样本指数。"
    "缺少观测的交易日留空，重新有数据时以 100 为前一日基点。"
)
BREADTH_BINS = ("跌超5%", "跌2%至5%", "跌不足2%", "平盘", "涨不足2%", "涨2%至5%", "涨超5%")
STOCK_MAP_LIMIT = 80
AMOUNT_BINS = ("不足0.5亿", "0.5至1亿", "1至5亿", "5至10亿", "10亿及以上")


def _rows(frame: pd.DataFrame) -> list[dict]:
    """Convert dates, missing and numpy scalars into strict portable JSON records."""
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=12))


def _prices(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate close-to-reference returns with valid observed prices and suspension handling."""
    data = frame.copy()
    valid = (
        data["preclose"].gt(0)
        & data["close"].gt(0)
        & np.isfinite(data["preclose"])
        & np.isfinite(data["close"])
    )
    data["amount"] = data.amount.where(data.amount.ge(0) & np.isfinite(data.amount))
    data["change"] = data["close"].div(data["preclose"]).sub(1).where(valid)
    data.loc[valid & ~data["tradable"], "change"] = 0.0
    return data


def _cross_section(quotes: pd.DataFrame, metadata: dict) -> dict[str, Any]:
    """Aggregate one dated stock panel into browser and brief-agent evidence.

    Args:
        quotes: One row per observed ordinary share, including names and as-of industries.
        metadata: Source coverage and date for the same session.

    Returns:
        JSON-safe breadth, amount buckets, stock and industry rankings. Returns are fractions.
    """
    quotes = _prices(quotes)
    active = quotes.loc[quotes["tradable"] & quotes["change"].notna()].copy()
    direction = active["change"]
    advancing = int(direction.gt(0).sum())
    declining = int(direction.lt(0).sum())
    turnover = quotes["amount"].fillna(0).clip(lower=0)
    total = float(turnover.sum())
    pct = direction.to_numpy() * 100
    edges = np.select(
        [pct < -5 - 1e-10, pct <= -2 + 1e-10, pct < 0, pct == 0, pct < 2 - 1e-10, pct <= 5 + 1e-10],
        range(6),
        default=6,
    )
    bands = np.bincount(edges.astype(int), minlength=len(BREADTH_BINS))
    amount_band = pd.cut(
        quotes.amount,
        [0, 5e7, 1e8, 5e8, 1e9, np.inf],
        labels=AMOUNT_BINS,
        right=False,
        include_lowest=True,
    )
    by_amount = quotes.assign(band=amount_band, turnover=turnover).groupby("band", observed=False)
    distribution = by_amount.agg(count=("symbol", "size"), amount=("turnover", "sum")).reset_index()
    columns = ["symbol", "name", "industry", "close", "change", "amount"]
    winners = active.loc[direction.gt(0)].sort_values(["change", "symbol"], ascending=[False, True])
    losers = active.loc[direction.lt(0)].sort_values(["change", "symbol"])
    industries = (
        quotes.dropna(subset=["industry", "change"])
        .groupby("industry", as_index=False)
        .agg(change=("change", "mean"), amount=("amount", "sum"), observed=("symbol", "size"))
        .sort_values(["change", "industry"], ascending=[False, True])
    )
    eligible_amounts = active["amount"].clip(lower=0).fillna(0)
    priced_amount = float(eligible_amounts.sum())
    classified = quotes.loc[quotes.industry.notna()]
    labelled_prices = classified.loc[classified.change.notna()]
    expected = metadata.get("expected")
    return {
        "date": str(metadata["date"]),
        "source": metadata.get("source") or SOURCE,
        "expected": int(expected) if expected is not None else None,
        "observed": len(quotes),
        "complete": bool(metadata.get("complete") and len(quotes) == expected),
        "classified": len(classified),
        "industry_map_scope": {
            "unclassified": len(quotes) - len(classified),
            "no_change": len(classified) - len(labelled_prices),
            "missing_amount": int(labelled_prices.amount.isna().sum()),
            "no_area": int(industries.amount.le(0).sum()),
        },
        "missing_amount": int(quotes.amount.isna().sum()),
        "eligible": len(active),
        "suspended": int((~quotes["tradable"]).sum()),
        "no_reference": int((quotes["tradable"] & quotes["change"].isna()).sum()),
        "advancing": advancing,
        "declining": declining,
        "flat": len(active) - advancing - declining,
        "advance_ratio": advancing / len(active) if len(active) else None,
        "median_return": float(direction.median()) if len(active) else None,
        "amount": total,
        "eligible_amount": priced_amount,
        "advancing_amount_share": (
            float(eligible_amounts[direction.gt(0)].sum()) / priced_amount
            if priced_amount and active.amount.notna().all()
            else None
        ),
        "volume": int(quotes["volume"].sum()),
        "top10_amount_share": float(turnover.nlargest(10).sum()) / total if total else None,
        "breadth_histogram": dict(zip(BREADTH_BINS, bands.tolist(), strict=True)),
        "amount_distribution": _rows(distribution),
        "gainers": _rows(winners[columns].head(10)),
        "losers": _rows(losers[columns].head(10)),
        "most_active": _rows(
            quotes.sort_values(["amount", "symbol"], ascending=[False, True])[columns].head(10)
        ),
        "industries": _rows(industries),
    }


def _industry_series(
    industry: str,
    sessions: list[str],
    snapshots: pd.DataFrame,
    bars: pd.DataFrame,
) -> pd.DataFrame:
    """Chain daily equal-weight returns using only classification snapshots already observable.

    Args:
        industry: Selected industry name.
        sessions: Ordered exchange sessions in the chart window.
        snapshots: Complete as-of snapshots including the latest one before the window.
        bars: Daily bars for the union of possible members in this industry.

    Returns:
        One row per session with index, return, share volume, amount and observed/reference
        counts. A coverage gap breaks the index and the next contiguous segment restarts at 100.
    """
    if snapshots.empty:
        return pd.DataFrame()
    memberships = {
        str(key)[:10]: set(group.loc[group["industry"].eq(industry), "symbol"])
        for key, group in snapshots.groupby("as_of")
    }
    dates = sorted(memberships)
    source_dates = {
        str(key)[:10]: str(group["date"].max())[:10] for key, group in snapshots.groupby("as_of")
    }
    groups = (
        {}
        if bars.empty
        else {
            str(key)[:10]: group.set_index("symbol") for key, group in _prices(bars).groupby("date")
        }
    )
    level = 100.0
    result = []
    for session in sessions:
        ptr = bisect_right(dates, session) - 1
        snapshot = dates[ptr] if ptr >= 0 else None
        members = memberships.get(snapshot, set())
        day = groups.get(session)
        matched = day.loc[day.index.isin(members)] if day is not None else pd.DataFrame()
        changes = matched["change"].dropna() if not matched.empty else pd.Series(dtype=float)
        change = float(changes.mean()) if len(changes) else None
        if change is not None:
            level *= 1 + change
        result.append(
            {
                "date": session,
                "snapshot": snapshot,
                "classification_date": source_dates.get(snapshot),
                "members": len(members),
                "observed": len(matched),
                "eligible": len(changes),
                "change": change,
                "index": level if change is not None else None,
                "volume": int(matched.volume.sum()) if len(matched) else None,
                "amount": float(matched.amount.sum()) if len(matched) else None,
            }
        )
        if change is None:
            level = 100.0
    return pd.DataFrame(result)


class MarketReader:
    """Read the frozen warehouse and incremental daily archive through the shared data protocol."""

    def __init__(self, directory: Path) -> None:
        from ..datahub import DataHub

        self.hub = DataHub(directory)

    def overview(self, as_of: str | None = None) -> dict:
        """Build a dated cross section from the unified stock and classification archive.

        Args:
            as_of: Exact trading session in YYYY-MM-DD format, or the last published day.

        Returns:
            JSON-ready coverage, breadth, turnover and equity/industry rankings.
        """
        quotes, info = self._panel(as_of)
        report = _cross_section(quotes, info)
        report["classification_date"] = info["classification_date"]
        return report

    def _panel(self, as_of: str | None) -> tuple[pd.DataFrame, dict]:
        """Join observed bars to the dated security master and latest known classification."""
        info = self.hub.day(as_of)
        day = str(info.get("date") or "")[:10]
        if not day or (as_of and day != as_of):
            raise ValueError("所选日期没有已发布的行情。")
        bars = self.hub.bars(None, day, day)
        if bars.empty:
            raise ValueError(f"{day} 还没有已入库的日线。")
        names = self.hub.symbols(day)[["symbol", "name"]]
        sectors = self.hub.sectors(day)
        labels = (
            sectors[["symbol", "industry"]]
            if not sectors.empty
            else pd.DataFrame(columns=["symbol", "industry"])
        )
        quotes = bars.merge(
            names,
            how="left",
            on="symbol",
            validate="one_to_one",
        ).merge(
            labels,
            how="left",
            on="symbol",
            validate="one_to_one",
        )
        info = dict(info)
        info["classification_date"] = str(sectors["date"].max())[:10] if not sectors.empty else None
        return quotes, info

    def stock_map(
        self,
        as_of: str,
        industry: str | None = None,
        order: str = "amount",
        search: str = "",
    ) -> dict:
        """Select a bounded stock treemap from the full dated local cross section.

        Args:
            as_of: Exact session in YYYY-MM-DD format.
            industry: Optional dated industry name, matched exactly.
            order: Rank by turnover (amount), best return (gainers) or worst return (losers).
            search: Optional literal substring of the stock name or symbol, applied before ranking.

        Returns:
            Coverage counts, pool and displayed turnover, and at most STOCK_MAP_LIMIT stocks.
            Only observations with a valid change and positive turnover can occupy area.
        """
        if order not in {"amount", "gainers", "losers"}:
            raise ValueError("order 必须是 amount、gainers 或 losers。")
        quotes, info = self._panel(as_of)
        stocks = _prices(quotes)
        if industry:
            stocks = stocks.loc[stocks.industry.eq(industry)]
        if term := search.strip():
            matches = stocks.symbol.str.contains(
                term,
                case=False,
                regex=False,
                na=False,
            )
            matches |= stocks.name.str.contains(
                term,
                case=False,
                regex=False,
                na=False,
            )
            stocks = stocks.loc[matches]

        tradable = stocks.loc[stocks.change.notna() & stocks.amount.gt(0) & stocks.tradable]
        key = "amount" if order == "amount" else "change"
        ranked = tradable.sort_values([key, "symbol"], ascending=[order == "losers", True])
        selected = ranked.head(STOCK_MAP_LIMIT)
        return {
            "date": str(info["date"])[:10],
            "observed": len(stocks),
            "eligible": len(tradable),
            "excluded": {
                "suspended": int((~stocks.tradable).sum()),
                "no_change": int((stocks.tradable & stocks.change.isna()).sum()),
                "missing_amount": int(
                    (stocks.tradable & stocks.change.notna() & stocks.amount.isna()).sum()
                ),
                "zero_amount": int(
                    (stocks.tradable & stocks.change.notna() & stocks.amount.eq(0)).sum()
                ),
            },
            "amount": float(tradable.amount.sum()),
            "displayed_amount": float(selected.amount.sum()),
            "rows": _rows(selected[["symbol", "name", "industry", "amount", "change", "close"]]),
        }

    def _window(self, end: str, count: int) -> list[str]:
        if not 1 <= count <= 250:
            raise ValueError("观察区间应为 1 至 250 个交易日。")
        first = (date.fromisoformat(end) - timedelta(days=count * 2 + 32)).isoformat()
        sessions = [str(day)[:10] for day in self.hub.sessions(first, end)]
        if not sessions or sessions[-1] != end:
            raise ValueError("所选日期没有交易日记录。")
        return sessions[-count:]

    def stock(
        self,
        symbol: str,
        end: str,
        count: int,
    ) -> dict:
        """Return raw stock candlesticks and observed trading volume.

        Args:
            symbol: Canonical Shanghai or Shenzhen stock identifier.
            end: Last session of the window, YYYY-MM-DD.
            count: Maximum market sessions in the window, from 1 to 250.

        Returns:
            Observed OHLCV records and coverage. Pre-listing dates have no records.
        """
        sessions = self._window(end, count)
        first = (date.fromisoformat(sessions[0]) - timedelta(days=60)).isoformat()
        bars = self.hub.bars([symbol], first, end).sort_values("date").copy()
        for field in ("close", "adj_close"):
            if field in bars:
                for window in (5, 10, 20):
                    bars[f"{field}_ma{window}"] = bars[field].rolling(window).mean()
        bars = bars.loc[pd.to_datetime(bars.date) >= pd.Timestamp(sessions[0])]
        if bars.empty or str(bars.iloc[-1]["date"])[:10] != end:
            raise ValueError(f"{symbol} 在 {end} 没有可用行情。")
        selected = _prices(bars)[
            [
                "date",
                "open",
                "high",
                "low",
                "close",
                *[key for key in bars if "_ma" in key],
                *[key for key in ("adj_open", "adj_high", "adj_low", "adj_close") if key in bars],
                "preclose",
                "volume",
                "amount",
                "tradable",
                "is_st",
                "change",
            ]
        ]
        selected["date"] = selected["date"].astype(str).str[:10]
        return {
            "symbol": symbol,
            "source": SOURCE,
            "requested_sessions": len(sessions),
            "rows": _rows(selected),
        }

    def capital(
        self,
        symbol: str,
        end: str,
        count: int,
    ) -> dict:
        """Align one stock's locally published market caps to the candlestick session window.

        Args:
            symbol: One canonical Shanghai or Shenzhen ordinary stock code.
            end: Inclusive last exchange session in YYYY-MM-DD format.
            count: Window length from 1 to 250 local exchange sessions.

        Returns:
            One row per session with total and circulating A-share market cap in yuan.
            Missing archive rows and published rows with null values are counted separately.
        """
        from ..equity_data.store import EquityStore

        sessions = self._window(end, count)
        source = EquityStore(self.hub.directory).observations(sessions[0], sessions[-1], [symbol])
        fields = ["total_market_cap", "circulating_a_market_cap"]
        # Reindex against the exchange calendar so isolated observations and gaps remain visible.
        observations = source.assign(date=source["date"].astype(str).str[:10]).set_index("date")
        values = observations[fields].reindex(pd.Index(sessions, name="date"))
        missing = [session for session in sessions if session not in observations.index]
        return {
            "symbol": symbol,
            "start": sessions[0],
            "end": sessions[-1],
            "requested_sessions": len(sessions),
            "observed_sessions": len(sessions) - len(missing),
            "missing_dates": missing,
            "valid_counts": {field: int(values[field].notna().sum()) for field in fields},
            "rows": _rows(values.reset_index()),
        }

    def industry(
        self,
        name: str,
        end: str,
        count: int,
    ) -> dict:
        """Construct a point-in-time, equal-weight industry index.

        Args:
            name: Exact industry label reported in the as-of classification.
            end: Last exchange session, YYYY-MM-DD.
            count: Requested number of market sessions, from 1 to 250.

        Returns:
            Index levels, share volume, return, method and dated member coverage.
        """
        sessions = self._window(end, count)
        history = self.hub.sector_history(sessions[0], end)
        members = (
            history.loc[history.industry.eq(name), "symbol"].unique().tolist()
            if not history.empty
            else []
        )
        if not members:
            raise ValueError("此区间没有该行业当时可用的分类快照。")
        bars = self.hub.bars(members, sessions[0], end)
        values = _industry_series(
            name,
            sessions,
            history,
            bars,
        )
        return {
            "industry": name,
            "source": SOURCE,
            "method": INDUSTRY_METHOD,
            "rows": _rows(values),
        }
