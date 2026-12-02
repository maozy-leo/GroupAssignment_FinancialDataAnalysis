"""Bounded, local-only access to daily capital observations and timestamped news archives."""

from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, time
import json
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from ..datahub.hub import _period
from ..equity_data.query import CapitalResearch
from ..equity_data.store import EquityStore
from ..newsroom.sources import source_headlines
from ..storage.market import _normalized_symbols

CHINA = ZoneInfo("Asia/Shanghai")
MAX_SYMBOLS = 8
MAX_CAPITAL_ROWS = 24
MAX_NEWS_ROWS = 8
DAY = {"type": "string", "pattern": r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"}
STOCK_PATTERN = r"(?:60[0-9]{4}|688[0-9]{3})\.SH|(?:00[0-3][0-9]{3}|30[012][0-9]{3})\.SZ"
EVIDENCE_TOOLS = {
    "read_local_capital": (
        "查询本地股票日股本和市值。最多8只股票、每页24行，start/end 为含首尾的日期，不晚于当前研究终点。"
        "published 为供应商原值；with_disclosures 补充已生效且先前已公告的股本、按实际原始收盘价推算市值。"
        "股数单位为股、市值单位为人民币元。这是供应商当前保存的历史版本。",
        {
            "symbols": {
                "type": "array",
                "items": {"type": "string", "pattern": f"^(?:{STOCK_PATTERN})$"},
                "uniqueItems": True,
                "minItems": 1,
                "maxItems": MAX_SYMBOLS,
            },
            "start": DAY,
            "end": DAY,
            "basis": {"type": "string", "enum": ["published", "with_disclosures"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": MAX_CAPITAL_ROWS},
            "offset": {"type": "integer", "minimum": 0},
        },
        ("symbols", "start", "end"),
    ),
    "read_archived_news": (
        "读取指定时点实际已生成的最新一份市场或个股舆情档案。scope 为 market 或股票代码。"
        "as_of 必须是带时区的精确 ISO 时间。view=summary 返回引用原文的要点，sources 返回带链接和发布时间的来源归档。"
        "部分来源失败、空样本及模型降级状态分别标识。每页最多8行，无需发起在线新闻检索。",
        {
            "scope": {"type": "string", "pattern": f"^(?:market|{STOCK_PATTERN})$"},
            "as_of": {
                "type": "string",
                "maxLength": 40,
                "pattern": r"^\d{4}-\d\d-\d\dT\d\d:\d\d.*(?:Z|[+-]\d\d:\d\d)$",
            },
            "view": {"type": "string", "enum": ["summary", "sources"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": MAX_NEWS_ROWS},
            "offset": {"type": "integer", "minimum": 0},
        },
        ("scope", "as_of"),
    ),
}


def _pagination(limit: int, offset: int, maximum: int) -> None:
    if type(limit) is not int or not 1 <= limit <= maximum:
        raise ValueError(f"limit 须为 1 至 {maximum} 的整数。")
    if type(offset) is not int or not 0 <= offset <= 2**63 - 1:
        raise ValueError("offset 须为非负、有符号 64 位整数。")


def _citation(article: dict) -> dict:
    return {
        key: article[key]
        for key in ("id", "title", "url", "publisher", "source", "published_at", "precision")
    }


class MarketEvidence:
    """Expose bounded evidence from the researcher's local workspace and evaluation window."""

    def __init__(self, workspace: Path, research_end: str) -> None:
        self.workspace = Path(workspace)
        self.research_end = date.fromisoformat(research_end)

    def read_local_capital(
        self,
        symbols: list[str],
        start: str,
        end: str,
        basis: str = "published",
        limit: int = 12,
        offset: int = 0,
    ) -> dict:
        """Query selected securities and dates through the same protocol as the capital API.

        Args:
            symbols: One to eight distinct qualified Shanghai or Shenzhen equity codes.
            start: Inclusive first session, YYYY-MM-DD.
            end: Inclusive last session, bounded by the current research window.
            basis: published or with_disclosures.
            limit: Maximum rows in this page.
            offset: Nonnegative offset in date/stock order.

        Returns:
            Per-stock dated observations, source provenance, units and pagination.
        """
        if not isinstance(symbols, list) or not 1 <= len(symbols) <= MAX_SYMBOLS:
            raise ValueError(f"symbols 须含 1 至 {MAX_SYMBOLS} 只不同股票。")
        codes = _normalized_symbols(symbols)
        _period(start, end)
        _pagination(limit, offset, MAX_CAPITAL_ROWS)
        if basis not in {"published", "with_disclosures"}:
            raise ValueError("basis 应为 published 或 with_disclosures。")
        if date.fromisoformat(end) > min(self.research_end, datetime.now(CHINA).date()):
            raise ValueError("end 应不晚于当前研究终点或上海当前日期。")
        metadata = {
            "symbols": codes,
            "start": start,
            "end": end,
            "basis": basis,
            "cash_unit": "CNY",
            "share_unit": "shares",
            "source": "Eastmoney/RPT_VALUEANALYSIS_DET",
            "vintage": "当前本地历史版本，未留存供应商历史修订时间。",
        }
        if not (self.workspace / "equity_data" / "equity.duckdb").is_file():
            return {
                **metadata,
                "total": 0,
                "returned": 0,
                "rows": [],
                "coverage": None,
                "next_offset": None,
            }
        result = CapitalResearch(EquityStore(self.workspace, read_only=True)).page(
            start,
            end,
            codes,
            basis,
            limit,
            offset,
        )
        count = len(result["rows"])
        return {
            **metadata,
            **result,
            "returned": count,
            "next_offset": offset + count if offset + count < result["total"] else None,
        }

    def read_archived_news(
        self,
        scope: str,
        as_of: str,
        view: str = "summary",
        limit: int = 4,
        offset: int = 0,
    ) -> dict:
        """Read the last locally observable news report at a point in time.

        Args:
            scope: market or one qualified local stock code.
            as_of: ISO 8601 instant with explicit timezone. Capped at now and the
                research end day's final Shanghai instant.
            view: summary for cited findings, sources for attributed raw evidence.
            limit: Number of results, at most eight.
            offset: Zero-based offset in the selected report.

        Returns:
            Actual selection cutoff, report vintage, coverage and paginated evidence.
            No archive or no report at cutoff produces the same empty result.
        """
        _pagination(limit, offset, MAX_NEWS_ROWS)
        if not isinstance(scope, str) or view not in {"summary", "sources"}:
            raise ValueError("scope 须为 market 或股票代码，view 须为 summary 或 sources。")
        symbol = "market" if scope == "market" else _normalized_symbols([scope])[0]
        if not isinstance(as_of, str) or "T" not in as_of:
            raise ValueError("as_of 须为带时区的 ISO 时间戳，例如 2026-12-02T15:00:00+08:00。")
        stamp = datetime.fromisoformat(as_of)
        if stamp.tzinfo is None:
            raise ValueError("as_of 须包含明确时区。")
        ceiling = datetime.combine(self.research_end, time.max, CHINA)
        cutoff = min(stamp.astimezone(CHINA), ceiling, datetime.now(CHINA)).isoformat(
            timespec="microseconds"
        )
        base = {"scope": symbol, "as_of": cutoff, "view": view, "offset": offset}
        path = self.workspace / "newsroom" / "observations.sqlite3"
        if path.is_file():
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                # All archive keys use Shanghai ISO timestamps. Comparing their canonical local
                # text preserves microseconds that SQLite's Julian-date conversion would round.
                row = db.execute(
                    "SELECT document FROM reports WHERE scope=? AND available_at<=? "
                    "ORDER BY available_at DESC,id DESC LIMIT 1",
                    [symbol, cutoff],
                ).fetchone()
                if row:
                    return self._news_page(json.loads(row[0]), base, limit)
        return {
            **base,
            "status": "no_archive",
            "report_id": None,
            "total": 0,
            "returned": 0,
            "next_offset": None,
            "rows": [],
        }

    @staticmethod
    def _news_page(report: dict, base: dict, limit: int) -> dict:
        evidence = {article["id"]: article for article in report["articles"]}
        if base["view"] == "sources":
            rows = [
                _citation(article)
                | {"excerpt": article["excerpt"], "label": report["labels"].get(key)}
                for key, article in evidence.items()
            ]
        elif report["status"] == "source_only":
            keys = report.get("source_headlines", source_headlines(report["articles"]))
            rows = [
                {
                    "kind": "source_headline",
                    "text": evidence[key]["title"],
                    "sources": [_citation(evidence[key])],
                }
                for key in keys
            ]
        else:
            rows = [
                {
                    "kind": "editorial",
                    "text": point["text"],
                    "quote": point["quote"],
                    "sources": [_citation(evidence[key]) for key in point["refs"]],
                }
                for point in report["highlights"]
            ]
        start = base["offset"]
        page = rows[start : start + limit]
        return {
            **base,
            "report_id": report["id"],
            "available_at": report["available_at"],
            "status": report["status"],
            "coverage": report["coverage"],
            "model": report["model"],
            "profile": report["profile"],
            "metrics": report["metrics"] if report["status"] == "edited" else None,
            "total": len(rows),
            "returned": len(page),
            "next_offset": start + len(page) if start + len(page) < len(rows) else None,
            "rows": page,
        }
