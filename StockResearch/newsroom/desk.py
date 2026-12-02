"""Run live news studies and publish auditable, observed-time equity factors."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from typing import TYPE_CHECKING

import pandas as pd
from openai import APIError

from ..factor_library.definitions import Definition
from ..workspace.planner import AgentError
from . import editor
from .archive import NewsArchive, fingerprint
from .sources import CHINA, SOURCES, PublicNews, source_headlines, stock_keys

if TYPE_CHECKING:
    from ..service import ResearchService


METRICS = {
    "balance": ("报道情绪净值", "100 × (正向报道数 − 负向报道数) / 相关报道数", "−100 至 100"),
    "events": ("重要事件报道数", "相关且重要度评分 ≥ 2 的去重报道条数", "条"),
}


def metrics(labels: dict) -> dict:
    """Count classified evidence, treating an empty observed sample as missing.

    Args:
        labels: Validated news labels indexed by evidence identifiers.

    Returns:
        Counts of relevant reports, tone distribution, net tone and significant reports.
    """
    relevant = [label for label in labels.values() if label["relevant"]]
    tones = [label["tone"] for label in relevant]
    return {
        "relevant": len(tones),
        "positive": tones.count(1),
        "negative": tones.count(-1),
        "neutral": tones.count(0),
        "balance": round(100 * sum(tones) / len(tones), 4) if tones else None,
        "events": sum(label["importance"] >= 2 for label in relevant) if tones else None,
    }


class NewsDesk:
    """Coordinate read-only source searches, independent editorial review and factor releases."""

    def __init__(self, service: ResearchService) -> None:
        self.service = service
        self.archive = NewsArchive(service.directory)

    def resolve(self, symbol: str | None) -> tuple[str, str]:
        """Resolve a code or an exact company name against the local stock master.

        Args:
            symbol: Six-digit code, qualified stock identifier, company name or market.

        Returns:
            Canonical symbol and local display name; the market uses an empty symbol.
        """
        if symbol is None:
            return "", "全市场"
        if not isinstance(symbol, str):
            raise ValueError("symbol 应为股票代码、简称或 market。")
        key = symbol.strip().upper()
        if key in {"", "MARKET", "全市场"}:
            return "", "全市场"
        listings = [stock for stock in self.service.universe() if key in stock_keys(stock)]
        if len(listings) != 1:
            raise ValueError("本地股票库无法唯一匹配该名称，请输入对应的沪深股票代码。")
        return listings[0]["symbol"], listings[0]["name"]

    def normalize(
        self,
        symbol: str = "",
        days: int = 3,
        sources: list[str] | None = None,
    ) -> dict:
        """Validate job parameters before scheduling a live request.

        Args:
            symbol: Market, exact company name or local stock code.
            days: Rolling lookback in days, from one to seven.
            sources: One or more registered public source identifiers.

        Returns:
            JSON-compatible canonical worker payload.
        """
        scope, _ = self.resolve(symbol)
        if type(days) is not int or not 1 <= days <= 7:
            raise ValueError("days 应为 1 至 7 的整数。")
        if sources is None:
            sources = list(SOURCES)
        if (
            not isinstance(sources, list)
            or not sources
            or not all(isinstance(source, str) and source in SOURCES for source in sources)
        ):
            raise ValueError("sources 应为非空新闻来源列表。")
        return {"symbol": scope, "days": days, "sources": sorted(set(sources))}

    def refresh(
        self,
        symbol: str = "",
        days: int = 3,
        sources: list[str] | None = None,
    ) -> dict:
        """Observe and archive an immutable live market or stock news snapshot.

        Args:
            symbol: Market selection or canonical company identifier.
            days: Rolling publication lookback; feed pages have bounded coverage.
            sources: Selected registered feeds.

        Returns:
            Short worker result with report identifier, metrics and coverage status.
        """
        payload = self.normalize(symbol, days, sources)
        scope, name = self.resolve(payload["symbol"])
        provider = PublicNews(scope, name if scope else "", days)
        captured: tuple[list[dict], dict] | None = None

        def retrieve() -> list[dict]:
            nonlocal captured
            if captured is None:
                captured = provider.collect(payload["sources"])
            return captured[0]

        edited = {"labels": {}, "highlights": []}
        model, mode, error_note = "", "", ""
        try:
            edited, model, mode = editor.edit(f"{name} {scope}".strip(), retrieve)
        except (APIError, ValueError, KeyError, TypeError, AgentError) as error:
            error_note = f"模型编辑未完成（{type(error).__name__}）。已保留来源原文，可重新检索。"

        articles = retrieve()
        coverage = captured[1]
        if all(row["status"] == "error" for row in coverage.values()):
            raise ValueError(
                "所选来源均未成功返回：" + "；".join(row["reason"] for row in coverage.values())
            )
        status = "empty" if not articles else "source_only" if error_note else "edited"
        profile = fingerprint([editor.REVISION, model, days, payload["sources"]])[:12]
        now = datetime.now(CHINA)
        identifier = fingerprint(
            [scope, now.date().isoformat(), profile, articles, coverage, status]
        )
        report = self.archive.save(
            {
                "id": "news_" + identifier[:24],
                "protocol": editor.REVISION,
                "profile": profile,
                "scope": scope or "market",
                "name": name,
                "days": days,
                "sources": payload["sources"],
                "available_at": now.isoformat(),
                "model": model,
                "retrieval_mode": mode,
                "status": status,
                "editor_error": error_note,
                "coverage": coverage,
                "complete_sources": all(row["status"] == "ok" for row in coverage.values()),
                "articles": articles,
                "source_headlines": source_headlines(articles) if status == "source_only" else [],
                **edited,
                "metrics": metrics(edited["labels"]),
            }
        )
        return {
            "report_id": report["id"],
            **{key: report[key] for key in ("scope", "status", "metrics")},
        }

    def publish(self, report_id: str, metric: str) -> dict:
        """Publish a daily stock factor using only actual complete-scope observations.

        Args:
            report_id: Fully assessed corporate snapshot selecting model, sources and lookback.
            metric: balance (net article tone) or events (important relevant article count).

        Returns:
            Immutable library revision covering the latest eligible stock snapshot per day.
        """
        if metric not in METRICS:
            raise ValueError("metric 应为 balance 或 events。")
        report = self.archive.get(report_id)
        if (
            report["scope"] == "market"
            or not report["complete_sources"]
            or not report["metrics"]["relevant"]
        ):
            raise ValueError("需要至少一条相关报道、全部选定源读取成功的个股快照。")
        profile = report["profile"]
        label, formula, unit = METRICS[metric]
        definition = Definition(
            factor_key=f"research.news_{metric}_{profile}",
            version="1",
            label=f"股票舆情 · {label} · {profile}",
            description=(
                f"{report['days']} 日检索窗口内、有限最新页的 {label}。"
                "同一股票和上海自然日取最后一次有效观察；无观察或无相关报道记缺失。"
                "同一事件的不同角度报道可能重复计数。"
            ),
            formula=formula,
            unit=unit,
            source=f"{report['model']} · "
            + " / ".join(SOURCES[source] for source in report["sources"]),
            availability="按简报实际生成时间（Asia/Shanghai）可用，用户须选择之后的交易决策时点。",
        )
        # Serialize publication and archival writes so simultaneous releases cannot drop observations.
        with closing(self.archive.connect()) as lock:
            lock.execute("BEGIN IMMEDIATE")
            reports = self.archive.factor_reports(profile)
            frame = pd.DataFrame(
                [
                    {
                        "date": row["available_at"][:10],
                        "symbol": row["scope"],
                        "available_at": row["available_at"],
                        "value": row["metrics"][metric],
                    }
                    for row in reports
                ]
            )
            lineage = {
                "protocol": editor.REVISION,
                "profile": profile,
                "model": report["model"],
                "sources": report["sources"],
                "lookback_days": report["days"],
                "reports": [row["id"] for row in reports],
            }
            release = self.service.factors.library.publish(definition, frame, lineage)
            lock.commit()
        return release
