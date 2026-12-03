"""Bounded public news searches and company disclosures with explicit source time precision."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from html import unescape
import json
import re
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo

from xml.etree import ElementTree
from email.utils import parsedate_to_datetime

import requests

CHINA = ZoneInfo("Asia/Shanghai")
SOURCES = {"chinanews": "中国新闻网财经", "sina": "新浪财经滚动", "eastmoney": "东方财富新闻检索", "cninfo": "巨潮资讯公告"}
ITEM_LIMIT = 18

# Alternative issuer names are resolved against the installed stock master before searching.
ALIASES = {
    "600519.SH": ("茅台", "贵州茅台酒股份有限公司"),
    "600036.SH": ("招行", "招商银行股份有限公司"),
    "300750.SZ": ("CATL", "宁德时代新能源科技股份有限公司"),
    "002594.SZ": ("BYD", "比亚迪股份有限公司"),
    "000858.SZ": ("宜宾五粮液股份有限公司",),
    "601398.SH": ("工行", "中国工商银行股份有限公司"),
    "601288.SH": ("农行", "中国农业银行股份有限公司"),
    "601939.SH": ("建行", "中国建设银行股份有限公司"),
}


def stock_keys(stock: dict) -> tuple[str, ...]:
    """Return canonical identifiers and unambiguous curated aliases for a local listing."""
    symbol = stock["symbol"]
    return (symbol, symbol.split(".")[0], stock["name"].upper(), *ALIASES.get(symbol, ()))


def source_headlines(articles: list[dict]) -> list[str]:
    """Select up to four attributable titles when the editor is unavailable.

    Args:
        articles: Candidate source records already matched to the requested scope.

    Returns:
        Original evidence IDs prioritizing issuer notices, then recency. The selection
        carries no relevance, significance, or sentiment label.
    """
    ranked = sorted(
        articles, key=lambda row: (row["source"] == "cninfo", row["published_at"]), reverse=True
    )
    selected: list[str] = []
    publishers: set[str] = set()
    for row in ranked:
        if row["publisher"] not in publishers:
            selected.append(row["id"])
            publishers.add(row["publisher"])
        if len(selected) == 4:
            return selected
    return (selected + [row["id"] for row in ranked if row["id"] not in selected])[:4]


def plain(value: str, length: int = 180) -> str:
    """Normalize a bounded publisher text field for plain-text rendering."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", "", unescape(str(value or "")))).strip()[:length]


def safe_link(url: str, domain: str) -> str:
    """Return a publisher HTTPS link or an empty string for invalid destinations."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (
        parts.scheme not in {"https", "http"}
        or parts.username
        or parts.password
        or not (host == domain or host.endswith("." + domain))
    ):
        return ""
    return urlunsplit(("https", host, parts.path, parts.query, ""))


@dataclass(frozen=True)
class Article:
    """One public headline, its excerpt, publisher, source and source-provided timestamp."""

    title: str
    excerpt: str
    url: str
    publisher: str
    source: str
    published_at: str
    precision: str = "second"
    code: str = ""

    def document(self) -> dict:
        """Return the normalized source evidence and stable canonical article identifier."""
        return asdict(self) | {"article_id": sha256(self.url.encode()).hexdigest()[:24]}


class PublicNews:
    """Search fixed public endpoints; callers supply stock scope and an observation cutoff."""

    def __init__(
        self,
        symbol: str,
        name: str,
        days: int,
    ) -> None:
        self.symbol = symbol
        self.name = name
        self.days = days
        self.now = datetime.now(CHINA)
        self.start = self.now - timedelta(days=days)

    @staticmethod
    def _request(
        url: str,
        params: dict,
        referer: str,
        *,
        post: bool = False,
    ) -> str:
        options = {"headers": {"User-Agent": "Mozilla/5.0", "Referer": referer}, "timeout": (5, 12)}
        if post:
            response = requests.post(url, data=params, **options)
        else:
            response = requests.get(url, params=params, **options)
        response.raise_for_status()
        return response.content.decode(response.apparent_encoding or "utf-8").lstrip("\ufeff") if "chinanews.com.cn" in url else response.content.decode("utf-8-sig")

    def sina(self) -> list[Article]:
        """Read the newest entries of Sina's public stock-news feed."""
        payload = self._request(
            "https://feed.mix.sina.com.cn/api/roll/get",
            {"pageid": 153, "lid": 2516 if self.symbol else 2515, "num": 50, "page": 1},
            "https://finance.sina.com.cn/",
        )
        result = json.loads(payload)["result"]
        if result["status"]["code"] != 0:
            raise ValueError("新浪财经返回非成功状态。")
        return [
            Article(
                plain(row["title"]),
                plain(row.get("intro")),
                safe_link(row["url"], "sina.com.cn") or safe_link(row["url"], "sina.cn"),
                plain(row.get("media_name")) or "新浪财经",
                "sina",
                datetime.fromtimestamp(int(row["ctime"]), CHINA).isoformat(),
            )
            for row in result["data"]
            if row.get("ctime")
        ]

    def eastmoney(self) -> list[Article]:
        """Search Eastmoney's news index for a stock name or domestic equity-market coverage."""
        arguments = {
            "uid": "",
            "keyword": self.name or "宏观经济",
            "type": ["cmsArticleWebOld"],
            "client": "web",
            "clientType": "web",
            "param": {
                "cmsArticleWebOld": {
                    "searchScope": "default",
                    "sort": "time",
                    "pageIndex": 1,
                    "pageSize": 30,
                    "preTag": "",
                    "postTag": "",
                }
            },
        }
        payload = self._request(
            "https://search-api-web.eastmoney.com/search/jsonp",
            {"cb": "jQuery", "param": json.dumps(arguments, ensure_ascii=False)},
            "https://so.eastmoney.com/",
        )
        match = re.fullmatch(r"\s*jQuery\((.*)\);?\s*", payload, re.S)
        if not match:
            raise ValueError("新闻检索响应格式发生变化。")
        rows = json.loads(match.group(1))["result"]["cmsArticleWebOld"]
        return [
            Article(
                plain(row["title"]),
                plain(row.get("content")),
                safe_link(row["url"], "eastmoney.com"),
                plain(row.get("mediaName")) or "东方财富",
                "eastmoney",
                datetime.fromisoformat(row["date"]).replace(tzinfo=CHINA).isoformat(),
            )
            for row in rows
        ]

    def chinanews(self) -> list[Article]:
        """Read the China News Service finance RSS feed with publisher timestamps."""
        payload = self._request("https://www.chinanews.com.cn/rss/finance.xml", {}, "https://www.chinanews.com.cn/")
        try:
            items = ElementTree.fromstring(payload).findall(".//item")
        except ElementTree.ParseError as error:
            raise ValueError("财经 RSS 格式无效。") from error
        articles = []
        for item in items:
            stamp = item.findtext("pubDate")
            if not stamp:
                continue
            articles.append(Article(
                plain(item.findtext("title")), plain(item.findtext("description")),
                safe_link(item.findtext("link") or "", "chinanews.com.cn"),
                "中国新闻网", "chinanews", parsedate_to_datetime(stamp).astimezone(CHINA).isoformat(),
            ))
        return articles

    def cninfo(self) -> list[Article]:
        """Read public issuer notices. The provider usually reports a publication date only."""
        payload = self._request(
            "https://www.cninfo.com.cn/new/hisAnnouncement/query",
            {
                "pageNum": 1,
                "pageSize": 30,
                "column": "szse",
                "tabName": "fulltext",
                "stock": "",
                "searchkey": self.name,
                "sortName": "time",
                "sortType": "desc",
                "seDate": f"{self.start.date()}~{self.now.date()}",
                "isHLtitle": "true",
            },
            "https://www.cninfo.com.cn/",
            post=True,
        )
        doc = json.loads(payload)
        if "announcements" not in doc:
            raise ValueError("巨潮公告检索未返回有效列表。")
        articles = []
        for row in doc["announcements"] or []:
            code = str(row.get("secCode", ""))
            if not re.fullmatch(r"(?:60[0135]|688|00[0123]|30[012])\d{3}", code):
                continue
            path = str(row.get("adjunctUrl", ""))
            if not re.fullmatch(r"finalpage/[\d-]+/[\da-zA-Z_-]+\.pdf", path, flags=re.I):
                continue
            stamp = datetime.fromtimestamp(int(row["announcementTime"]) / 1000, CHINA)
            articles.append(
                Article(
                    plain(row["announcementTitle"]),
                    "",
                    "https://static.cninfo.com.cn/" + path,
                    plain(row["secName"]),
                    "cninfo",
                    stamp.isoformat(),
                    "day",
                    code,
                )
            )
        return articles

    def collect(self, sources: list[str]) -> tuple[list[dict], dict]:
        """Fetch in parallel and interleave eligible unique articles to bound source dominance.

        Args:
            sources: Allowlisted source identifiers.

        Returns:
            Up to ITEM_LIMIT evidence records and per-source coverage/errors. Each feed
            is one recent bounded page, not an exhaustive archive of the lookback window.
        """
        groups: dict[str, list[Article]] = {}
        coverage: dict[str, dict] = {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            fetchers = {"chinanews": self.chinanews, "sina": self.sina, "eastmoney": self.eastmoney, "cninfo": self.cninfo}
            futures = {key: pool.submit(fetchers[key]) for key in sources}
            for key, future in futures.items():
                try:
                    raw = future.result()
                    eligible = sorted(
                        (row for row in raw if self.accepts(row)),
                        key=lambda article: article.published_at,
                        reverse=True,
                    )
                    groups[key] = eligible
                    coverage[key] = {"read": len(raw), "matched": len(eligible), "status": "ok"}
                except (requests.RequestException, ValueError, KeyError, TypeError) as error:
                    coverage[key] = {
                        "status": "error",
                        "reason": f"{SOURCES[key]} 读取失败（{type(error).__name__}）",
                    }
        candidates = []
        seen_urls, seen_titles = set(), set()
        for index in range(max(map(len, groups.values()), default=0)):
            for items in groups.values():
                if index >= len(items):
                    continue
                article = items[index]
                title_key = re.sub(r"[\W_]+", "", article.title).casefold()
                if article.url in seen_urls or title_key in seen_titles:
                    continue
                seen_urls.add(article.url)
                seen_titles.add(title_key)
                candidates.append(article.document() | {"id": f"N{len(candidates) + 1}"})
                if len(candidates) == ITEM_LIMIT:
                    return candidates, coverage
        return candidates, coverage

    def accepts(self, article: Article) -> bool:
        """Check publication window and explicit issuer match for individual-stock studies."""
        stamp = datetime.fromisoformat(article.published_at)
        if not article.title or not article.url or not self.start <= stamp <= self.now:
            return False
        if not self.symbol:
            return any(
                term in article.title + " " + article.excerpt
                for term in (
                    "央行", "经济", "国务院", "财政", "政策", "美联储", "通胀", "利率",
                    "贸易", "关税", "外交", "国际", "能源", "原油", "降息", "就业", "GDP",
                    "通报", "突发", "地震", "峰会", "统计局", "货币", "发改委",
                )
            )
        code = self.symbol.split(".")[0]
        if article.code:
            return article.code == code
        content = article.title + " " + article.excerpt
        return bool(re.search(rf"(?<!\d){code}(?!\d)", content) or self.name in content)
