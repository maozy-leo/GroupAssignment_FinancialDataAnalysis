"""General news and company-specific headlines from public sources."""

from typing import Any

from dash import Dash, Input, Output, ctx, dcc, html

from ..interface.stock_selection import stock_option
from .feed import cached_feed, latest
from .sources import SOURCES, stock_keys


def layout(service: Any, query: dict | None = None) -> html.Div:
    """Build the news tabs and restore the stock from an inbound link.

    Args:
        service: Workspace with the stock master.
        query: Optional tab and issuer identifier.

    Returns:
        News page with a scope-specific source list.
    """
    query = query or {}
    stock_view = query.get("tab") == "stock" or bool(query.get("symbol"))
    stocks = service.universe() if stock_view else []
    requested = str(query.get("symbol") or "600519").upper()
    code = next((row["symbol"] for row in stocks if requested in stock_keys(row)), None)
    options = [
        stock_option(row["symbol"], row["name"])
        for row in stocks
    ]
    return html.Div(
        [
            html.Link(rel="stylesheet", href="/api/v1/news/assets/news.css"),
            html.H1("舆情中心"),
            html.Nav(
                [
                    dcc.Link("综合要闻", href="/news", className="" if stock_view else "active"),
                    dcc.Link("个股新闻", href="/news?tab=stock", className="active" if stock_view else ""),
                ],
                className="news-tabs",
            ),
            dcc.Store(id="news-mode", data="stock" if stock_view else "general"),
            html.Div(
                dcc.Dropdown(options, [code] if code else [], multi=True, id="news-symbol", placeholder="搜索股票代码或简称"),
                hidden=not stock_view,
            ),
            html.Button("同步新闻", id="news-sync", className="btn"),
            dcc.Loading(html.Section(id="news-body", **{"aria-live": "polite"})),
        ],
        className="newsroom",
    )


def _render(report: dict, history: list[dict] | None = None) -> html.Div:
    """Render dated source headlines and any feed-specific retrieval failures.

    Args:
        report: Headline collection with article timestamps and coverage.
        history: Optional argument accepted for legacy report callers.

    Returns:
        Linked headlines in publication order.
    """
    rows = []
    for article in report["articles"]:
        published = article["published_at"][:10 if article["precision"] == "day" else 16]
        rows.append(html.Article([
            html.Small(f"{published.replace('T', ' ')} · {article['publisher']}"),
            html.H3(html.A(article["title"], href=article["url"], target="_blank", rel="noopener noreferrer")),
            html.P(article["excerpt"]) if article["excerpt"] else None,
        ]))
    failed = [SOURCES[key] for key, info in report["coverage"].items() if info["status"] == "error"]
    return html.Div([
        html.Small("近 7 天 · 更新于 " + report["available_at"][:16].replace("T", " ")),
        html.P("暂未取得：" + "、".join(failed)) if failed else None,
        *(rows or [html.P("近 7 天检索到的来源中暂无匹配新闻。")]),
    ], className="news-feed")


def register_callbacks(app: Dash, service: Any) -> None:
    """Load the cached feed for the selected mode and issuer.

    Args:
        app: Dash application.
        service: Workspace supplying canonical stock names.
    """
    @app.callback(Output("news-body", "children"), Input("news-mode", "data"), Input("news-symbol", "value"), Input("news-sync", "n_clicks"))
    def display(mode: str, symbol: list[str] | None, clicks: int | None) -> Any:
        """Return the selected feed or its scoped availability message."""
        if mode == "stock" and not symbol:
            return html.P("请选择股票。")
        try:
            if ctx.triggered_id == "news-sync":
                cached_feed.cache_clear()
            if mode != "stock":
                return _render(latest("", ""))
            names = {row["symbol"]: row["name"] for row in service.universe()}
            return [html.Section([html.H2(names[code]), _render(latest(code, names[code]))])
                    for code in symbol if code in names]
        except ValueError as error:
            return html.P(str(error), role="status")
