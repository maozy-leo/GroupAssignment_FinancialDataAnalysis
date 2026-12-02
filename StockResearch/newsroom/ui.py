"""Market and issuer news dashboard with source-linked evidence and observed factor history."""

from __future__ import annotations

from collections import Counter
from typing import Any

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
import plotly.graph_objects as go

from .desk import METRICS, NewsDesk
from .sources import SOURCES, source_headlines, stock_keys


def field(label: str, control: Any) -> html.Div:
    return html.Div([html.Label(label), control], className="news-field")


def layout(service: Any, query: dict | None = None) -> html.Div:
    """Build the market and single-stock news workspace.

    Args:
        service: Shared workspace with local stock names and news archives.
        query: Parsed deep-link arguments with optional symbol.

    Returns:
        Dash layout for retrieving, exploring and publishing news observations.
    """
    listings = service.universe()
    options = [{"label": "全市场", "value": "market"}] + [
        {
            "label": f"{row['symbol']} · {row['name']}",
            "value": row["symbol"],
            "search": " ".join(stock_keys(row)),
        }
        for row in listings
    ]
    requested = (query or {}).get("symbol", "market")
    scope = next(
        (row["symbol"] for row in listings if requested.upper() in stock_keys(row)),
        "market",
    )
    return html.Div(
        [
            html.Link(rel="stylesheet", href="/api/v1/news/assets/news.css"),
            html.Div(
                [
                    html.H1("舆情中心"),
                    html.P("跟踪市场新闻与上市公司公告，按实际观测时间保存研究信号。"),
                ],
                className="news-heading",
            ),
            html.Div(
                [
                    field(
                        "研究范围",
                        dcc.Dropdown(
                            options,
                            scope,
                            id="news-scope",
                            clearable=False,
                        ),
                    ),
                    field(
                        "回看范围",
                        dcc.Dropdown(
                            [{"label": f"最近 {i} 天", "value": i} for i in [1, 3, 7]],
                            3,
                            id="news-days",
                            clearable=False,
                        ),
                    ),
                    field(
                        "检索来源",
                        dcc.Checklist(
                            [{"label": name, "value": key} for key, name in SOURCES.items()],
                            list(SOURCES),
                            id="news-sources",
                            className="news-checklist",
                        ),
                    ),
                    html.Button("检索并生成简报", id="news-submit", className="btn"),
                ],
                className="news-controls",
            ),
            html.Div(id="news-submit-state", role="status"),
            html.Div(id="news-job-state", role="status"),
            dcc.Store(id="news-job", storage_type="session"),
            dcc.Store(id="news-finished"),
            dcc.Interval(id="news-poll", interval=2500, disabled=True),
            field(
                "已归档的观察时点",
                dcc.Dropdown(id="news-report", clearable=False, placeholder="尚无快照"),
            ),
            dcc.Loading(html.Div(id="news-body"), delay_show=200),
            html.Div(
                [
                    field(
                        "研究因子",
                        dcc.Dropdown(
                            [{"label": info[0], "value": key} for key, info in METRICS.items()],
                            "balance",
                            id="news-factor",
                            clearable=False,
                        ),
                    ),
                    html.Button(
                        "发布同口径个股观测至因子库",
                        id="news-publish",
                        className="btn",
                        disabled=True,
                    ),
                    html.Span(id="news-factor-state", role="status"),
                ],
                className="news-release",
            ),
        ],
        className="newsroom",
    )


def _tone_graph(report: dict) -> dcc.Graph:
    counts = Counter(
        (label["event"], label["tone"]) for label in report["labels"].values() if label["relevant"]
    )
    events = sorted(
        {item[0] for item in counts}, key=lambda event: sum(counts[event, i] for i in [-1, 0, 1])
    )
    figure = go.Figure()
    for tone, name, color in [
        (1, "正向", "#be583d"),
        (0, "中性", "#a2ada8"),
        (-1, "负向", "#257566"),
    ]:
        figure.add_bar(
            name=name,
            y=events,
            x=[counts[event, tone] for event in events],
            orientation="h",
            marker_color=color,
            hovertemplate="%{y} · %{x} 条<extra></extra>",
        )
    figure.update_layout(
        template="plotly_white",
        barmode="stack",
        height=230 + len(events) * 12,
        margin=dict(
            l=62,
            r=8,
            t=10,
            b=34,
        ),
        legend=dict(orientation="h", y=-0.18),
        xaxis=dict(title="相关报道（条）", dtick=1),
        font=dict(size=12),
    )
    return dcc.Graph(figure=figure, config={"displayModeBar": False})


def _trend_graph(snapshots: list[dict], selected: dict) -> dcc.Graph:
    observed = [
        row
        for row in reversed(snapshots)
        if row["available_at"] <= selected["available_at"]
        and row["metrics"]["balance"] is not None
        and row["complete_sources"]
    ]
    chart = go.Figure(
        go.Scatter(
            x=[row["available_at"][:19].replace("T", " ") for row in observed],
            y=[row["metrics"]["balance"] for row in observed],
            mode="lines+markers",
            line=dict(color="#165a4b", width=2),
            marker=dict(size=7),
            customdata=[row["metrics"]["relevant"] for row in observed],
            hovertemplate="%{x}<br>净情绪 %{y:.1f} · %{customdata} 条<extra></extra>",
        )
    )
    chart.add_hline(y=0, line_dash="dot", line_color="#b6c1ba")
    chart.update_layout(
        template="plotly_white",
        height=245,
        margin=dict(
            l=39,
            r=12,
            t=12,
            b=38,
        ),
        yaxis=dict(range=[-105, 105], title="净情绪"),
        xaxis=dict(type="date", nticks=4),
    )
    return dcc.Graph(figure=chart, config={"displayModeBar": False})


def evidence_link(article: dict, label: str) -> html.A:
    return html.A(
        label,
        href=article["url"],
        target="_blank",
        rel="noopener noreferrer",
    )


def publication_label(article: dict) -> str:
    """Render source timestamps without implying intraday precision for issuer PDFs."""
    if article["precision"] == "day":
        return article["published_at"][:10]
    return article["published_at"][:16].replace("T", " ")


def _render(report: dict, history: list[dict]) -> html.Div:
    by_id = {item["id"]: item for item in report["articles"]}
    metrics = report["metrics"]
    rows = []
    for point in report["highlights"]:
        rows.append(
            html.Li(
                [
                    html.P(point["text"]),
                    html.Small(f"来源摘录  “{point['quote']}”"),
                    html.Div(
                        [
                            evidence_link(
                                by_id[key],
                                f"{key} · {by_id[key]['publisher']} · {publication_label(by_id[key])}",
                            )
                            for key in point["refs"]
                        ],
                        className="news-citations",
                    ),
                ]
            )
        )
    is_source_selection = report["status"] == "source_only"
    if is_source_selection:
        for key in report.get("source_headlines", source_headlines(report["articles"])):
            article = by_id[key]
            rows.append(
                html.Li(
                    [
                        evidence_link(article, article["title"]),
                        html.Small(f"  {article['publisher']} · {publication_label(article)}"),
                    ]
                )
            )
    coverage = [
        html.Div(
            [
                html.Strong(SOURCES[source]),
                html.Span(
                    f"{row['matched']} 条匹配 / 读取 {row['read']} 条"
                    if row["status"] == "ok"
                    else row["reason"]
                ),
            ]
        )
        for source, row in report["coverage"].items()
    ]
    evidence = []
    for item in report["articles"]:
        label = report["labels"].get(item["id"])
        tags = ""
        if label:
            tags = (
                f"{label['event']} · " + {-1: "负向", 0: "中性", 1: "正向"}[label["tone"]]
                if label["relevant"]
                else "已筛除"
            )
        published = publication_label(item)
        evidence.append(
            html.Details(
                [
                    html.Summary(
                        [html.Small(item["id"]), html.Strong(item["title"]), html.Span(tags)]
                    ),
                    html.P(item["excerpt"] or "来源提供公告标题及 PDF 原文。"),
                    html.Div(
                        [
                            html.Span(
                                f"{item['publisher']} · {published} · {SOURCES[item['source']]}"
                            ),
                            evidence_link(item, "打开来源 ↗"),
                        ],
                        className="news-evidence-meta",
                    ),
                ]
            )
        )
    balance = "—" if metrics["balance"] is None else f"{metrics['balance']:+.1f}"
    cards = [
        (str(len(by_id)), "候选报道"),
        (str(metrics["relevant"]) if report["status"] == "edited" else "—", "相关报道"),
        (balance, "净情绪"),
        (str(metrics["events"]) if metrics["events"] is not None else "—", "重要报道"),
    ]
    stock_link = (
        []
        if report["scope"] == "market"
        else [dcc.Link("查看个股日线 →", href=f"/market?tab=stock&stock={report['scope']}")]
    )
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.H2(report["name"] + "舆情简报"),
                            html.Small(
                                f"观测于 {report['available_at'][:19].replace('T', ' ')} 上海时间 · "
                                f"最近 {report['days']} 天 · {report['model'] or '来源归档'}"
                            ),
                        ]
                    ),
                    *stock_link,
                ],
                className="news-title",
            ),
            html.Div(
                [html.Div([html.Strong(value), html.Span(label)]) for value, label in cards],
                className="news-metrics",
            ),
            html.Section(
                [
                    html.H3("来源标题选送" if is_source_selection else "关键动态"),
                    html.P(report["editor_error"] + " 以下按公告、发布时间和来源多样性选送原文。")
                    if is_source_selection
                    else None,
                    html.Ol(rows)
                    if rows
                    else html.P(report["editor_error"] or "本次检索没有可提炼的相关报道。"),
                ],
                className="news-highlights",
            ),
            html.Div(
                [
                    html.Section(
                        [
                            html.H3("事件与报道情绪"),
                            _tone_graph(report)
                            if metrics["relevant"]
                            else html.P("暂无有效分类。"),
                        ]
                    ),
                    html.Section(
                        [
                            html.H3("同口径净情绪轨迹"),
                            _trend_graph(history, report),
                            html.Small("只显示截至本简报生成时已归档且所选来源均返回的观测。"),
                        ]
                    ),
                ],
                className="news-charts",
            ),
            html.Section(
                [
                    html.H3("来源覆盖"),
                    html.Div(coverage, className="news-coverage"),
                    html.Small(
                        "每个来源读取最近一页，最多交错选取 18 条标题或短摘要。净情绪 = 100 ×（正向 − 负向）/ 相关报道数。"
                    ),
                ]
            ),
            html.Section(
                [
                    html.H3("来源证据"),
                    html.Div(evidence, className="news-evidence")
                    if evidence
                    else html.P("没有匹配的来源条目。"),
                ]
            ),
        ],
        className="news-report",
    )


def register_callbacks(app: Dash, service: Any) -> None:
    """Register background refresh, history selection and explicit publication controls.

    Args:
        app: Shared research Dash application.
        service: Workspace providing the stock universe, job journal and factor library.

    Returns:
        None. Adds callbacks to the application.
    """

    @app.callback(
        Output("news-job", "data"),
        Output("news-submit-state", "children"),
        Input("news-submit", "n_clicks"),
        State("news-scope", "value"),
        State("news-days", "value"),
        State("news-sources", "value"),
        prevent_initial_call=True,
    )
    def submit(
        _: int | None,
        scope: str,
        days: int,
        sources: list[str],
    ) -> tuple[Any, str]:
        try:
            job = service.jobs.submit(
                "newsroom_refresh", NewsDesk(service).normalize(scope, days, sources)
            )
            return job["id"], ""
        except ValueError as error:
            return no_update, str(error)

    @app.callback(
        Output("news-job-state", "children"),
        Output("news-finished", "data"),
        Output("news-poll", "disabled"),
        Input("news-job", "data"),
        Input("news-poll", "n_intervals"),
    )
    def poll(identifier: str | None, _: int) -> tuple[str, Any, bool]:
        if not identifier:
            return "", no_update, True
        try:
            job = service.jobs.get(identifier)
        except ValueError as error:
            return str(error), no_update, True
        if job["status"] == "running":
            return "正在检索公开来源并核对简报引用…", no_update, False
        if job["status"] == "completed":
            return "", job["result"]["report_id"], True
        return job["error"] or "任务未完成。", no_update, True

    @app.callback(
        Output("news-report", "options"),
        Output("news-report", "value"),
        Input("news-scope", "value"),
        Input("news-finished", "data"),
    )
    def history(scope: str, _: str | None) -> tuple[list[dict], str | None]:
        reports = NewsDesk(service).archive.history(scope or "market")
        options = [
            {
                "value": row["id"],
                "label": (
                    row["available_at"][:19].replace("T", " ")
                    + " · "
                    + str(row["days"])
                    + "日 · "
                    + " / ".join(SOURCES[key] for key in row["sources"])
                ),
            }
            for row in reports
        ]
        return options, options[0]["value"] if options else None

    @app.callback(
        Output("news-body", "children"),
        Output("news-publish", "disabled"),
        Input("news-report", "value"),
    )
    def display(identifier: str | None) -> tuple[Any, bool]:
        if not identifier:
            return html.P(
                "当前范围尚无简报，点击上方按钮检索新闻与公告。", className="news-empty"
            ), True
        desk = NewsDesk(service)
        report = desk.archive.get(identifier)
        history = desk.archive.history(report["scope"], 100, report["profile"])
        eligible = (
            report["scope"] != "market"
            and report["complete_sources"]
            and report["metrics"]["relevant"] > 0
        )
        return _render(report, history), not eligible

    @app.callback(
        Output("news-factor-state", "children"),
        Input("news-publish", "n_clicks"),
        Input("news-report", "value"),
        Input("news-factor", "value"),
        prevent_initial_call=True,
    )
    def publish(_: int | None, identifier: str | None, metric: str) -> str:
        if ctx.triggered_id != "news-publish" or not identifier:
            return ""
        try:
            revision = NewsDesk(service).publish(identifier, metric)
            return f"已发布 {revision['factor_key']} · {revision['rows']} 条观测"
        except ValueError as error:
            return str(error)
