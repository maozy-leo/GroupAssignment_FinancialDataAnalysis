"""Market overview, security chart, industry history and independent daily-brief screens."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlencode

from dash import Dash, Input, Output, State, dcc, html
from dash.exceptions import PreventUpdate
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .. import views
from ..agent import AgentError
from ..visuals import finish
from .analytics import BREADTH_BINS, INDUSTRY_METHOD, MarketReader
from .brief import MarketBriefAgent


UP, DOWN, FLAT = "#b84f43", "#21755c", "#87918a"
TAB_NAMES = {
    "overview": "市场概览",
    "stock": "个股行情",
    "industry": "行业行情",
    "brief": "收盘简报",
}


def _notice(message: str) -> html.P:
    return html.P(message, className="muted", role="status")


def _money(value: float) -> str:
    return f"{value / 1e8:,.2f} 亿"


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:+.2%}"


def _detail_link(
    label: str,
    day: str,
    key: str,
    selected: str,
) -> dcc.Link:
    target = urlencode({"date": day, "tab": key, key: selected})
    return dcc.Link(label, href=f"/market?{target}")


def _rank(
    title: str,
    rows: list[dict],
    day: str,
    *,
    industry: bool = False,
) -> html.Div:
    if not rows:
        return views.card(title, _notice("该交易日在此分组暂无可用记录。"))
    body = []
    for row in rows[:8]:
        key = "industry" if industry else "stock"
        value = row["industry"] if industry else row["symbol"]
        label = value if industry else (row.get("name") or value)
        body.append(
            html.Tr(
                [
                    html.Td(
                        _detail_link(
                            label,
                            day,
                            key,
                            value,
                        )
                    ),
                    html.Td(f"{row['observed']} 只" if industry else value),
                    html.Td(
                        _percent(row["change"]),
                        style={
                            "color": UP
                            if (row["change"] or 0) > 0
                            else DOWN
                            if (row["change"] or 0) < 0
                            else FLAT
                        },
                    ),
                    html.Td(_money(row["amount"])),
                ]
            )
        )
    headings = [
        "行业" if industry else "股票",
        "已覆盖" if industry else "代码",
        "涨跌幅",
        "成交额",
    ]
    return views.card(
        title,
        html.Div(
            html.Table(
                [
                    html.Thead(html.Tr([html.Th(value) for value in headings])),
                    html.Tbody(body),
                ]
            ),
            className="scroll-table",
        ),
    )


def _overview(report: dict) -> html.Div:
    histogram = report["breadth_histogram"]
    bars = go.Figure(
        go.Bar(
            x=list(BREADTH_BINS),
            y=[histogram[band] for band in BREADTH_BINS],
            marker_color=[DOWN, DOWN, DOWN, FLAT, UP, UP, UP],
            hovertemplate="%{x} · %{y:,} 只<extra></extra>",
        )
    )
    bars.update_yaxes(title_text="股票数")
    buckets = report["amount_distribution"]
    amounts = go.Figure(
        go.Bar(
            x=[row["band"] for row in buckets],
            y=[row["amount"] / 1e8 for row in buckets],
            customdata=[row["count"] for row in buckets],
            marker_color="#577b90",
            hovertemplate="%{x} · %{customdata:,} 只<br>成交额 %{y:,.2f} 亿元<extra></extra>",
        )
    )
    amounts.update_yaxes(title_text="成交额（亿元）")
    day = report["date"]
    industries = report["industries"]
    return html.Div(
        [
            views.metrics(
                [
                    (
                        "上涨 / 下跌 / 平盘",
                        f"{report['advancing']:,} / {report['declining']:,} / {report['flat']:,}",
                    ),
                    (
                        "上涨占比",
                        f"{report['advance_ratio']:.1%}"
                        if report["advance_ratio"] is not None
                        else "—",
                    ),
                    ("涨跌幅中位数", _percent(report["median_return"])),
                    ("成交总额", _money(report["amount"])),
                ]
            ),
            html.Div(
                [
                    views.card(
                        "个股涨跌幅分布",
                        views.graph(finish(bars)),
                        _notice("统计正常交易且有有效前收的股票。"),
                    ),
                    views.card(
                        "成交额分布",
                        views.graph(finish(amounts)),
                        _notice("横轴按个股当日成交额分组，悬停可看股票数。"),
                    ),
                ],
                className="grid-even",
            ),
            html.Div(
                [
                    _rank("个股领涨", report["gainers"], day),
                    _rank("个股领跌", report["losers"], day),
                ],
                className="grid-even",
            ),
            html.Div(
                [
                    _rank(
                        "行业涨幅前列",
                        [r for r in industries if r["change"] > 0],
                        day,
                        industry=True,
                    ),
                    _rank(
                        "行业跌幅前列",
                        [r for r in reversed(industries) if r["change"] < 0],
                        day,
                        industry=True,
                    ),
                ],
                className="grid-even",
            ),
            _notice(
                f"行业按当时已知分类等权计算，停牌计零。{report['classified']:,} 只股票有行业标签，分类记录最近日期为 {report['classification_date'] or '暂无'}。"
            ),
        ]
    )


def _chart(rows: list[dict], *, industry: bool) -> go.Figure:
    frame = pd.DataFrame(rows)
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.72, 0.28],
    )
    if industry:
        figure.add_trace(
            go.Scatter(
                x=frame.date.tolist(),
                y=frame["index"].tolist(),
                mode="lines+markers",
                name="等权收盘指数",
                connectgaps=False,
                marker={"size": 4},
                line={"color": "#196f61", "width": 2.2},
                customdata=frame[["observed", "members", "snapshot"]].values.tolist(),
                hovertemplate="%{x}<br>指数 %{y:.3f}<br>有行情 %{customdata[0]} / 分类成分 %{customdata[1]}<br>分类快照 %{customdata[2]}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        colors = ["#789a90"] * len(frame)
    else:
        figure.add_trace(
            go.Candlestick(
                x=frame.date.tolist(),
                open=frame.open.tolist(),
                high=frame.high.tolist(),
                low=frame.low.tolist(),
                close=frame.close.tolist(),
                name="未复权 OHLC",
                increasing_line_color=UP,
                decreasing_line_color=DOWN,
            ),
            row=1,
            col=1,
        )
        colors = [
            UP if c > o else DOWN if c < o else FLAT
            for c, o in zip(frame.close, frame.open, strict=True)
        ]
    figure.add_trace(
        go.Bar(
            x=frame.date.tolist(),
            y=frame.volume.div(10000).tolist(),
            marker_color=colors,
            customdata=frame.amount.div(1e8).tolist(),
            name="成交量（万股）",
            hovertemplate="%{x}<br>%{y:,.1f} 万股<br>成交额 %{customdata:,.2f} 亿元<extra></extra>",
        ),
        row=2,
        col=1,
    )
    figure = finish(figure, 490)
    figure.update_xaxes(type="category", nticks=9, rangeslider_visible=False)
    figure.update_yaxes(title_text="等权指数" if industry else "价格（元）", row=1, col=1)
    figure.update_yaxes(title_text="万股", row=2, col=1)
    return figure


def layout(service: Any, query: dict | None = None) -> html.Div:
    """Build the market screen with independent deep links by date, stock and industry.

    Args:
        service: Research workspace containing the local daily archive.
        query: Parsed date, tab and optional selected stock or industry.

    Returns:
        Dash page layout. Charts and evidence load for the selected session.
    """
    query = query or {}
    try:
        current = MarketReader(service.directory).hub.day().get("date")
    except (ValueError, FileNotFoundError):
        current = None
    day = query.get("date") or (str(current)[:10] if current else None)
    return html.Div(
        [
            html.Link(rel="stylesheet", href="/api/v1/market/assets/market.css"),
            html.Div(
                [
                    html.Div(
                        [html.H1("市场行情"), html.P("沪深普通 A 股 · 收盘日线", className="muted")]
                    ),
                    views.field(
                        "交易日期",
                        dcc.DatePickerSingle(
                            id="mv-date",
                            date=day,
                            max_date_allowed=str(current)[:10] if current else None,
                            display_format="YYYY-MM-DD",
                            clearable=False,
                        ),
                    ),
                ],
                className="market-masthead",
            ),
            dcc.Tabs(
                id="mv-tab",
                mobile_breakpoint=0,
                value=query.get("tab") if query.get("tab") in TAB_NAMES else "overview",
                children=[
                    dcc.Tab(
                        label=label,
                        value=key,
                        className="market-tab",
                        selected_className="market-tab-active",
                    )
                    for key, label in TAB_NAMES.items()
                ],
            ),
            dcc.Store(
                id="mv-link", data={k: query[k] for k in ("stock", "industry") if k in query}
            ),
            dcc.Store(id="mv-report"),
            dcc.Loading(html.Div(id="mv-body"), delay_show=160),
        ],
        className="market-screen",
    )


def _series_controls(report: dict, links: dict, key: str) -> html.Div:
    sector = key == "industry"
    if sector:
        choices = [
            {"label": row["industry"], "value": row["industry"]} for row in report["industries"]
        ]
    else:
        choices = [
            {"label": f"{row.get('name') or ''}  {row['symbol']}", "value": row["symbol"]}
            for row in report["most_active"]
        ]
    selected = links.get(key) or (choices[0]["value"] if choices else None)
    if selected and selected not in {opt["value"] for opt in choices}:
        choices.append({"label": selected, "value": selected})
    if not choices and sector:
        return _notice("该日没有已核验的行业分类；可选择有行业分类的交易日。")
    return html.Div(
        [
            html.Div(
                [
                    views.field(
                        "行业" if sector else "股票代码或名称",
                        dcc.Dropdown(
                            id=f"mv-{key}",
                            options=choices,
                            value=selected,
                            clearable=False,
                        ),
                    ),
                    views.field(
                        "观察窗口",
                        dcc.RadioItems(
                            id=f"mv-{key}-window",
                            options=[{"label": f"{n} 日", "value": n} for n in (20, 60, 120, 250)],
                            value=60,
                            inline=True,
                        ),
                    ),
                ],
                className="grid-even",
            ),
            dcc.Loading(html.Div(id=f"mv-{key}-chart"), delay_show=160),
        ]
    )


def _brief_article(result: dict) -> html.Article:
    """Render each editorial sentence with local anchors to the exact observations it cites."""
    sentences = []
    for sentence in result.get("summary", []):
        links = [
            html.A(f"[{key}]", href=f"#mv-evidence-{key}", title=f"查看 {key} 的当日证据")
            for key in sentence["evidence_ids"]
        ]
        sentences.append(html.Span([sentence["text"], html.Sup(links), " "]))
    return html.Article(
        [
            html.H2(result["headline"]),
            html.P(result["coverage"]),
            html.P(sentences) if sentences else _notice("本次显示已核验的当日事实。"),
            html.H4("当日证据"),
            html.Ul(
                [
                    html.Li(
                        [
                            html.Code(item["id"] + " "),
                            html.Strong(item["headline"] + "　"),
                            item["text"],
                        ],
                        id=f"mv-evidence-{item['id']}",
                    )
                    for item in result["observations"]
                ]
            ),
            html.Small(
                f"{result['model']} · {result['date']} · {result['source']} · {result['revision']} · 证据版本 {result['evidence_sha256'][:12]}"
            ),
        ]
    )


def register_callbacks(app: Dash, service: Any) -> None:
    """Bind the market page to its local research workspace and its separate close editor."""

    @app.callback(Output("mv-report", "data"), Input("mv-date", "date"))
    def date_report(day: str | None) -> dict:
        try:
            return MarketReader(service.directory).overview(day)
        except (ValueError, FileNotFoundError) as error:
            return {"error": str(error)}

    @app.callback(
        Output("mv-body", "children"),
        Input("mv-report", "data"),
        Input("mv-tab", "value"),
        State("mv-link", "data"),
    )
    def section(report: dict | None, tab: str, links: dict | None) -> Any:
        if not report or report.get("error"):
            return _notice((report or {}).get("error", "正在读取本地行情。"))
        expected = report["expected"]
        scope = (
            f"{report['observed']:,} / {expected:,} 只"
            if expected is not None
            else f"{report['observed']:,} 只，应有数量待核验"
        )
        note = _notice(
            f"{report['date']} · {'完整横截面' if report['complete'] else '部分覆盖'} · {scope} · 来源 {report['source']}"
        )
        if tab in {"stock", "industry"}:
            body = _series_controls(report, links or {}, tab)
        elif tab == "brief":
            saved = MarketBriefAgent(service.directory).cached(report)
            body = views.card(
                "收盘简报",
                _notice("DeepSeek 根据当天实测行情撰写市场观察。点击句末引用可查看对应数据。"),
                html.Button("生成当日简报", id="mv-generate", className="btn"),
                dcc.Loading(html.Div(_brief_article(saved) if saved else None, id="mv-brief-text")),
            )
        else:
            body = _overview(report)
        return html.Div([note, body])

    @app.callback(
        Output("mv-stock", "options"),
        Input("mv-stock", "search_value"),
        State("mv-stock", "value"),
        State("mv-date", "date"),
        prevent_initial_call=True,
    )
    def stock_options(needle: str | None, selected: str, day: str) -> list:
        if not needle or not day:
            raise PreventUpdate
        names = MarketReader(service.directory).hub.symbols(day).fillna("")
        match = names.symbol.str.contains(
            needle, case=False, regex=False
        ) | names.name.str.contains(needle, case=False, regex=False)
        candidates = pd.concat(
            [names.loc[names.symbol.eq(selected)], names.loc[match].head(60)]
        ).drop_duplicates("symbol")
        return [
            {"label": f"{r.name}  {r.symbol}", "value": r.symbol} for r in candidates.itertuples()
        ]

    @app.callback(
        Output("mv-stock-chart", "children"),
        Input("mv-stock", "value"),
        Input("mv-stock-window", "value"),
        State("mv-date", "date"),
    )
    def stock_chart(symbol: str, window: int, day: str) -> Any:
        if not symbol:
            return _notice("输入股票代码或名称查看行情。")
        try:
            data = MarketReader(service.directory).stock(symbol, day, window)
        except ValueError as error:
            return _notice(str(error))
        row = data["rows"][-1]
        return views.card(
            f"{symbol} · 未复权日线",
            views.metrics(
                [
                    ("收盘", f"{row['close']:.2f} 元"),
                    ("日涨跌幅", _percent(row["change"])),
                    ("成交额", _money(row["amount"])),
                    ("交易状态", "交易" if row["tradable"] else "停牌"),
                ]
            ),
            views.graph(_chart(data["rows"], industry=False)),
            _notice(
                f"窗口 {data['requested_sessions']} 个市场交易日，实际有行情 {len(data['rows'])} 日；涨跌按交易所当日前收计算。"
            ),
        )

    @app.callback(
        Output("mv-industry-chart", "children"),
        Input("mv-industry", "value"),
        Input("mv-industry-window", "value"),
        State("mv-date", "date"),
    )
    def sector_chart(name: str, window: int, day: str) -> Any:
        if not name:
            return _notice("请选择行业。")
        try:
            data = MarketReader(service.directory).industry(name, day, window)
        except ValueError as error:
            return _notice(str(error))
        valid = [r for r in data["rows"] if r["index"] is not None]
        if not valid:
            return _notice("该行业在指定区间内没有分类与行情同时可用的观测。")
        row = valid[-1]
        return views.card(
            f"{name} · 等权日线",
            views.graph(_chart(data["rows"], industry=True)),
            _notice(
                f"有效日 {len(valid)} / {len(data['rows'])}，最早有效日 {valid[0]['date']}。最近有效日 {row['date']} 匹配 {row['observed']} / {row['members']} 只分类成分，分类快照 {row['snapshot']}，供应商最近分类日期 {row['classification_date']}。"
            ),
            _notice(INDUSTRY_METHOD),
        )

    @app.callback(
        Output("mv-brief-text", "children"),
        Input("mv-generate", "n_clicks"),
        State("mv-date", "date"),
        prevent_initial_call=True,
    )
    def generate(clicks: int, day: str) -> Any:
        if not clicks:
            raise PreventUpdate
        try:
            report = MarketReader(service.directory).overview(day)
            result = MarketBriefAgent(service.directory).generate(report)
        except (ValueError, AgentError) as error:
            return _notice(str(error))
        return _brief_article(result)
