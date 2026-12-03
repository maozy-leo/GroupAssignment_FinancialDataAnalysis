"""Local warehouse coverage, historical quote browsing and incremental synchronization."""

from __future__ import annotations

from datetime import date, timedelta
from typing import TYPE_CHECKING

from dash import Dash, Input, Output, State, ctx, dcc, html
from dash.exceptions import PreventUpdate
import pandas as pd

from .. import views
from ..factor_library import ui as factors_ui
from .stock_selection import stock_option
from ..equity_data.store import EquityStore
from ..equity_data.query import CapitalResearch
from .observation_charts import observation_chart

if TYPE_CHECKING:
    from ..service import ResearchService


CAPITAL = {"total_shares": "总股本（股）", "circulating_a_shares": "流通 A 股（股）",
           "total_market_cap": "总市值（元）", "circulating_a_market_cap": "流通 A 股市值（元）"}

MEASURES = {
    **CAPITAL,
    "open": "开盘价（元）",
    "high": "最高价（元）",
    "low": "最低价（元）",
    "close": "收盘价（元）",
    "volume": "成交量（股）",
    "amount": "成交额（元）",
}


def layout(service: ResearchService, query: dict[str, str]) -> list:
    """Render the local market database as the data center's primary data source.

    Args:
        service: Workspace owning market history, incremental partitions and factor registry.
        query: Optional trading date or price snapshot to inspect.

    Returns:
        Local data browser, factor library and reproducible research exports.
    """

    latest = service.hub.day().get("date")
    job = service.jobs.latest("sync_market_day")
    tabs = {"quotes": "股票数据", "factors": "因子库"}
    tab = query.get("tab", "quotes")
    tab = tab if tab in tabs else "quotes"
    header = [
        html.Div(
            [
                html.H1("数据中心"),
                html.Div(
                    [
                        html.Button("同步最新交易日", id="hub-sync", className="btn"),
                    ],
                    className="pager-controls",
                ),
            ],
            className="heading page-toolbar",
        ),
        dcc.Store(id="hub-job", data=job["id"] if job else None),
        dcc.Interval(id="hub-tick", interval=30_000),
        html.Div(id="hub-sync-feedback", role="status"),
        html.Div(id="hub-summary"),
        html.Nav(
            [
                dcc.Link(label, href=f"/data?tab={key}", className="active" if key == tab else "")
                for key, label in tabs.items()
            ],
            className="data-tabs",
        ),
    ]
    if tab == "factors":
        return [*header, factors_ui.layout(service)]
    day = query.get("date") or latest
    return [
        *header,
        dcc.Store(
            id="hub-published-job", data=job["id"] if job and job["status"] == "completed" else None
        ),
        views.card(
            "日行情",
            dcc.RadioItems(
                id="hub-mode",
                options={"cross": "单日截面", "series": "个股时序"},
                value="series" if query.get("symbol") else "cross",
                inline=True,
            ),
            html.Div(
                [
                    views.field(
                        "交易日期",
                        dcc.Input(id="hub-date", type="date", value=day),
                    ),
                    views.field(
                        "指标",
                        dcc.Dropdown(
                            id="hub-measure",
                            options=MEASURES,
                            value="total_market_cap" if query.get("symbol") else "close",
                            clearable=False,
                        ),
                    ),
                ],
                className="parameter-grid",
            ),
            html.Div(
                [
                    views.field(
                        "起始日期",
                        dcc.Input(
                            id="hub-from",
                            type="date",
                            value=(date.fromisoformat(day) - timedelta(days=90)).isoformat()
                            if day
                            else None,
                        ),
                    ),
                    views.field(
                        "股票代码",
                        dcc.Dropdown(
                            id="hub-symbol", multi=True, value=[query.get("symbol") or "000001.SZ"],
                            options=[stock_option(r["symbol"], r["name"]) for r in service.universe()],
                        ),
                    ),
                ],
                id="hub-series-fields",
                className="parameter-grid",
                style={"display": "none"},
            ),
            dcc.Loading(html.Div(id="hub-chart"), delay_show=180),
            html.Div(
                [
                    views.field(
                        "截面筛选",
                        dcc.Input(id="hub-search", placeholder="代码或名称", debounce=True),
                    ),
                    html.Div(
                        [
                            html.Button("上一页", id="hub-prev", className="btn secondary"),
                            html.Button("下一页", id="hub-next", className="btn secondary"),
                        ],
                        className="pager-controls",
                    ),
                ],
                className="parameter-grid",
                id="hub-cross-fields",
            ),
            dcc.Store(id="hub-page", data=1),
            dcc.Loading(html.Div(id="hub-rows"), delay_show=180),
        ),
    ]


def _matching_quotes(
    service: ResearchService,
    quotes: pd.DataFrame,
    day: str,
    search: str | None,
) -> pd.DataFrame:
    """Attach dated stock names and filter the cross section by literal code or name."""
    names = service.hub.symbols(day).set_index("symbol")["name"]
    quotes = quotes.assign(name=quotes.symbol.map(names))
    term = (search or "").strip().upper()
    if not term:
        return quotes
    matches = [
        term.casefold() in stock_option(row.symbol, row.name or "")["search"].casefold()
        for row in quotes.fillna({"name": ""}).itertuples()
    ]
    return quotes.loc[matches]


def register(app: Dash, service: ResearchService) -> None:
    """Bind local browse and one-click refresh actions for the data center.

    Args:
        app: Main Dash application.
        service: Active workspace with isolated history and daily partitions.
    """

    @app.callback(
        Output("hub-chart", "children"),
        Output("hub-series-fields", "style"),
        Output("hub-cross-fields", "style"),
        Input("hub-mode", "value"),
        Input("hub-measure", "value"),
        Input("hub-date", "value"),
        Input("hub-from", "value"),
        Input("hub-symbol", "value"),
        Input("hub-search", "value"),
        Input("hub-tick", "n_intervals"),
    )
    def chart(
        mode: str,
        field: str,
        day: str | None,
        start: str | None,
        symbol: list[str] | None,
        search: str | None,
        _tick: int,
    ) -> tuple:
        cross = mode == "cross"
        hidden = {"display": "none"}
        styles = (hidden, {}) if cross else ({}, hidden)
        if not day or field not in MEASURES:
            return "请选择日期和指标。", *styles
        if not cross and (not symbol or not start or start > day):
            return "请输入股票代码并检查起止日期。", *styles
        try:
            symbols = None if cross else symbol
            if field in CAPITAL:
                quotes = CapitalResearch(EquityStore(service.directory)).observations(day if cross else start, day, symbols)
            else:
                quotes = service.hub.bars(symbols, day if cross else start, day)
            if cross and search:
                quotes = _matching_quotes(
                    service,
                    quotes,
                    day,
                    search,
                )
            chart_body = observation_chart(
                quotes,
                field,
                MEASURES[field],
                cross_section=cross,
            )
            if not cross and not quotes.empty:
                chart_body = [
                    chart_body,
                    views.table(quotes[["date", "symbol", field]].tail(25), 25),
                ]
            return chart_body, *styles
        except ValueError as error:
            return str(error), *styles

    @app.callback(
        Output("hub-job", "data"), Input("hub-sync", "n_clicks"), prevent_initial_call=True
    )
    def start(clicks: int) -> str:
        if not clicks:
            raise PreventUpdate
        return service.jobs.submit("sync_market_day", {})["id"]

    @app.callback(
        Output("hub-sync-feedback", "children"),
        Output("hub-summary", "children"),
        Input("hub-tick", "n_intervals"),
        Input("hub-job", "data"),
    )
    def progress(_tick: int, identifier: str | None) -> tuple:
        hub = service.hub.status()
        latest, history = hub["latest"], hub["warehouse"]
        feedback = ""
        if identifier:
            job = service.jobs.get(identifier)
            if job["status"] == "running":
                feedback = "已提交同步，正在核对交易日及供应商发布状态。"
            elif job["status"] == "failed":
                feedback = job["error"]
            else:
                result = job["result"]
                state = {
                    "already_published": "本地已有完整截面",
                    "published": "已同步",
                    "no_new_session": "暂无更新的交易日",
                    "awaiting_publication": "供应商尚未发布完整截面",
                }.get(result.get("sync_state"), "同步已结束")
                feedback = f"{result.get('waiting_for') or result.get('date') or ''}　{state}"
                capital = result.get("equity_capital")
                if capital:
                    if capital["state"] == "failed":
                        feedback += f"。股本市值同步失败，可重试。{capital.get('error', '')}"
                    elif capital["state"] == "unpublished":
                        feedback += "。股本市值来源尚未发布该日数据。"
                    else:
                        feedback += (
                            f"。股本市值已归档 {capital['observed']:,}/{capital['expected']:,} 只。"
                        )
        states = {
            "downloading": "下载中",
            "supervised": "等待续传或审计",
            "awaiting_audit": "待审计",
            "verified": "审计通过",
            "paused": "已暂停",
        }
        state = history.get("state")
        history_state = states.get(state, "尚未初始化")
        if history.get("failed"):
            history_state += f" · {history['failed']} 只待重试"
        metrics = views.metrics(
            [
                ("最近行情", hub["latest_date"] or "—"),
                ("当日覆盖", f"{latest['observed']:,} / {latest['expected']:,}"),
                ("完整历史股票", f"{history.get('complete', 0):,} / {history.get('total', 0):,}"),
                ("历史日线", f"{history.get('bars', 0):,}"),
                ("历史回填状态", history_state),
                ("行业分类有效日", hub.get("sector_effective_date") or "—"),
            ]
        )

        industry = hub.get("sector_history") or {}
        if industry.get("required"):
            return (
                feedback,
                [
                    metrics,
                    html.Small(
                        f"历史行业归档 · {industry['verified']} / {industry['required']} 期已核验"
                        f" · {industry['start']} 至 {industry['end']}"
                    ),
                ],
            )
        return feedback, metrics

    @app.callback(
        Output("hub-date", "value"),
        Output("hub-published-job", "data"),
        Input("hub-tick", "n_intervals"),
        Input("hub-job", "data"),
        State("hub-published-job", "data"),
    )
    def newly_published(_tick: int, identifier: str | None, already_shown: str | None) -> tuple:
        if not identifier or identifier == already_shown:
            raise PreventUpdate
        job = service.jobs.get(identifier)
        if job["status"] != "completed" or not job["result"].get("date"):
            raise PreventUpdate
        return job["result"]["date"], identifier

    @app.callback(
        Output("hub-page", "data"),
        Input("hub-prev", "n_clicks"),
        Input("hub-next", "n_clicks"),
        Input("hub-date", "value"),
        Input("hub-search", "value"),
        Input("hub-measure", "value"),
        State("hub-page", "data"),
    )
    def navigate(
        _prev: int,
        _next: int,
        _day: str,
        _term: str,
        _measure: str,
        page: int,
    ) -> int:
        if ctx.triggered_id == "hub-next":
            return (page or 1) + 1
        if ctx.triggered_id == "hub-prev":
            return max(1, (page or 1) - 1)
        return 1

    @app.callback(
        Output("hub-rows", "children"),
        Output("hub-prev", "disabled"),
        Output("hub-next", "disabled"),
        Input("hub-date", "value"),
        Input("hub-search", "value"),
        Input("hub-page", "data"),
        Input("hub-tick", "n_intervals"),
        Input("hub-mode", "value"),
        Input("hub-measure", "value"),
    )
    def browse(
        day: str | None,
        search: str | None,
        page: int | None,
        _tick: int,
        mode: str,
        measure: str,
    ) -> tuple:
        if mode == "series" or measure not in MEASURES:
            return None, True, True
        if not day:
            return "本地尚无已发布行情。", True, True
        info = service.hub.day(day)
        if info.get("date") != day or not info.get("observed"):
            return "所选日期没有已保存的交易日行情。", True, True
        quotes = service.hub.bars(None, day, day)
        if measure in CAPITAL:
            capital = CapitalResearch(EquityStore(service.directory)).observations(day, day, None)
            quotes = quotes.merge(capital[["symbol", measure]], on="symbol", how="left",
                                  validate="one_to_one")
        quotes = _matching_quotes(
            service,
            quotes,
            day,
            search,
        )
        count = len(quotes)
        pages = max(1, (count + 24) // 25)
        number = min(pages, max(1, int(page or 1)))
        rows = (
            quotes.sort_values([measure, "symbol"], ascending=[False, True])
            .iloc[(number - 1) * 25 : number * 25]
            .copy()
        )
        if rows.empty:
            return "没有符合筛选条件的股票。", True, True
        rows["涨跌幅"] = ((rows.close / rows.preclose.where(rows.preclose > 0) - 1) * 100).map(
            lambda v: f"{v:.2f}%" if pd.notna(v) else "—"
        )
        decimals = 0 if measure == "volume" else 2
        body = [
            html.Tr(
                [
                    html.Td(
                        dcc.Link(
                            r["symbol"], href=f"/market?tab=stock&stock={r['symbol']}&date={day}"
                        )
                    ),
                    html.Td(r["name"]),
                    html.Td(f"{r[measure]:,.{decimals}f}" if pd.notna(r[measure]) else "—"),
                    html.Td(r["涨跌幅"]),
                    html.Td("交易" if r["tradable"] else "停牌"),
                ]
            )
            for r in rows.to_dict("records")
        ]
        return (
            [
                html.Small(
                    f"{count:,} 只 · 第 {number} / {pages} 页 · 按{MEASURES[measure]}降序"
                ),
                html.Div(
                    html.Table(
                        [
                            html.Thead(
                                html.Tr(
                                    [
                                        html.Th(t)
                                        for t in [
                                            "代码",
                                            "名称",
                                            MEASURES[measure],
                                            "涨跌幅",
                                            "状态",
                                        ]
                                    ]
                                )
                            ),
                            html.Tbody(body),
                        ]
                    ),
                    className="scroll-table",
                ),
            ],
            number == 1,
            number == pages,
        )
