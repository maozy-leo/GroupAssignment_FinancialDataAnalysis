"""Local warehouse coverage, historical quote browsing and incremental synchronization."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dash import Dash, Input, Output, State, ctx, dcc, html
from dash.exceptions import PreventUpdate
import pandas as pd

from .. import views
from ..factor_library import ui as factors_ui

if TYPE_CHECKING:
    from ..service import ResearchService


def layout(service: ResearchService, query: dict[str, str]) -> list:
    """Render the local market database as the data center's primary data source.

    Args:
        service: Workspace owning market history, incremental partitions and factor registry.
        query: Optional trading date or price snapshot to inspect.

    Returns:
        Local data browser, factor library and reproducible research exports.
    """
    from ..equity_data.ui import section as capital_section

    latest = service.hub.day().get("date")
    job = service.jobs.latest("sync_market_day")
    snaps = service.snapshots()
    selected = query.get("snapshot")
    legacy = views.data_page(service, snaps, selected)
    return [
        html.Div(
            [
                html.Div(
                    [html.H1("数据中心"), html.P("本地沪深股票日线、交易日历、行业分类与因子。")]
                ),
                html.Button("同步最新交易日", id="hub-sync", className="btn"),
            ],
            className="heading page-toolbar",
        ),
        dcc.Store(id="hub-job", data=job["id"] if job else None),
        dcc.Store(
            id="hub-published-job", data=job["id"] if job and job["status"] == "completed" else None
        ),
        dcc.Interval(id="hub-tick", interval=30_000),
        html.Div(id="hub-sync-feedback", role="status"),
        html.Div(id="hub-summary"),
        views.card(
            "交易日明细",
            html.Div(
                [
                    views.field(
                        "交易日期",
                        dcc.Input(id="hub-date", type="date", value=query.get("date") or latest),
                    ),
                    views.field(
                        "股票代码或名称",
                        dcc.Input(id="hub-search", placeholder="按代码或简称筛选", debounce=True),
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
            ),
            dcc.Store(id="hub-page", data=1),
            dcc.Loading(html.Div(id="hub-rows"), delay_show=180),
        ),
        capital_section(service, query),
        factors_ui.layout(service),
        html.Details(
            [html.Summary("研究快照与版本"), *legacy],
            className="catalog",
            open=bool(query.get("snapshot")),
        ),
    ]


def register(app: Dash, service: ResearchService) -> None:
    """Bind local browse and one-click refresh actions for the data center.

    Args:
        app: Main Dash application.
        service: Active workspace with isolated history and daily partitions.
    """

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
                        feedback += f"。股本市值已归档 {capital['observed']:,}/{capital['expected']:,} 只。"
        states = {
            "downloading": "下载中",
            "supervised": "等待续传或审计",
            "awaiting_audit": "待审计",
            "verified": "审计通过",
            "paused": "已暂停",
        }
        history_state = states.get(history.get("state"), "尚未初始化")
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
            return feedback, [
                metrics,
                html.Small(
                    f"历史行业归档 · {industry['verified']} / {industry['required']} 期已核验"
                    f" · {industry['start']} 至 {industry['end']}"
                ),
            ]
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
        State("hub-page", "data"),
    )
    def navigate(
        _prev: int,
        _next: int,
        _day: str,
        _term: str,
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
    )
    def browse(
        day: str | None,
        search: str | None,
        page: int | None,
        _tick: int,
    ) -> tuple:
        if not day:
            return "本地尚无已发布行情。", True, True
        info = service.hub.day(day)
        if info.get("date") != day or not info.get("observed"):
            return "所选日期没有已保存的交易日行情。", True, True
        quotes = service.hub.bars(None, day, day)
        names = service.hub.symbols(day).set_index("symbol")["name"]
        quotes["name"] = quotes.symbol.map(names)
        term = (search or "").strip().upper()
        if term:
            quotes = quotes.loc[
                quotes.symbol.str.contains(term, regex=False)
                | quotes.name.fillna("").str.upper().str.contains(term, regex=False)
            ]
        count = len(quotes)
        pages = max(1, (count + 24) // 25)
        number = min(pages, max(1, int(page or 1)))
        rows = (
            quotes.sort_values("amount", ascending=False)
            .iloc[(number - 1) * 25 : number * 25]
            .copy()
        )
        if rows.empty:
            return "没有符合筛选条件的股票。", True, True
        rows["涨跌幅"] = ((rows.close / rows.preclose.where(rows.preclose > 0) - 1) * 100).map(
            lambda v: f"{v:.2f}%" if pd.notna(v) else "—"
        )
        rows["成交额（亿元）"] = (rows.amount / 1e8).round(3)
        body = [
            html.Tr(
                [
                    html.Td(
                        dcc.Link(
                            r["symbol"], href=f"/market?tab=stock&stock={r['symbol']}&date={day}"
                        )
                    ),
                    html.Td(r["name"]),
                    html.Td(f"{r['close']:.2f}"),
                    html.Td(r["涨跌幅"]),
                    html.Td(f"{r['成交额（亿元）']:.3f}"),
                    html.Td("交易" if r["tradable"] else "停牌"),
                ]
            )
            for r in rows.to_dict("records")
        ]
        return (
            [
                html.Small(
                    f"按成交额排序 · {count:,} 只 · 第 {number} / {pages} 页 · 当日覆盖 {info['observed']:,}/{info['expected']:,}"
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
                                            "收盘价",
                                            "涨跌幅",
                                            "成交额（亿元）",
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
