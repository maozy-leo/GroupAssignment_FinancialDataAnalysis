"""Run the local A-share dashboard with python -m data_center.app."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode

import duckdb
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.development.base_component import Component
from dash.exceptions import PreventUpdate

from .chat import chat_page, register_chat
from .heatmaps import register_maps
from .model_settings import model_settings
from .runtime import DATABASE, DataCenter, SyncInProgress
from .views import (
    PAGES,
    PERIODS,
    Selection,
    industry_page,
    market_page,
    page_url,
    picker,
    stock_page,
    window_start,
)


BRAND = "quant lab"


def layout(research_enabled: bool = True) -> html.Div:
    """Create the persistent shell shared across all pages.

    Args:
        research_enabled: Whether this database supports the research workspace.

    Returns:
        Application layout with controls outside the replaceable page.
    """
    return html.Div([
        dcc.Location(id="route", refresh="callback-nav"),
        dcc.Store(id="generation", data=0),
        dcc.Store(id="displayed"),
        dcc.Interval(id="sync-poll", interval=2000),
        html.Header(html.Div([
            html.Div([
                html.Img(src="/assets/quant.svg", className="mark", alt=""),
                html.Span(["quant ", html.B("lab")]),
            ], className="brand", title=BRAND),
            html.Nav(id="navigation", **{"aria-label": "页面导航"}),
            html.Div([
                model_settings() if research_enabled else None,
                html.Button(
                    "同步当日数据",
                    id="sync",
                    className="sync-button",
                    n_clicks=0,
                ),
            ], className="top-actions"),
        ], className="top-inner"), className="topbar"),
        html.Main([
            html.Div(id="sync-message", role="status"),
            dcc.Loading(
                html.Div(id="screen"),
                target_components={"screen": "children"},
                type="circle",
                delay_show=400,
                color="#19816d",
            ),
        ]),
    ])


def render(
    center: DataCenter,
    search: str | None,
) -> tuple[list[Component], list[Component], dict[str, str | None]]:
    """Resolve a URL against a single database session and assemble its page.

    Args:
        center: Local database and synchronization coordinator.
        search: Browser query string containing the page and filter choices.

    Returns:
        Page children, navigation links and displayed filter values.
    """
    params = dict(parse_qsl((search or "").lstrip("?")))
    view = params.get("view", "market")
    view = view if view in PAGES else "market"
    pinned = params.get("date")
    nav = [
        dcc.Link(label, href=page_url(key, pinned), className="active" if key == view else "")
        for key, label in PAGES.items()
    ]
    try:
        with center.reader() as reader:
            days = reader.sessions()
            if not days:
                return [html.P("数据库尚无交易日。", className="empty")], nav, {}
            day = pinned or days[0]
            if day not in days:
                return [html.P(f"{day} 没有入库行情。"), dcc.Link("返回最近交易日", href=page_url(view, None))], nav, {}

            if view == "research":
                if center.database != DATABASE.resolve():
                    return [html.P("智能研究仅支持项目 database 中的行情库。", className="empty")], nav, {}
                return chat_page(params, days[0]), nav, {}

            if view == "market":
                page = market_page(reader, day, pinned)
            else:
                period = params.get("period", "60")
                period = period if period in PERIODS else "60"
                selection = Selection(
                    day=day,
                    start=window_start(days, day, period),
                    period=period,
                    pinned=pinned,
                    item=params.get("item"),
                )
                if view == "industry":
                    page = industry_page(reader, selection)
                else:
                    page = stock_page(reader, selection, params)
    except (SyncInProgress, duckdb.Error, OSError) as error:
        return [html.P(str(error), className="empty", role="alert")], nav, {}

    heading = html.Div([
        html.Div([
            html.H1(PAGES[view]),
            html.P(f"沪深 A 股 · 日频行情　/　数据截至 {days[0]}"),
        ]),
        picker(
            "date",
            "交易日",
            days,
            day,
        ),
    ], className="heading")
    page.filters.update(date=day, latest=days[0])
    return [heading, *page.content], nav, page.filters


def create_app(database: Path = DATABASE) -> Dash:
    """Construct an independently runnable Dash app bound to the project database.

    Args:
        database: Path to the existing DuckDB containing prices and fundamentals.

    Returns:
        Configured local application.
    """
    center = DataCenter(database)
    app = Dash(
        __name__,
        title=BRAND,
        update_title=None,
        suppress_callback_exceptions=True,
    )
    app.index_string = app.index_string.replace(
        "{%favicon%}",
        '<link rel="icon" type="image/svg+xml" href="/assets/quant.svg">',
    )
    research_enabled = center.database == DATABASE.resolve()
    app.layout = layout(research_enabled)
    register_maps(app, center)
    # Research always reads the project database. A separate market dashboard
    # must not expose its research callbacks or conversation artifacts.
    if research_enabled:
        register_chat(app, center)

    @app.callback(
        Output("screen", "children"),
        Output("navigation", "children"),
        Output("displayed", "data"),
        Input("route", "search"),
        Input("generation", "data"),
    )
    def show_page(search: str | None, _generation: int) -> tuple:
        return render(center, search)

    @app.callback(
        Output("route", "search"),
        Input({"type": "filter", "key": ALL}, "value"),
        State({"type": "filter", "key": ALL}, "id"),
        State("displayed", "data"),
        State("route", "search"),
        prevent_initial_call=True,
    )
    def set_filter(
        values: list[str | None],
        ids: list[dict[str, str]],
        displayed: dict[str, str | None] | None,
        search: str | None,
    ) -> str:
        """Translate a user edit into a navigable URL; ignore newly mounted controls.

        Args:
            values: Current selector values aligned with ids.
            ids: Selector IDs including their URL parameter keys.
            displayed: Canonical values from the most recently rendered page.
            search: Current URL query.

        Returns:
            Updated query string.
        """
        if not displayed:
            raise PreventUpdate
        params = dict(parse_qsl((search or "").lstrip("?")))
        for control, value in zip(ids, values):
            key = control["key"]
            if value is None or displayed.get(key) == value:
                continue
            params[key] = value
            if key == "date" and value == displayed["latest"]:
                params.pop("date")
            if displayed.get("item"):
                params.setdefault("item", displayed["item"])
            return "?" + urlencode(params)
        raise PreventUpdate

    @app.callback(
        Output("sync", "disabled"),
        Output("sync", "children"),
        Output("sync-message", "children"),
        Output("generation", "data"),
        Input("sync", "n_clicks"),
        Input("sync-poll", "n_intervals"),
        State("generation", "data"),
    )
    def sync_status(_clicks: int, _ticks: int, generation: int) -> tuple:
        """Start a requested sync or poll its state for the browser.

        Args:
            _clicks: Cumulative button click count.
            _ticks: Polling interval count.
            generation: Last completed job already rendered in this browser.

        Returns:
            Button disabled state and label, status message, and optional refresh generation.
        """
        if ctx.triggered_id == "sync" and _clicks:
            center.start_sync()
        status = center.status
        return (
            status.running,
            "同步中…" if status.running else "同步当日数据",
            status.message,
            status.generation if status.generation != generation else no_update,
        )

    @app.callback(
        Output("route", "search", allow_duplicate=True),
        Input("map-symbol", "clickData", allow_optional=True),
        State("map-day", "data", allow_optional=True),
        prevent_initial_call=True,
    )
    def open_stock(click: dict[str, Any] | None, day: str) -> str:
        """Open the clicked stock at the exact trading date represented by its cell.

        Args:
            click: Plotly treemap click event, if a cell was selected.
            day: ISO date of the stock map.

        Returns:
            Query string targeting the dated stock page.
        """
        points = (click or {}).get("points") or []
        symbol = points[0].get("id") if points else None
        if not symbol or not re.fullmatch(r"\d{6}\.(SH|SZ)", symbol):
            raise PreventUpdate
        return page_url("stock", day, symbol)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--port", type=int, default=8050)
    options = parser.parse_args()
    create_app(options.database).run(host="127.0.0.1", port=options.port, debug=False)
