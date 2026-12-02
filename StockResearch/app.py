"""Multi-page Dash application sharing the same data, research plans and persisted runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs

from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from .interface import studio, views, visuals

if TYPE_CHECKING:
    from .service import ResearchService


def _layout() -> html.Div:
    """Build the shared navigation; pages select a single session or result by URL."""
    return html.Div(
        [
            dcc.Location(id="url", refresh="callback-nav"),
            dcc.Store(id="refresh-token", data=0),
            dcc.Download(id="export"),
            html.Header(
                [
                    dcc.Link([html.I("Q"), html.Span("Quant Lab")], href="/", className="wordmark"),
                    html.Nav(
                        [
                            dcc.Link(name, href=path, id=f"nav-{key}")
                            for key, name, path in [
                                ("studio", "研究工作台", "/"),
                                ("market", "市场行情", "/market"),
                                ("news", "舆情中心", "/news"),
                                ("data", "数据中心", "/data"),
                                ("skills", "技能库", "/skills"),
                                ("backtest", "因子回测", "/backtest"),
                                ("history", "研究历史", "/history"),
                            ]
                        ],
                        className="topnav",
                    ),
                    html.Div(
                        [html.Span(className="market-dot"), "A 股研究终端"], className="exchange"
                    ),
                ],
                className="app-header",
            ),
            html.Main(
                [
                    html.Div(id="message", role="status", className="notice"),
                    dcc.Loading(html.Div(id="page"), delay_show=200),
                ],
                className="page",
            ),
        ]
    )


def create_app(service: ResearchService | None = None) -> Dash:
    """Create the Quant Lab application using a shared research service.

    Args:
        service: Workspace containing persistent conversations, vintages and experiments.

    Returns:
        Local Dash interface and versioned API on the same server.
    """
    if service is None:
        from .service import ResearchService

        service = ResearchService()
    from .http_api import register_api

    app = Dash(
        __name__,
        assets_folder=str(Path(__file__).parent / "assets"),
        suppress_callback_exceptions=True,
        title="Quant Lab · 股票研究",
        update_title="Quant Lab · 处理中",
    )
    from . import market_view
    from .backtesting import ui as backtesting
    from .factor_library import ui as factor_library
    from .interface import data as data_center
    from .equity_data import ui as capital_ui
    from .newsroom import api as news_api, ui as news_ui
    from .interface import data_api
    from .skills import ui as skill_views

    register_api(app.server, service)
    data_api.register_api(app.server, service)
    market_view.register_api(app.server, service)
    market_view.register_callbacks(app, service)
    factor_library.register(app, service)
    backtesting.register(app, service)
    data_center.register(app, service)
    capital_ui.register(app, service)
    news_api.register_api(app.server, service)
    news_ui.register_callbacks(app, service)
    app.layout = _layout

    @app.callback(
        Output("page", "children"),
        Output("nav-studio", "className"),
        Output("nav-market", "className"),
        Output("nav-news", "className"),
        Output("nav-data", "className"),
        Output("nav-skills", "className"),
        Output("nav-backtest", "className"),
        Output("nav-history", "className"),
        Input("url", "pathname"),
        Input("url", "search"),
        Input("refresh-token", "data"),
    )
    def route(path: str, search: str, revision: int) -> tuple:
        """Resolve bookmarkable session, market and experiment URLs."""
        path = path or "/"
        q = {k: v[0] for k, v in parse_qs((search or "").lstrip("?")).items()}
        area = (
            path[1:]
            if path in {"/market", "/news", "/data", "/skills", "/backtest", "/history"}
            else "studio"
        )
        try:
            if path == "/":
                page = (
                    studio.conversation(service, service.session(q["session"]), q)
                    if q.get("session")
                    else studio.landing(service, q)
                )
            elif path == "/history":
                runs = [r for r in service.history(150) if r["status"] == "completed"]
                page = [
                    html.Div(
                        [html.H1("研究历史"), html.P("打开之前的对话，或从一次已完成的实验继续。")],
                        className="heading",
                    ),
                    html.H2("研究会话"),
                    html.Div(studio.history_rows(service.sessions(), 100), className="record-list"),
                    html.H2("实验记录", className="section-title"),
                    html.Div(studio.history_rows(runs, 150), className="record-list"),
                ]
            elif path == "/data":
                page = data_center.layout(service, q)
            elif path == "/market":
                page = market_view.layout(service, q)
            elif path == "/news":
                page = news_ui.layout(service, q)
            elif path == "/skills":
                page = skill_views.layout(q.get("skill"))
            elif path == "/backtest" and not q.get("run"):
                page = backtesting.layout(service, q)
            elif path in {"/results", "/signals", "/allocation", "/backtest"}:
                active = q.get("run") or next(
                    (r["run_id"] for r in service.history() if r["status"] == "completed"), None
                )
                if not active:
                    page = views.empty("先开始一项研究，即可在此查看结果。")
                else:
                    run = service.get_run(active)
                    overview = path == "/results"
                    header = html.Div(
                        [
                            dcc.Link("← 研究历史", href="/history"),
                            html.H1("实验结果" if overview else views.ROUTES[path][0]),
                            html.P(run["name"]),
                            html.Small(f"{run['start']} — {run['end']}"),
                        ],
                        className="heading session-heading",
                    )
                    page = [
                        dcc.Input(id="active-run", value=active, style={"display": "none"}),
                        header,
                    ]
                    if overview:
                        if q.get("compare"):
                            try:
                                page.append(
                                    studio.version_results(service.get_run(q["compare"]), run)
                                )
                            except ValueError as error:
                                page.append(html.P(str(error), className="problem"))
                        page.extend(
                            [
                                views.button("从此实验继续研究", "fork", True),
                                studio.results(service, run),
                                views.holdout_panel(run, service.snapshot(run["snapshot_id"])),
                            ]
                        )
                    else:
                        kind, title, artifact = {
                            "/signals": ("signal", "信号", "signals"),
                            "/allocation": ("alloc", "组合", "weights"),
                            "/backtest": ("test", "回测", "nav"),
                        }[path]
                        page.extend(
                            [
                                studio.inspector_links(run),
                                views.node_screen(
                                    run,
                                    kind,
                                    title,
                                    artifact,
                                    q.get("node"),
                                ),
                            ]
                        )
            else:
                page = views.empty("找不到这个页面。")
        except (ValueError, KeyError, RuntimeError) as error:
            page = views.empty(str(error))
        return page, *[
            "on" if key == area else ""
            for key in ("studio", "market", "news", "data", "skills", "backtest", "history")
        ]

    @app.callback(
        Output("url", "href"),
        Output("refresh-token", "data"),
        Output("message", "children"),
        Input({"kind": "command", "action": ALL}, "n_clicks"),
        State({"kind": "command", "action": ALL}, "id"),
        State({"kind": "field", "key": ALL}, "value"),
        State({"kind": "field", "key": ALL}, "id"),
        State("url", "search"),
        State("refresh-token", "data"),
        State("question-input", "value", allow_optional=True),
        State("data-snap", "value", allow_optional=True),
        State("active-run", "value", allow_optional=True),
        State("signal-node", "value", allow_optional=True),
        State("alloc-node", "value", allow_optional=True),
        State("factor-provider", "value", allow_optional=True),
        State("factor-names", "value", allow_optional=True),
        prevent_initial_call=True,
        running=[
            (Output("message", "className"), "notice busy", "notice"),
            (Output("page", "className"), "working", ""),
        ],
    )
    def command(
        clicks: list,
        buttons: list,
        values: list,
        keys: list,
        search: str,
        revision: int,
        prompt: str | None,
        selected: str | None,
        run_id: str | None,
        signal: str | None,
        weight: str | None,
        provider: str | None,
        names: list | None,
    ) -> tuple:
        """Dispatch one explicit user gesture to its corresponding service operation."""
        trigger = ctx.triggered_id
        if not isinstance(trigger, dict) or not any(
            b == dict(trigger) and c for b, c in zip(buttons, clicks)
        ):
            raise PreventUpdate
        action = trigger["action"]
        fields = {item["key"]: value for item, value in zip(keys, values)}
        qs = parse_qs((search or "").lstrip("?"))
        sid = qs.get("session", [None])[0]
        try:
            if action == "send":
                if not (prompt or "").strip():
                    raise ValueError("请输入研究问题。")
                pinned = {}
                if not sid and qs.get("factor_key") and qs.get("factor_snapshot"):
                    pinned = {qs["factor_key"][0]: qs["factor_snapshot"][0]}
                sid = sid or service.new_session()["session_id"]
                service.respond(
                    sid,
                    prompt.strip(),
                    snapshot_id=fields.get("snapshot"),
                    start=fields.get("start"),
                    end=fields.get("end"),
                    factor_pins=pinned or None,
                    selected_skills=fields.get("selected-skills"),
                )
                return studio.href("/", session=sid), int(revision or 0) + 1, ""
            if action == "execute":
                service.execute_session(sid)
                return studio.href("/", session=sid), int(revision or 0) + 1, ""
            if action in {"fork", "use-signal", "use-weights"}:
                study = service.new_session(run_id=run_id)
                instruction = None
                if action in {"use-signal", "use-weights"}:
                    role = {"alpha": "预期收益", "risk": "条件风险", "score": "选股分数"}.get(
                        fields.get("signal-role"), "收益"
                    )
                    instruction = (
                        f"保持行情、费用和对照组，用 {signal} 作为{role}新增一条组合及回测分支。"
                        if action == "use-signal"
                        else f"使用已有的 {weight} 权重构造新的成本情景并比较。"
                    )
                return (
                    studio.href("/", session=study["session_id"], prompt=instruction),
                    no_update,
                    "",
                )
            if action == "holdout":
                child = service.holdout(run_id, fields["holdout-start"], fields["holdout-end"])
                return studio.href("/results", run=child), no_update, "样本外检验已完成。"
            if action in {"refresh", "warehouse-snapshot"}:
                custom = re.split(r"[\s,，;；]+", (fields.get("custom") or "").strip())
                symbols = list(
                    dict.fromkeys(
                        [*(fields.get("symbols") or []), *[s.upper() for s in custom if s]]
                    )
                )
                acquire = (
                    service.warehouse_subset if action == "warehouse-snapshot" else service.refresh
                )
                key = acquire(symbols, fields["fetch-start"], fields["fetch-end"])
                return (
                    studio.href("/data", snapshot=key),
                    int(revision or 0) + 1,
                    "行情快照已保存。",
                )
            if action == "use-snapshot":
                if not selected:
                    raise ValueError("请先选择一份行情快照。")
                return studio.href("/", snapshot=selected), no_update, ""
            if action == "acquire":
                if not selected or not names:
                    raise ValueError("请先选择行情快照和因子。")
                service.acquire_factors(selected, provider, names)
                return (
                    studio.href("/data", snapshot=selected),
                    int(revision or 0) + 1,
                    "因子快照已保存。",
                )
            raise PreventUpdate
        except (ValueError, RuntimeError, OSError) as error:
            return (
                (studio.href("/", session=sid) if action == "send" and sid else no_update),
                no_update,
                html.Span(str(error), className="problem"),
            )

    @app.callback(Output("factor-choices", "children"), Input("factor-provider", "value"))
    def factor_choices(provider: str) -> Any:
        available = [row for row in service.factor_catalog() if row["provider"] == provider]
        choices = [
            {
                "label": row.get("label")
                or row.get("title")
                or row.get("name")
                or row["factor_key"],
                "value": row["factor_key"],
            }
            for row in available
        ]
        return views.field(
            "选择因子",
            dcc.Dropdown(
                id="factor-names",
                multi=True,
                options=choices,
                value=[choices[0]["value"]] if choices else [],
            ),
        )

    @app.callback(Output("factor-definition", "children"), Input("factor-names", "value"))
    def factor_definition(names: list | None) -> list:
        return [
            html.P(
                [
                    html.B(row["factor_key"] + "　"),
                    row.get("description", ""),
                    html.A(" 查看来源 ↗", href=row["source_url"], target="_blank")
                    if row.get("source_url")
                    else "",
                ],
                className="muted",
            )
            for row in service.factor_catalog()
            if row["factor_key"] in (names or [])
        ]

    @app.callback(Output("factor-vintages", "children"), Input("data-snap", "value"))
    def saved_factors(market_id: str | None) -> Any:
        return studio.factor_vintages(service, market_id)

    @app.callback(Output("factor-preview", "children"), Input("factor-preview-select", "value"))
    def saved_preview(selection: str | None) -> Any:
        return studio.factor_preview(service, selection) if selection else None

    @app.callback(
        Output("snap-chart-symbols", "options"),
        Output("snap-chart-symbols", "value"),
        Input("data-snap", "value"),
    )
    def chart_scope(snapshot: str | None) -> tuple:
        if not snapshot:
            return [], []
        codes = service.snapshot(snapshot)["symbols"]
        return codes, codes[:8]

    @app.callback(
        Output("data-body", "children"),
        Input("snap-chart-symbols", "value"),
        State("data-snap", "value"),
    )
    def render_data(symbols: list[str] | None, snapshot: str | None) -> Any:
        return views.data_body(service, snapshot, symbols or []) if snapshot else None

    @app.callback(
        Output("signal-body", "children"),
        Input("signal-node", "value"),
        State("active-run", "value"),
    )
    def render_signal(key: str, run_id: str) -> Any:
        run = service.get_run(run_id)
        return views.signal_body(service, run, key) + views.signal_validation(service, run, key)

    @app.callback(
        Output("alloc-body", "children"), Input("alloc-node", "value"), State("active-run", "value")
    )
    def render_alloc(key: str, run_id: str) -> Any:
        return views.allocation_body(service, service.get_run(run_id), key)

    @app.callback(
        Output("alloc-cross", "children"),
        Input("alloc-date", "value"),
        State("alloc-node", "value"),
        State("active-run", "value"),
    )
    def render_holdings(day: str, key: str, run_id: str) -> Any:
        tables = service.get_run(run_id)["artifacts"][key]
        data = service.table(run_id, key, "decisions" if "decisions" in tables else "weights")
        selected = data[data["date"].astype(str) == day].sort_values("weight", ascending=False)
        return html.Div(
            [views.graph(visuals.risk_chart(selected)), views.table(selected)],
            className="grid-even",
        )

    @app.callback(
        Output("test-body", "children"), Input("test-node", "value"), State("active-run", "value")
    )
    def render_ledger(key: str, run_id: str) -> Any:
        return views.backtest_body(service, service.get_run(run_id), key)

    @app.callback(
        Output("cross-runs", "children"),
        Input("compare-run", "value"),
        State("active-run", "value"),
    )
    def render_comparison(other: str | None, current: str) -> Any:
        if not other:
            return None
        try:
            return views.table(service.compare_runs(current, other))
        except ValueError as error:
            return html.P(str(error), className="problem")

    @app.callback(
        Output("export-preview", "children"),
        Input("export-ref", "value"),
        State("active-run", "value"),
    )
    def export_preview(ref: str, run_id: str) -> Any:
        node, name = json.loads(ref)
        return views.table(service.table(run_id, node, name), 5)

    @app.callback(
        Output("export", "data"),
        Input("export-table", "n_clicks"),
        State("export-ref", "value"),
        State("active-run", "value"),
        prevent_initial_call=True,
    )
    def download_table(clicks: int, ref: str, run_id: str) -> Any:
        if not clicks or not ref:
            raise PreventUpdate
        node, name = json.loads(ref)
        frame = service.table(run_id, node, name)
        return dcc.send_data_frame(frame.to_csv, f"{run_id[:8]}_{node}_{name}.csv", index=False)

    return app


def main() -> None:
    """Serve the stock research workspace on the local loopback interface."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()
    create_app().run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
