"""Data-center controls for factor publication, availability and local observation review."""

from __future__ import annotations

from ..interface.stock_selection import stock_option

from typing import Any
from urllib.parse import urlencode

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate
import pandas as pd

from ..views import card, field, table
from ..interface.observation_charts import observation_chart
from .api import register_api
from .definitions import BUILTINS, CLOSE_POLICY, Definition
from .warehouse_sync import sync_parameters


def _options(service: Any) -> list[dict]:
    return [
        {"value": d["factor_key"], "label": f"{d['label']} · {d['factor_key']}"}
        for d in service.factors.library.catalog()
    ]


def layout(service: Any) -> html.Div:
    """Render selectors for warehouse ingestion, observed values and explicit run-signal publication."""
    choices = _options(service)
    runs = [
        r
        for r in service.history(40)
        if r["status"] == "completed"
        and any("signals" in outputs for outputs in r.get("artifacts", {}).values())
    ]
    latest_job = service.jobs.latest("sync_library_factors")
    options = [stock_option(row["symbol"], row["name"]) for row in service.universe()]
    return html.Div(
        [
            dcc.Store(id="fl-refresh", data=0),
            dcc.Store(id="fl-job", data=latest_job["id"] if latest_job else None),
            dcc.Interval(
                id="fl-poll",
                interval=2500,
                disabled=not latest_job or latest_job["status"] != "running",
            ),
            card(
                "因子观测",
                field(
                    "因子",
                    dcc.Dropdown(
                        id="fl-key",
                        options=choices,
                        value="qlib.ma20",
                        clearable=False,
                    ),
                ),
                html.Div(id="fl-description"),
                html.Div(id="fl-day-coverage"),
                dcc.RadioItems(
                    id="fl-mode",
                    options={"published": "已发布版本", "latest": "按交易日读取"},
                    value="published",
                    inline=True,
                ),
                field("数据版本", dcc.Dropdown(id="fl-version")),
                dcc.RadioItems(
                    id="fl-view",
                    options={"cross": "单日截面", "series": "个股时序"},
                    value="cross",
                    inline=True,
                ),
                html.Div(
                    [
                        field(
                            "观测区间（截面取终点）",
                            dcc.DatePickerRange(id="fl-dates", display_format="YYYY-MM-DD"),
                        ),
                        field(
                            "股票代码（可选）",
                            dcc.Dropdown(id="fl-symbols", multi=True, options=options),
                        ),
                        field(
                            "截至何时可用（含时区，可选）",
                            dcc.Input(
                                id="fl-asof", type="text", placeholder="2026-12-02T23:59:00+08:00"
                            ),
                        ),
                    ],
                    className="form-grid",
                ),
                html.Button(
                    "查询观测",
                    id="fl-preview",
                    n_clicks=0,
                    className="btn secondary",
                ),
                html.Div(id="fl-values", role="status"),
                html.Div(id="fl-test-link"),
            ),
            html.Details(
                [
                    html.Summary("同步因子"),
                    field(
                        "登记或计算的因子",
                        dcc.Dropdown(
                            id="fl-sync-keys",
                            options=[c for c in choices if c["value"] in BUILTINS],
                            value=["qlib.ma20", "ta.rsi14"],
                            multi=True,
                        ),
                    ),
                    field(
                        "股票代码（留空使用已完整入库的股票）",
                        dcc.Dropdown(
                            id="fl-sync-symbols", multi=True, options=options
                        ),
                    ),
                    html.Button(
                        "登记并同步",
                        id="fl-sync",
                        n_clicks=0,
                        className="btn",
                    ),
                    html.Div(id="fl-sync-status", role="status"),
                ],
                className="catalog",
            ),
            html.Details(
                [
                    html.Summary("把研究节点发布为可复用因子"),
                    field(
                        "已完成的实验",
                        dcc.Dropdown(
                            id="fl-run",
                            options=[
                                {"label": f"{r['name']} · {r['run_id'][:8]}", "value": r["run_id"]}
                                for r in runs
                            ],
                        ),
                    ),
                    field("信号节点", dcc.Dropdown(id="fl-node")),
                    html.Div(
                        [
                            field(
                                "因子代码",
                                dcc.Input(
                                    id="fl-new-key", value="", placeholder="research.my_signal"
                                ),
                            ),
                            field("定义版本", dcc.Input(id="fl-new-version", value="1")),
                            field("名称", dcc.Input(id="fl-new-label", value="")),
                            field("单位", dcc.Input(id="fl-new-unit", value="")),
                        ],
                        className="form-grid",
                    ),
                    field("公式与参数", dcc.Textarea(id="fl-new-formula")),
                    field("用途与解释", dcc.Textarea(id="fl-new-description")),
                    html.Button(
                        "发布研究因子",
                        id="fl-import",
                        className="btn",
                        n_clicks=0,
                    ),
                ],
                className="catalog",
            ),
        ]
    )


def _codes(text: list[str] | str | None) -> list[str] | None:
    if isinstance(text, list):
        return text or None
    return [
        code.strip() for code in (text or "").replace("，", ",").split(",") if code.strip()
    ] or None


def register(app: Dash, service: Any) -> None:
    """Register the factor-library HTTP protocol and the data center's Dash callbacks."""
    register_api(app.server, service)

    @app.callback(
        Output("fl-refresh", "data"),
        Output("fl-sync-status", "children"),
        Output("fl-job", "data"),
        Output("fl-poll", "disabled"),
        Input("fl-sync", "n_clicks"),
        Input("fl-import", "n_clicks"),
        Input("fl-poll", "n_intervals"),
        State("fl-job", "data"),
        State("fl-refresh", "data"),
        State("fl-sync-keys", "value"),
        State("fl-sync-symbols", "value"),
        State("fl-run", "value"),
        State("fl-node", "value"),
        State("fl-new-key", "value"),
        State("fl-new-version", "value"),
        State("fl-new-label", "value"),
        State("fl-new-unit", "value"),
        State("fl-new-formula", "value"),
        State("fl-new-description", "value"),
        prevent_initial_call=True,
    )
    def publish(
        sync_clicks: int,
        import_clicks: int,
        ticks: int,
        job_id: str | None,
        change: int,
        keys: list[str],
        codes: str | None,
        run: str | None,
        node: str | None,
        key: str,
        version: str,
        label: str,
        unit: str,
        formula: str,
        description: str,
    ) -> tuple:
        if not sync_clicks and not import_clicks and not job_id:
            raise PreventUpdate
        try:
            if ctx.triggered_id == "fl-sync":
                job = service.jobs.submit(
                    "sync_library_factors",
                    sync_parameters(keys, _codes(codes), 16),
                )
                return change, "正在后台同步已完成历史分区。", job["id"], False
            elif ctx.triggered_id == "fl-poll":
                if not job_id:
                    raise PreventUpdate
                job = service.jobs.get(job_id)
                if job["status"] == "running":
                    return no_update, "正在后台同步已完成历史分区。", no_update, False
                if job["status"] == "failed":
                    return change, job["error"], job_id, True
                releases = job["result"]["revisions"]
            else:
                spec = Definition(
                    key,
                    version,
                    label,
                    description,
                    formula,
                    unit,
                    "Quant Lab 研究图",
                    CLOSE_POLICY,
                )
                releases = [
                    service.factors.library.import_run(
                        service,
                        run,
                        node,
                        spec,
                    )
                ]
            notice = " ".join(
                f"{r['factor_key']} 已发布，{r['valid']:,}/{r['rows']:,} 个有效观测。"
                for r in releases
            )
            return (
                (change or 0) + 1,
                notice,
                job_id,
                True if ctx.triggered_id == "fl-poll" else no_update,
            )
        except (KeyError, TypeError, ValueError) as error:
            return change, str(error), no_update, no_update

    @app.callback(
        Output("fl-node", "options"), Output("fl-node", "value"), Input("fl-run", "value")
    )
    def nodes(run: str | None) -> tuple:
        if not run:
            return [], None
        record = service.get_run(run)
        options = [name for name, outputs in record["artifacts"].items() if "signals" in outputs]
        return options, options[0] if options else None

    @app.callback(Output("fl-key", "options"), Input("fl-refresh", "data"))
    def refresh(_: int) -> list:
        return _options(service)

    @app.callback(
        Output("fl-version", "options"),
        Output("fl-version", "value"),
        Output("fl-description", "children"),
        Output("fl-day-coverage", "children"),
        Input("fl-key", "value"),
        Input("fl-refresh", "data"),
    )
    def details(key: str, _: int) -> tuple:
        spec = next((d for d in service.factors.library.catalog() if d["factor_key"] == key), None)
        if spec is None:
            return [], None, "", ""
        revisions = service.factors.library.revisions(key)
        opts = [
            {
                "label": f"{r['created_at'][:16]} · {r['symbol_count']:,} 只 · {r['revision'][-8:]}",
                "value": r["revision"],
            }
            for r in revisions
        ]
        description = [
            html.P(spec["description"]),
            html.Code(spec["formula"]),
            html.P(f"单位 {spec['unit']} · 定义版本 {spec['version']} · {spec['source']}"),
            html.Small(spec["availability"]),
        ]
        coverage = ""
        if key:
            try:
                current = service.factors.library.coverage(key=key)
                values = current.get("factors", {}).get(key)
                if current.get("date"):
                    valid = int(values["valid"]) if values else 0
                    coverage = f"行情最新日 {current['date']} · 因子有效值 {valid:,} / 应有 {current['expected']:,} 只 · 实际行情 {current['observed']:,} 只"
            except (ValueError, FileNotFoundError):
                coverage = "当前工作区尚无可核对的每日覆盖。"
        return opts, opts[0]["value"] if opts else None, description, coverage

    @app.callback(
        Output("fl-view", "options"),
        Output("fl-view", "value"),
        Input("fl-mode", "value"),
        State("fl-view", "value"),
    )
    def view_options(mode: str, selected: str) -> tuple:
        options = [
            {"label": "单日截面", "value": "cross"},
            {"label": "个股时序", "value": "series", "disabled": mode == "latest"},
        ]
        return options, "cross" if mode == "latest" else selected or "cross"

    @app.callback(
        Output("fl-test-link", "children"),
        Input("fl-version", "value"),
        Input("fl-mode", "value"),
        State("fl-key", "value"),
    )
    def backtest_link(revision: str | None, mode: str, key: str) -> Any:
        if not revision or mode == "latest":
            return ""
        target = "/backtest?" + urlencode({"factor": key, "revision": revision})
        return dcc.Link("用此版本回测", href=target, className="btn secondary")

    @app.callback(
        Output("fl-values", "children"),
        Input("fl-preview", "n_clicks"),
        Input("fl-version", "value"),
        Input("fl-mode", "value"),
        Input("fl-view", "value"),
        Input("fl-key", "value"),
        State("fl-dates", "start_date"),
        State("fl-dates", "end_date"),
        State("fl-symbols", "value"),
        State("fl-asof", "value"),
    )
    def preview(
        clicks: int,
        revision: str | None,
        mode: str,
        view: str,
        key: str,
        start: str | None,
        end: str | None,
        codes: str | None,
        asof: str | None,
    ) -> Any:
        if not revision and mode == "published":
            return "尚未发布观测，可先同步因子或登记研究信号。"
        try:
            symbols = _codes(codes)
            cross = view == "cross"
            if not cross and mode == "latest":
                return "时序查询请选择已发布版本。"
            if not cross and (not symbols or len(symbols) > 8):
                return "请输入 1 至 8 个股票代码，使用逗号分隔。"
            if mode == "latest":
                frame = service.factors.library.latest_observations(
                    key,
                    end,
                    symbols=symbols,
                    as_of=asof or None,
                    limit=100_000,
                )
            else:
                meta = service.factors.library.describe(key, revision)
                end = end or meta["end"]
                frame = service.factors.library.query(
                    key,
                    end if cross else start or meta["start"],
                    end,
                    symbols=symbols,
                    revision=revision,
                    as_of=asof or None,
                    limit=100_000,
                )
            if frame.empty:
                return "所选范围没有因子观测。"
            shown = frame[["date", "symbol", "value", "available_at"]].copy()
            shown["available_at"] = pd.to_datetime(shown.available_at, utc=True).dt.tz_convert(
                "Asia/Shanghai"
            )
            return [
                observation_chart(
                    shown,
                    "value",
                    "因子值",
                    cross_section=cross,
                ),
                table(
                    shown.rename(columns={"value": "因子值", "available_at": "可用时间（上海）"}),
                    100,
                ),
            ]
        except (TypeError, ValueError) as error:
            return str(error)
