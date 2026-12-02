"""Multi-page Dash application sharing the same data, research plans and persisted runs."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs

import pandas as pd
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from . import editor
from . import views
from . import visuals
from .research_schema import validate_plan

if TYPE_CHECKING:
    from .service import ResearchService

NAV_ICONS = ["/", "▦", "∿", "◒", "▥"]


def first_draft(service: ResearchService, snapshots: list[dict]) -> dict:
    """Set the initial context using a stored snapshot and editable graph."""
    snap = snapshots[0] if snapshots else {}
    end = snap.get("end")
    start = None
    if end:
        start = max(snap["start"], (pd.Timestamp(end) - pd.DateOffset(years=2)).date().isoformat())
    return dict(
        plan=service.example(len(snap["symbols"]) if snap else 8),
        snapshot_id=snap.get("snapshot_id"),
        start=start,
        end=end,
        parent_run_id=None,
    )


def read_form(values: list, keys: list[dict]) -> dict:
    """Collect the currently mounted page's typed form values."""
    return {item["key"]: value for item, value in zip(keys, values)}


def append_branch(plan: dict, source: str, role: str) -> dict:
    """Append a portfolio or backtest branch while retaining the original experiment.

    Args:
        plan: Existing validated research graph.
        source: Signal or weight producer ID in that graph.
        role: Expected return, risk, ranking score for a rule strategy, or target weights.
    Returns:
        Independently editable draft with branch and optional comparison.
    """
    if role not in {"alpha", "risk", "score", "weights"}:
        raise ValueError("未知的组合输入用途。")
    result = deepcopy(plan)
    nodes = result["nodes"]
    used = {n["id"] for n in nodes}
    ledgers = [n for n in nodes if n["tool"] == "backtest"]
    baseline = next((n for n in ledgers if n["inputs"]["weights"] == source), None)
    baseline = baseline or next(iter(ledgers), None)
    original_portfolio = next(
        (n for n in nodes if baseline and n["id"] == baseline["inputs"]["weights"]), {}
    )

    def identifier(stem: str) -> str:
        prefix = stem[:55]
        candidate = prefix
        index = 2
        while candidate in used:
            candidate = f"{prefix}_{index}"
            index += 1
        used.add(candidate)
        return candidate

    if role in {"alpha", "risk"}:
        weights = identifier(f"{source}_weights")
        constraints = original_portfolio.get("params", {})
        cap = {k: constraints[k] for k in ("max_weight",) if k in constraints}
        if not original_portfolio:
            cap["max_weight"] = 1.0
        nodes.append(
            {
                "id": weights,
                "tool": "allocate",
                "inputs": {"prices": "market", role: source},
                "params": {
                    "method": "mean_variance" if role == "alpha" else "risk_parity",
                    **cap,
                },
            }
        )
    elif role == "score":
        weights = identifier(f"{source}_rules")
        nodes.append(
            {
                "id": weights,
                "tool": "strategy",
                "inputs": {"prices": "market", "score": source},
                "params": {},
            }
        )
    else:
        weights = source
    bt = identifier(f"{source}_ledger")
    nodes.append(
        {
            "id": bt,
            "tool": "backtest",
            "inputs": {"prices": "market", "weights": weights},
            "params": deepcopy(baseline.get("params", {})) if baseline else {},
        }
    )
    if baseline:
        nodes.append(
            {
                "id": identifier("branch_comparison"),
                "tool": "compare",
                "inputs": {"left": bt, "right": baseline["id"]},
                "params": {},
            }
        )
    result["name"] = str(plan["name"]) + " · 派生分支"
    validate_plan(result)
    return result


def _history(service: ResearchService) -> list[dict]:
    return [
        {"label": f"{r['name']} · {r['run_id'][:8]}", "value": r["run_id"]}
        for r in service.history()
        if r.get("status") == "completed"
    ]


def _layout(service: ResearchService) -> html.Div:
    choices = _history(service)
    snapshots = service.snapshots()
    return html.Div(
        [
            dcc.Location(id="url", refresh=False),
            dcc.Store(id="draft", storage_type="session", data=first_draft(service, snapshots)),
            dcc.Store(id="sweep-runs", storage_type="session"),
            dcc.Store(id="revision", data=0),
            dcc.Download(id="export"),
            html.Aside(
                [
                    dcc.Link(
                        [
                            html.Div([html.I(), html.I(), html.I()], className="brand-mark"),
                            html.B("衡序研究"),
                        ],
                        href="/",
                        className="brand",
                    ),
                    html.Nav(
                        [
                            dcc.Link(
                                [html.Span(icon, className="nav-icon"), html.Span(name)],
                                id=f"link-{i}",
                                href=url,
                                className="nav-item",
                            )
                            for i, ((url, (name, _)), icon) in enumerate(
                                zip(views.ROUTES.items(), NAV_ICONS)
                            )
                        ]
                    ),
                    html.Div(
                        [html.Span(className="status-dot"), html.Span("A 股研究终端")],
                        className="sidebar-foot",
                    ),
                ],
                className="sidebar",
            ),
            html.Main(
                [
                    html.Div(
                        [
                            html.Span("股票量化研究", className="bread"),
                            html.Div(
                                [
                                    html.Span("当前运行"),
                                    dcc.Dropdown(
                                        options=choices,
                                        value=choices[0]["value"] if choices else None,
                                        id="active-run",
                                        clearable=False,
                                        placeholder="选择已执行的研究",
                                        persistence=True,
                                        persistence_type="session",
                                    ),
                                    views.button("派生研究", "fork", True),
                                ],
                                className="run-control",
                            ),
                        ],
                        className="topbar",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [html.Span(id="context", className="eyebrow"), html.H1(id="title")]
                            ),
                            html.Div(id="context-tags", className="tags"),
                        ],
                        className="page-title",
                    ),
                    html.Div(id="message", role="status", className="notice"),
                    dcc.Loading(
                        html.Section(id="page", className="page"), type="circle", delay_show=200
                    ),
                ],
                className="main",
            ),
        ],
        className="shell",
    )


def _draft_form(fields: dict, draft: dict) -> dict:
    plan = json.loads(fields["plan"]) if fields.get("plan") else draft["plan"]
    validate_plan(plan)
    return {
        **draft,
        "plan": plan,
        "snapshot_id": fields.get("snapshot", draft.get("snapshot_id")),
        "start": fields.get("start", draft.get("start")),
        "end": fields.get("end", draft.get("end")),
        "prompt": fields.get("prompt", "") or "",
    }


def create_app(service: ResearchService | None = None) -> Dash:
    """Create a stock research terminal around one persistent research service.

    Args:
        service: Application service, defaulting to the local data and results directories.
    Returns:
        Dash app with navigable research, market, signal, allocation and backtest URLs.
    """
    if service is None:
        from .service import ResearchService

        service = ResearchService()
    app = Dash(
        __name__,
        assets_folder=str(Path(__file__).parent / "assets"),
        suppress_callback_exceptions=True,
        title="衡序研究 · 股票量化研究",
    )
    from .http_api import register_api

    register_api(app.server, service)
    app.layout = lambda: _layout(service)

    @app.callback(
        Output("page", "children"),
        Output("title", "children"),
        Output("context", "children"),
        Output("context-tags", "children"),
        *[Output(f"link-{i}", "className") for i in range(len(views.ROUTES))],
        Input("url", "pathname"),
        Input("url", "search"),
        Input("active-run", "value"),
        Input("draft", "data"),
        Input("revision", "data"),
    )
    def route(
        path: str,
        search: str,
        run_id: str | None,
        draft: dict,
        revision: int,
    ) -> tuple:
        """Route to the selected result while keeping run and draft context across views."""
        path = path or "/"
        query = parse_qs((search or "").lstrip("?"))
        preferred = query.get("node", [None])[0]
        title, subtitle = views.ROUTES.get(path, ("页面不存在", "研究工作区"))
        snaps = service.snapshots()
        draft = draft or first_draft(service, snaps)
        run = None
        if run_id:
            try:
                run = service.get_run(run_id)
            except (ValueError, FileNotFoundError, KeyError):
                pass
        snapkey = (
            draft.get("snapshot_id")
            if path in {"/", "/data"}
            else ((run or {}).get("snapshot_id") or draft.get("snapshot_id"))
        )
        if path == "/data" and query.get("snapshot"):
            snapkey = query["snapshot"][0]
        snap = next((s for s in snaps if s["snapshot_id"] == snapkey), {})
        tags = (
            [
                html.Span(f"{len(snap['symbols'])} 只股票", className="pill"),
                html.Span(snap.get("source", ""), className="source-pill"),
            ]
            if snap
            else []
        )
        if run and path in {"/signals", "/allocation", "/backtest"}:
            label = "样本外" if run.get("study_type") == "holdout" else "评估区间"
            tags.insert(0, html.Span(f"{label} {run['start']} — {run['end']}", className="pill"))
        try:
            if path == "/":
                page = views.workspace(service, draft, snaps)
                page.insert(2, editor.editor_panel(draft["plan"], draft.get("edit_selection")))
                if run:
                    parent_snapshot = next(
                        s for s in snaps if s["snapshot_id"] == run["snapshot_id"]
                    )
                    page.append(views.holdout_panel(run, parent_snapshot))
                    page.append(
                        html.Details(
                            [
                                html.Summary("参数敏感性实验"),
                                html.Div(
                                    [
                                        views.field(
                                            "父运行节点",
                                            dcc.Dropdown(
                                                id=views.fid("sweep-node"),
                                                options=[n["id"] for n in run["plan"]["nodes"]],
                                            ),
                                        ),
                                        views.field(
                                            "参数名",
                                            dcc.Input(
                                                id=views.fid("sweep-param"),
                                                type="text",
                                                placeholder="lookback",
                                            ),
                                        ),
                                        views.field(
                                            "参数值（JSON 数组）",
                                            dcc.Input(
                                                id=views.fid("sweep-values"), value="[40, 60, 90]"
                                            ),
                                        ),
                                        views.button("运行参数实验", "sweep"),
                                    ],
                                    className="sweep-form",
                                ),
                                html.Div(id="sweep-summary"),
                            ],
                            className="catalog",
                        )
                    )
            elif path == "/data":
                page = views.data_page(service, snaps, snapkey)
            elif path not in views.ROUTES:
                page = views.empty("该页面不存在。")
            elif not run:
                page = views.empty("请先执行一项研究，或从顶部选择已有运行。")
            else:
                kind, label, artifact = {
                    "/signals": ("signal", "信号", "signals"),
                    "/allocation": ("alloc", "组合", "weights"),
                    "/backtest": ("test", "回测", "nav"),
                }[path]
                page = views.node_screen(
                    run,
                    kind,
                    label,
                    artifact,
                    preferred,
                )
        except (KeyError, ValueError, FileNotFoundError) as error:
            page = html.Div(str(error), className="problem")
        return (
            page,
            title,
            subtitle,
            tags,
            *["nav-item active" if url == path else "nav-item" for url in views.ROUTES],
        )

    @app.callback(
        Output("draft", "data"),
        Output("url", "pathname"),
        Output("active-run", "options"),
        Output("active-run", "value"),
        Output("message", "children"),
        Output("revision", "data"),
        Output("sweep-runs", "data"),
        Input({"kind": "command", "action": ALL}, "n_clicks"),
        State({"kind": "command", "action": ALL}, "id"),
        State({"kind": "field", "key": ALL}, "value"),
        State({"kind": "field", "key": ALL}, "id"),
        State("draft", "data"),
        State("active-run", "value"),
        State("signal-node", "value", allow_optional=True),
        State("alloc-node", "value", allow_optional=True),
        State("revision", "data"),
        State("data-snap", "value", allow_optional=True),
        prevent_initial_call=True,
        running=[(Output("message", "className"), "notice busy", "notice")],
    )
    def command(
        clicks: list,
        buttons: list,
        values: list,
        keys: list,
        draft: dict,
        current: str | None,
        selected_signal: str | None,
        selected_weight: str | None,
        revision: int,
        selected_snapshot: str | None,
    ) -> tuple:
        """Run a user command, publish the resulting experiment or retain the editable draft."""
        trigger = ctx.triggered_id
        if not isinstance(trigger, dict) or not any(
            b == dict(trigger) and c for b, c in zip(buttons, clicks)
        ):
            raise PreventUpdate
        action = trigger["action"]
        fields = read_form(values, keys)
        out = [no_update] * 7
        try:
            if action in {"fork", "use-signal", "use-weights"}:
                if not current:
                    raise ValueError("请选择已完成的运行。")
                new = service.fork(current)
                if action != "fork":
                    source = selected_signal if action == "use-signal" else selected_weight
                    new["plan"] = append_branch(
                        new["plan"],
                        source,
                        fields.get("signal-role", "alpha") if action == "use-signal" else "weights",
                    )
                out[0], out[1], out[4] = new, "/", "已载入父运行的方案、行情版本和评估区间。"
            elif action == "use-snapshot":
                if not selected_snapshot:
                    raise ValueError("请选择真实行情快照。")
                snap = service.snapshot(selected_snapshot)
                new = first_draft(service, [snap])
                out[0], out[1], out[4] = new, "/", "已载入所选股票池与可用评估区间。"
            elif action == "refresh":
                custom = re.split(r"[\s,，;；]+", (fields.get("custom") or "").strip())
                symbols = list(
                    dict.fromkeys(
                        [*(fields.get("symbols") or []), *[s.upper() for s in custom if s]]
                    )
                )
                sid = service.refresh(symbols, fields.get("fetch-start"), fields.get("fetch-end"))
                out[0] = {**draft, "snapshot_id": sid}
                out[4], out[5] = f"行情已入库 · {sid}", int(revision or 0) + 1
            elif action == "holdout":
                if not current:
                    raise ValueError("请选择已完成的父运行。")
                rid = service.holdout(
                    current, fields.get("holdout-start"), fields.get("holdout-end")
                )
                child = service.get_run(rid)
                out[0], out[2], out[3] = service.fork(rid), _history(service), rid
                out[1] = (
                    "/backtest"
                    if any(n["tool"] == "backtest" for n in child["plan"]["nodes"])
                    else "/signals"
                )
                out[4] = f"样本外检验已完成 · {child['start']} — {child['end']}"
            elif action == "sweep":
                if not current:
                    raise ValueError("请选择父运行。")
                base = service.fork(current)
                candidates = json.loads(fields.get("sweep-values") or "[]")
                ids = service.sweep(
                    base["plan"],
                    base["snapshot_id"],
                    base["start"],
                    base["end"],
                    fields.get("sweep-node"),
                    fields.get("sweep-param"),
                    candidates,
                    parent_run_id=current,
                )
                out[2], out[4], out[6] = (
                    _history(service),
                    f"已运行 {len(ids)} 组参数，可在回测页进行同区间比较。",
                    ids,
                )
            else:
                new = _draft_form(fields, draft)
                if action in {"apply-node", "remove-node"}:
                    new["plan"] = editor.edit_node(
                        new["plan"],
                        fields,
                        service.catalog(),
                        remove=action == "remove-node",
                    )
                    new["edit_selection"] = fields.get("edit-id")
                    out[4] = "节点修改已通过依赖与参数校验。"
                elif action == "suggest":
                    if not new["prompt"].strip():
                        raise ValueError("请先输入研究问题。")
                    new["plan"] = service.suggest(
                        new["prompt"],
                        new["snapshot_id"],
                        new["start"],
                        new["end"],
                        current_plan=new["plan"],
                        parent_run_id=new.get("parent_run_id"),
                    )
                    out[4] = "Agent 方案已生成，可检查依赖和参数后执行。"
                elif action == "execute":
                    if not new["snapshot_id"]:
                        raise ValueError("请从股票数据页获取行情快照。")
                    rid = service.run(
                        new["plan"],
                        new["snapshot_id"],
                        new["start"],
                        new["end"],
                        parent_run_id=new.get("parent_run_id"),
                    )
                    out[2], out[3], out[4] = _history(service), rid, f"研究已完成 · {rid}"
                    if any(n["tool"] == "backtest" for n in new["plan"]["nodes"]):
                        out[1] = "/backtest"
                else:
                    out[4] = "已保存浏览器会话草稿。"
                out[0] = new
        except Exception as error:
            out[4] = html.Div(str(error), className="problem")
        return tuple(out)

    @app.callback(
        Output(views.fid("edit-origin"), "value"),
        Input("plan-graph", "clickData"),
        prevent_initial_call=True,
    )
    def select_graph_node(point: dict | None) -> Any:
        node = point["points"][0].get("customdata") if point and point.get("points") else None
        return node if node and node != "market" else no_update

    @app.callback(
        Output("edit-tool-row", "children"),
        Input(views.fid("edit-origin"), "value"),
        State("draft", "data"),
    )
    def edit_tool(origin: str, draft: dict) -> Any:
        return editor.tool_fields(draft["plan"], origin, service.catalog())

    @app.callback(
        Output("edit-port-rows", "children"),
        Input(views.fid("edit-tool"), "value"),
        State(views.fid("edit-origin"), "value"),
        State("draft", "data"),
    )
    def edit_ports(tool: str, origin: str, draft: dict) -> Any:
        return editor.port_fields(
            draft["plan"],
            origin,
            tool,
            service.catalog(),
        )

    @app.callback(Output("data-body", "children"), Input("data-snap", "value"))
    def render_data(snapshot: str | None) -> Any:
        return (
            views.data_body(service, snapshot)
            if snapshot
            else html.P("提交股票池与日期，获取首份行情。")
        )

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

    @app.callback(Output("sweep-summary", "children"), Input("sweep-runs", "data"))
    def render_sweep(items: list[str] | None) -> Any:
        if not items or len(items) < 2:
            return None
        try:
            frames = [service.compare_runs(items[0], i) for i in items[1:]]
            return views.table(pd.concat(frames, ignore_index=True).drop_duplicates())
        except (KeyError, ValueError, FileNotFoundError) as error:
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
