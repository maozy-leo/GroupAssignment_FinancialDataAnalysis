"""Dash interface for composing studies and inspecting reproducible results."""

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from dash import Dash, Input, NoUpdate, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate
from plotly.graph_objects import Figure

from .agents.language import LanguageClient
from .charts import make_charts
from .contracts import BOND, ETF, INDEX, MARKET, SIMULATED, STOCKS, TASK_LABELS, preset
from .workflow import DEFAULT_RUNS, ResearchService


ASSETS = {
    "portfolio_comparison": STOCKS,
    "strategy_backtest": [ETF],
    "volatility_forecast": [INDEX, ETF],
    "combined_allocation": [ETF, BOND],
}
STATUS = {
    "queued": "排队中",
    "running": "计算中",
    "failed": "运行失败",
    "awaiting_confirmation": "待确认",
    "confirmed": "已确认",
    "returned": "已退回",
}

RunToken = list[str | int]
FormOutput = str | list[str] | NoUpdate
FigureOutput = Figure | dict[str, Any]
ResultsView = tuple[
    str,
    str,
    list[html.Div],
    FigureOutput,
    FigureOutput,
    dict[str, str],
    list[str],
    str | None,
    str,
    str,
    bool,
    bool,
]


def _choices(service: ResearchService) -> list[dict[str, str]]:
    return [{"value": run_id, "label": label} for run_id, label in service.history()]


def _form(
    task: str,
    instruments: list[str] | None,
    start: str | None,
    end: str | None,
    parameters: str | None,
    snapshot: str,
    query: str | None,
) -> dict[str, Any]:
    """Build a draft research request from the current form values.

    Args:
        task: Selected research recipe.
        instruments: Selected instrument IDs.
        start: Inclusive evaluation start date.
        end: Inclusive evaluation end date.
        parameters: JSON text from the advanced settings editor.
        snapshot: Selected data snapshot ID.
        query: User's research question.

    Returns:
        Draft request for the workflow validator.
    """
    try:
        decoded = json.loads(parameters)
    except (TypeError, ValueError) as error:
        raise ValueError("高级参数须为有效 JSON 对象。") from error
    return {
        **preset(task),
        "instruments": instruments,
        "start": start,
        "end": end,
        "parameters": decoded,
        "snapshot_id": snapshot,
        "query": query,
    }


def _table(frame: pd.DataFrame, limit: int = 12) -> html.Div:
    return html.Div(
        html.Table(
            [
                html.Thead(html.Tr([html.Th(str(key)) for key in frame.columns])),
                html.Tbody(
                    [
                        html.Tr(
                            [html.Td(f"{v:.4g}" if isinstance(v, float) else str(v)) for v in row]
                        )
                        for row in frame.head(limit).itertuples(index=False, name=None)
                    ]
                ),
            ]
        ),
        className="tablewrap",
    )


def _metrics(state: dict[str, Any]) -> list[html.Div]:
    """Render three task-specific KPI cards.

    Args:
        state: Completed workflow state with registered financial results.

    Returns:
        Card components containing formatted estimates or realized outcomes.
    """
    results = state["analysis"]
    if state["task"] == "volatility_forecast":
        scored = results["evaluate_forecast"]["metrics"]
        metrics = [
            ("GARCH 区间覆盖率", scored["garch_coverage"], ".2%"),
            ("平均区间宽度", scored["garch_mean_width"], ".2%"),
            ("目标覆盖率", state["parameters"]["interval_level"], ".0%"),
        ]
    elif state["task"] == "strategy_backtest":
        scored = results["train_predict_walk_forward"]["metrics"]
        classifier = state["parameters"].get("classifier", "logistic")
        model_label = "决策树" if classifier == "decision_tree" else "逻辑回归"
        metrics = [
            ("样本外 AUC", scored["auc"], ".3f"),
            ("样本外 F1", scored["f1"], ".3f"),
            (model_label + "策略净收益", results["run_backtest"]["metrics"]["cum_return"], ".2%"),
        ]
    else:
        scored = results["compare_backtests"]["metrics"]
        label = "最大夏普" if state["task"] == "portfolio_comparison" else "完整叠加策略"
        metrics = [
            (label + "净收益", scored["cum_return"], ".2%"),
            ("年化波动", scored["annual_vol"], ".2%"),
            ("最大回撤", scored["max_drawdown"], ".2%"),
        ]
    return [
        html.Div([html.Small(label), html.Strong(format(value, spec))])
        for label, value, spec in metrics
    ]


def _controls() -> html.Aside:
    return html.Aside(
        [
            html.H2("研究设置"),
            html.Label("研究任务"),
            dcc.Dropdown(
                id="task",
                options=[{"label": v, "value": k} for k, v in TASK_LABELS.items()],
                value="portfolio_comparison",
                clearable=False,
            ),
            html.Label("标的"),
            dcc.Dropdown(id="instruments", multi=True),
            html.Label("评估区间"),
            dcc.DatePickerRange(
                id="dates", display_format="YYYY-MM-DD", min_date_allowed="1990-01-01"
            ),
            html.Label("数据快照"),
            dcc.Dropdown(
                id="snapshot",
                options=[
                    {"label": "课程与组内真实缓存", "value": MARKET},
                    {"label": "课程模拟数据", "value": SIMULATED},
                ],
                value=MARKET,
                clearable=False,
            ),
            html.Label("语言模型"),
            dcc.RadioItems(
                id="mode",
                options=[
                    {"label": "离线模板", "value": "offline"},
                    {"label": " DeepSeek", "value": "online"},
                ],
                value="offline",
                inline=True,
            ),
            html.Label("研究问题"),
            dcc.Textarea(id="query", rows=2),
            html.Button("解析问题", id="parse", className="secondary"),
            html.Small(id="parse-note"),
            html.Details([html.Summary("研究参数 · JSON"), dcc.Textarea(id="parameters", rows=8)]),
            html.Div(
                [
                    html.Button("运行研究", id="submit"),
                    html.Button("重置", id="reset", className="secondary"),
                ],
                className="actions",
            ),
            html.Small(id="submit-note", role="status"),
        ],
        className="panel controls",
    )


def _layout(service: ResearchService) -> html.Div:
    choices = _choices(service)
    return html.Div(
        [
            dcc.Store(id="parser"),
            dcc.Store(id="update"),
            dcc.Interval(id="poll", interval=1500),
            dcc.Download(id="download"),
            html.Header(
                [
                    html.Div("量化研究工作台", className="brand"),
                    html.Span("金融数据分析导论 · 期末项目"),
                ]
            ),
            html.Main(
                [
                    _controls(),
                    html.Section(
                        [
                            html.Div(
                                [html.H1("研究结果"), html.Div(id="badge", className="badge")],
                                className="heading",
                            ),
                            html.Label("运行记录"),
                            dcc.Dropdown(
                                id="run-id",
                                options=choices,
                                value=choices[0]["value"] if choices else None,
                                clearable=False,
                            ),
                            html.P(id="status", role="status"),
                            html.Div(id="kpis", className="kpis"),
                            dcc.Tabs(
                                [
                                    dcc.Tab(
                                        label="图表与明细",
                                        children=[
                                            html.Div(
                                                [dcc.Graph(id="chart-a"), dcc.Graph(id="chart-b")],
                                                id="charts",
                                                className="charts",
                                            ),
                                            html.Div(id="detail"),
                                            html.H3("结果表"),
                                            dcc.Dropdown(id="artifact", clearable=False),
                                            html.Div(id="preview"),
                                        ],
                                    ),
                                    dcc.Tab(
                                        label="研究报告",
                                        children=[
                                            dcc.Markdown(id="report", className="markdown"),
                                            html.Div(
                                                [
                                                    html.Button("确认报告", id="approve"),
                                                    html.Button(
                                                        "退回报告",
                                                        id="reject",
                                                        className="secondary",
                                                    ),
                                                    html.Button(
                                                        "下载报告",
                                                        id="save-report",
                                                        className="secondary",
                                                    ),
                                                ],
                                                className="actions",
                                            ),
                                        ],
                                    ),
                                    dcc.Tab(label="运行日志", children=[html.Pre(id="logs")]),
                                ]
                            ),
                            html.Button("下载所选结果表", id="save-table", className="secondary"),
                            html.Small(id="download-note"),
                        ],
                        className="panel output",
                    ),
                ],
                className="workspace",
            ),
        ]
    )


def create_app(service: ResearchService, seed_demo: bool = True) -> Dash:
    """Construct a Dash application on top of the shared research service.

    Args:
        service: Run database and research worker.
        seed_demo: Run a local B study when opening a fresh workspace.

    Returns:
        Dash application including all callbacks.
    """
    app = Dash(__name__, title="量化研究工作台", suppress_callback_exceptions=True)
    if seed_demo and not service.history():
        service.submit_run(preset("portfolio_comparison"), "first-offline-demo-v1")
    app.layout = lambda: _layout(service)

    @app.callback(
        Output("task", "value"),
        Output("instruments", "options"),
        Output("instruments", "value"),
        Output("dates", "start_date"),
        Output("dates", "end_date"),
        Output("parameters", "value"),
        Output("query", "value"),
        Output("parser", "data"),
        Output("parse-note", "children"),
        Input("task", "value"),
        Input("reset", "n_clicks"),
        Input("parse", "n_clicks"),
        State("instruments", "value"),
        State("dates", "start_date"),
        State("dates", "end_date"),
        State("parameters", "value"),
        State("snapshot", "value"),
        State("query", "value"),
        State("mode", "value"),
    )
    def prepare(
        task: str,
        reset: int | None,
        parse: int | None,
        instruments: list[str] | None,
        start: str | None,
        end: str | None,
        params: str | None,
        snapshot: str,
        query: str | None,
        mode: str,
    ) -> tuple[FormOutput, ...]:
        """Populate the editable form from a preset or validated model proposal.

        Args:
            task: Selected research recipe.
            reset, parse: Button counts. Dash context identifies the trigger.
            instruments, start, end: Current universe and date range.
            params, snapshot: Advanced parameter JSON and data snapshot.
            query, mode: Research question and selected language-model mode.

        Returns:
            Task, instrument options and selection, dates, parameters, question,
            parser mode and status message in form order.
        """
        request, parser, note = preset(task), "Fallback", ""
        if ctx.triggered_id == "parse":
            try:
                form = _form(
                    task,
                    instruments,
                    start,
                    end,
                    params,
                    snapshot,
                    query,
                )
                request, parser, note = LanguageClient(mode == "online").parse(query, form)
            except (TypeError, ValueError) as error:
                return (*[no_update] * 8, str(error))
        task = request["task"]
        return (
            task,
            ASSETS[task],
            request["instruments"],
            request["start"],
            request["end"],
            json.dumps(request["parameters"], indent=2),
            request["query"],
            parser,
            note,
        )

    @app.callback(
        Output("run-id", "options"),
        Output("run-id", "value"),
        Output("submit-note", "children"),
        Input("submit", "n_clicks"),
        State("task", "value"),
        State("instruments", "value"),
        State("dates", "start_date"),
        State("dates", "end_date"),
        State("parameters", "value"),
        State("snapshot", "value"),
        State("query", "value"),
        State("mode", "value"),
        State("parser", "data"),
        prevent_initial_call=True,
    )
    def submit(
        clicks: int | None,
        task: str,
        instruments: list[str] | None,
        start: str | None,
        end: str | None,
        params: str | None,
        snapshot: str,
        query: str | None,
        mode: str,
        parser: str | None,
    ) -> tuple[list[dict[str, str]] | NoUpdate, str | NoUpdate, str]:
        """Submit the current form to the shared research service.

        Args:
            clicks: Run button count.
            task, instruments, start, end: Selected recipe, universe and dates.
            params, snapshot: Advanced parameter JSON and snapshot ID.
            query, mode, parser: Research question, report mode and parser provenance.

        Returns:
            Updated run history, selected run ID and submission feedback.
        """
        try:
            request = _form(
                task,
                instruments,
                start,
                end,
                params,
                snapshot,
                query,
            )
            run_id = service.submit_run(
                request,
                uuid.uuid4().hex,
                mode == "online",
                parser or "Fallback",
            )
        except (ValueError, TypeError) as error:
            return no_update, no_update, str(error)
        return _choices(service), run_id, "已提交研究。"

    @app.callback(
        Output("update", "data"),
        Input("run-id", "value"),
        Input("poll", "n_intervals"),
        Input("approve", "n_clicks"),
        Input("reject", "n_clicks"),
        State("update", "data"),
    )
    def poll(
        run_id: str | None,
        ticks: int,
        approve: int | None,
        reject: int | None,
        previous: RunToken | None,
    ) -> RunToken | NoUpdate:
        """Publish state changes and bind human review to the displayed version.

        Args:
            run_id: Selected study.
            ticks, approve, reject: Polling and review event counts.
            previous: Last displayed run ID, status, report version and log length.

        Returns:
            New display token or Dash's unchanged-output marker.
        """
        if not run_id:
            raise PreventUpdate
        state = service.get_run(run_id)
        if ctx.triggered_id in {"approve", "reject"} and previous and previous[0] == run_id:
            if state["status"] == "awaiting_confirmation":
                decision = "confirmed" if ctx.triggered_id == "approve" else "returned"
                state = service.confirm_run(run_id, str(previous[2]), decision)
        token: RunToken = [run_id, state["status"], state["report_version"], len(state["log"])]
        return no_update if token == previous else token

    @app.callback(
        Output("badge", "children"),
        Output("status", "children"),
        Output("kpis", "children"),
        Output("chart-a", "figure"),
        Output("chart-b", "figure"),
        Output("charts", "style"),
        Output("artifact", "options"),
        Output("artifact", "value"),
        Output("report", "children"),
        Output("logs", "children"),
        Output("approve", "disabled"),
        Output("reject", "disabled"),
        Input("update", "data"),
    )
    def display(token: RunToken | None) -> ResultsView:
        """Render a single version of the selected study across all result views.

        Args:
            token: Current run identity and published status version.

        Returns:
            Status, KPIs, two figures, chart visibility, artifact choices,
            report, node logs and review-control states in dashboard order.
        """
        if not token:
            raise PreventUpdate
        run_id = str(token[0])
        state = service.get_run(run_id)
        level = state["status"]
        logs = "\n".join(f"{row['time']}  {row['node']}  {row['status']}" for row in state["log"])
        if level in {"failed", "queued", "running"}:
            message = state["error"]["message"] if state["error"] else state["node"]
            return (
                STATUS[level],
                message,
                [],
                {},
                {},
                {"display": "none"},
                [],
                None,
                "",
                logs,
                True,
                True,
            )
        info = state["data_info"]
        kpis = _metrics(state)
        names = list(state["artifacts"])
        first, second = make_charts(
            state["task"], lambda key: service.read_artifact(run_id, key), set(names)
        )
        initial = next(
            (key for key in ("comparison", "coverage", "validation") if key in names), names[0]
        )
        caption = (
            f"{TASK_LABELS[state['task']]} · {info['evaluation_start']} 至 {info['evaluation_end']} · "
            f"{info['evaluation_rows']} 条 · {info['data_kind']}/{info['access_mode']} · "
            f"解析 {state['parser_mode']} / 报告 {state['report_mode']}"
        )
        return (
            STATUS[level],
            caption,
            kpis,
            first,
            second,
            {},
            names,
            initial,
            state["report"],
            logs + "\n" + state["report_detail"],
            level != "awaiting_confirmation",
            level != "awaiting_confirmation",
        )

    @app.callback(
        Output("preview", "children"), Input("artifact", "value"), Input("update", "data")
    )
    def preview(artifact: str | None, token: RunToken | None) -> html.Div | None:
        """Display the first rows of the selected artifact for the current run."""
        if not artifact or not token or artifact not in service.get_run(str(token[0]))["artifacts"]:
            return None
        return _table(service.read_artifact(str(token[0]), artifact))

    @app.callback(
        Output("detail", "children"), Input("chart-a", "clickData"), Input("update", "data")
    )
    def weights(
        point: dict[str, list[dict[str, Any]]] | None,
        token: RunToken | None,
    ) -> list[html.H3 | html.Div] | None:
        """Show dated holdings for a clicked point on a selected run's NAV chart."""
        if not token or not point or ctx.triggered_id != "chart-a":
            return None
        if "positions" not in service.get_run(str(token[0]))["artifacts"]:
            return None
        date = str(point["points"][0]["x"])[:10]
        positions = service.read_artifact(str(token[0]), "positions")
        return [
            html.H3(f"{date} 实际持仓"),
            _table(positions[positions["date"].str[:10] == date], 32),
        ]

    @app.callback(
        Output("download", "data"),
        Output("download-note", "children"),
        Input("save-report", "n_clicks"),
        Input("save-table", "n_clicks"),
        State("run-id", "value"),
        State("artifact", "value"),
        prevent_initial_call=True,
    )
    def download(
        report: int | None,
        table: int | None,
        run_id: str | None,
        artifact: str | None,
    ) -> tuple[dict[str, Any] | NoUpdate, str]:
        """Export the selected result from a confirmed research run.

        Args:
            report, table: Markdown and CSV download button counts.
            run_id: Selected run ID.
            artifact: Registered table ID from the artifact dropdown.

        Returns:
            A Dash download payload and a user-facing status message.
        """
        if not run_id:
            raise PreventUpdate
        state = service.get_run(run_id)
        if state["status"] != "confirmed":
            return no_update, "请先在研究报告页确认当前版本。"
        if ctx.triggered_id == "save-report":
            return {"content": state["report"], "filename": f"{run_id[:8]}_研究报告.md"}, ""
        if artifact not in state["artifacts"]:
            raise PreventUpdate
        return dcc.send_data_frame(
            service.read_artifact(run_id, artifact).to_csv, f"{artifact}.csv", index=False
        ), ""

    return app


def main() -> None:
    """Run the local dashboard server using the shared persistent run directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    args = parser.parse_args()
    create_app(ResearchService(args.runs)).run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
