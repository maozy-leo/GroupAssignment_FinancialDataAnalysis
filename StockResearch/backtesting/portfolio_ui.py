"""Portfolio allocation and timing setup using the same asynchronous research API."""

from __future__ import annotations

from ..interface.stock_selection import stock_option

from datetime import date, timedelta
from typing import TYPE_CHECKING

from dash import Dash, Input, Output, State, dcc, html, no_update
from dash.exceptions import PreventUpdate

from ..interface import studio, views
from .portfolio import validate_portfolio

if TYPE_CHECKING:
    from ..service import ResearchService


def layout(service: ResearchService) -> list:
    """Display the portfolio form for local symbols and existing price snapshots.

    Args:
        service: Workspace providing frozen snapshots, local dates and recent job state.

    Returns:
        Form controls and the persistent result monitor.
    """
    latest = service.hub.day().get("date") or date.today().isoformat()
    job = service.jobs.latest("portfolio_backtest")
    return [
        dcc.Store(id="pf-job", data=job["id"] if job else None),
        dcc.Interval(id="pf-tick", interval=4000),
        views.card(
            "股票池与区间",
            html.Div(
                [
                    views.field("股票池", dcc.Dropdown(
                        id="pf-symbols", multi=True, value=["000001.SZ","000002.SZ","000063.SZ"],
                        options=[stock_option(r["symbol"], r["name"]) for r in service.universe()],
                    )),
                    views.field("评估起点", dcc.Input(id="pf-start", type="date", value=(date.fromisoformat(latest) - timedelta(days=365)).isoformat())),
                    views.field("评估终点", dcc.Input(id="pf-end", type="date", value=latest)),
                ],
                className="parameter-grid",
            ),
        ),
        views.card(
            "组合构建",
            html.Div(
                [
                    views.field(
                        "配置方法",
                        dcc.Dropdown(
                            id="pf-method",
                            options={
                                "equal": "等权",
                                "min_variance": "最小方差",
                                "risk_parity": "风险平价",
                                "mean_variance": "均值方差",
                                "max_sharpe": "最大夏普",
                            },
                            value="min_variance",
                            clearable=False,
                        ),
                    ),
                    views.field(
                        "调仓",
                        dcc.Dropdown(
                            id="pf-frequency",
                            options={"daily": "每日", "weekly": "每周", "monthly": "每月"},
                            value="daily",
                            clearable=False,
                        ),
                    ),
                    views.field(
                        "估计窗口（交易日）",
                        dcc.Input(
                            id="pf-window",
                            type="number",
                            value=60,
                            min=10,
                            max=756,
                        ),
                    ),
                    views.field(
                        "单股权重上限",
                        dcc.Input(
                            id="pf-cap",
                            type="number",
                            value=0.5,
                            min=0.001,
                            max=1,
                            step=0.01,
                        ),
                    ),
                ],
                className="parameter-grid",
            ),
            views.field(
                "择时条件（可选，调仓日逐股判断）",
                dcc.Input(
                    id="pf-gate",
                    placeholder="例如 close > mean(close, 20)",
                ),
            ),
            html.Div(
                [
                    views.field(
                        "佣金（bp）",
                        dcc.Input(
                            id="pf-commission",
                            type="number",
                            min=0,
                            max=100,
                            step=0.1,
                            value=2.5,
                        ),
                    ),
                    views.field(
                        "最低佣金（元）",
                        dcc.Input(
                            id="pf-minfee",
                            type="number",
                            min=0,
                            value=5,
                        ),
                    ),
                    views.field(
                        "滑点（bp）",
                        dcc.Input(
                            id="pf-slippage",
                            type="number",
                            min=0,
                            max=100,
                            step=0.1,
                            value=5,
                        ),
                    ),
                ],
                className="parameter-grid",
            ),
            html.Button("运行组合回测", id="pf-submit", className="btn"),
            html.Div(id="pf-error", role="alert"),
        ),
        html.Div(id="pf-result", role="status"),
    ]


def register(app: Dash, service: ResearchService) -> None:
    """Connect portfolio scope, job submission and the paired strategy/benchmark results.

    Args:
        app: Dash application.
        service: Workspace shared with the HTTP and Python entry points.
    """

    @app.callback(
        Output("pf-job", "data"),
        Output("pf-error", "children"),
        Input("pf-submit", "n_clicks"),
        *[
            State(f"pf-{key}", "value")
            for key in (
                "symbols",
                "start",
                "end",
                "method",
                "frequency",
                "window",
                "cap",
                "gate",
                "commission",
                "minfee",
                "slippage",
            )
        ],
        prevent_initial_call=True,
    )
    def submit(
        clicks: int,
        codes: list[str],
        start: str,
        end: str,
        method: str,
        frequency: str,
        window: int,
        cap: float,
        gate: str | None,
        commission: float,
        minimum: float,
        slippage: float,
    ) -> tuple:
        if not clicks:
            raise PreventUpdate
        symbols = codes or []
        request = {
            "symbols": symbols,
            "start": start,
            "end": end,
            "allocation": {
                "method": method,
                "lookback": window,
                "frequency": frequency,
                "max_weight": cap,
            },
            "signals": {"timing": gate.strip()} if gate and gate.strip() else {},
            "execution": {
                "commission_bps": commission,
                "minimum_commission": minimum,
                "slippage_bps": slippage,
            },
        }
        try:
            payload = validate_portfolio(service, request)
            return service.jobs.submit("portfolio_backtest", payload)["id"], ""
        except ValueError as error:
            return no_update, str(error)

    @app.callback(
        Output("pf-result", "children"),
        Output("pf-tick", "disabled"),
        Input("pf-job", "data"),
        Input("pf-tick", "n_intervals"),
    )
    def result(identifier: str | None, _tick: int) -> tuple:
        if not identifier:
            return "", True
        job = service.jobs.get(identifier)
        if job["status"] == "running":
            return "正在计算组合与基准。", False
        if job["status"] == "failed":
            return html.P(job["error"], className="problem"), True
        run = service.get_run(job["result"]["run_id"])
        return [studio.results(service, run), studio.inspector_links(run)], True
