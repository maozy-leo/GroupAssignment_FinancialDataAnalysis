"""Market preview and read-only evidence from a single research run."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

import duckdb
import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html
from dash.development.base_component import Component

from . import charts
from .runtime import DataCenter, SyncInProgress
from .views import card, number, panel

if TYPE_CHECKING:
    from orchestration import ResearchService

STATUS = {
    "queued": "排队中", "running": "执行中", "failed": "运行失败",
    "blocked": "等待处理", "cancelled": "已取消", "succeeded": "研究完成",
}
COLORS = (charts.DOWN, charts.BLUE, "#bf8125", "#8952a6")


def _line(name: str, y: pd.Series, color: str) -> go.Scatter:
    return go.Scatter(
        name=name,
        x=y.index,
        y=y,
        mode="lines+markers" if len(y) < 3 else "lines",
        line=dict(color=color, width=2),
    )


def _chart(title: str, figure: go.Figure, note: str = "") -> Component:
    figure.update_layout(
        hovermode="x unified",
        showlegend=len(figure.data) > 1,
        legend=dict(orientation="h", y=1.04, yanchor="bottom"),
    )
    return panel(title, charts.graph(figure, 310), note)


def preview(center: DataCenter, params: dict) -> Component:
    """Show the selected historical coverage without creating an experiment.

    Args:
        center: Local read coordinator.
        params: Selected symbol, dates and research mode.

    Returns:
        Input-data preview or a prompt if the period or stock has no data.
    """
    if params["mode"].startswith("st_"):
        return panel(
            "事件样本与基准",
            html.Ol([
                html.Li("选择交易状态发生变化且当日可交易的股票。"),
                html.Li("每日以同行业可交易非 ST 股票为对照，剔除事件股票自身。"),
                html.Li("保留完整事件窗口，汇总异常收益与累计异常收益。"),
            ], className="rs-steps"),
            "全市场描述性研究，不能直接推断因果关系。",
        )
    try:
        start, end = params["start"], params["end"]
        if not start or not end or date.fromisoformat(start) > date.fromisoformat(end):
            raise ValueError
        symbol = params["symbol"]
        with center.reader() as reader:
            data = reader.stock(symbol, start, end)
    except ValueError:
        return html.P("请按 YYYY-MM-DD 填写有效的起止日期。", className="empty")
    except (SyncInProgress, duckdb.Error, OSError) as error:
        return html.P(str(error), className="empty")
    if data.empty:
        return html.P("该证券在选定区间没有行情记录，请修改研究区间。", className="empty")

    close = data.set_index("date")["adj_close"]
    figure = go.Figure(_line("前复权收盘价", close, charts.DOWN))
    figure.update_yaxes(title_text="元 / 股")
    coverage = f"{close.index[0]:%Y-%m-%d} 至 {close.index[-1]:%Y-%m-%d}"
    return html.Div([
        _chart(
            f"{symbol} · 研究数据预览",
            figure,
            f"{coverage} · 前复权收盘价 · {len(data)} 条日线，停牌 {(~data.tradable).sum()} 日",
        ),
        panel(
            "实验流程",
            html.Ol([
                html.Li("选定研究方法与样本区间，或从研究问题生成可编辑方案。"),
                html.Li("运行后查看本次指标与图表。回测评估期之前的日线仅用于预热。"),
                html.Li("在历史研究中复查报告、审查意见和执行记录。"),
            ], className="rs-steps"),
        ),
    ])


def _comparison(rows: list[tuple[str, dict]]) -> Component:
    """Compare strategies without hiding the distinction between OOS and full period.

    Args:
        rows: Pairs of strategy label and validated metrics.

    Returns:
        A scrollable comparison table with explicit units.
    """
    columns = [
        ("累计收益", "total_return", ".2%"),
        ("最大回撤", "max_drawdown", ".2%"),
        ("Sharpe", "sharpe", ".3f"),
        ("样本外 Sharpe", "oos_sharpe", ".3f"),
        ("样本外回撤", "oos_max_drawdown", ".2%"),
        ("交易次数", "n_trades", ".0f"),
    ]
    heading = html.Tr([html.Th("策略"), *[html.Th(title) for title, _, _ in columns]])
    body = [
        html.Tr([
            html.Th(label, scope="row"),
            *[html.Td(number(metrics.get(key), fmt)) for _, key, fmt in columns],
        ])
        for label, metrics in rows
    ]
    table = html.Table([html.Thead(heading), html.Tbody(body)])
    return panel("策略表现", html.Div(table, className="rs-table"))


def _cards(metrics: dict, items: list[tuple[str, str, str]]) -> Component:
    return html.Div([
        card(label, number(metrics.get(key), fmt), "")
        for label, key, fmt in items
    ], className="rs-cards cards")


def _returns(service: ResearchService, record: dict) -> list[Component]:
    """Plot realized equity, the comparable net benchmark and drawdown.

    Args:
        service: Research artifact reader.
        record: Completed experiment with task metadata.

    Returns:
        Performance summary and synchronized analytical series.
    """
    equity = go.Figure()
    drawdown = go.Figure()
    rows: list[tuple[str, dict]] = []
    split = None
    for key, task in record["tasks"].items():
        if "equity" not in task["tables"]:
            continue
        frame = service.table(record["run_id"], key, "equity").set_index("date")
        label = {"baseline": "持有基准", "custom": "自定义信号"}.get(
            key, key.replace("ma_", "MA ").replace("_", "/")
        )
        color = COLORS[len(rows) % len(COLORS)]
        rows.append((label, task["metrics"]))
        equity.add_trace(_line(label, frame.equity, color))
        drawdown.add_trace(_line(label, frame.drawdown, color))
        if "net_buy_hold_equity" in frame and len(rows) == 1:
            benchmark = _line("持有基准（费后）", frame.net_buy_hold_equity, charts.FLAT)
            benchmark.line.dash = "dot"
            equity.add_trace(benchmark)
            split = pd.Timestamp(frame.index[frame.segment.eq("OOS")][0])
    if not rows:
        return []
    note = "每日净值，初始值为 1"
    if split is not None:
        note += f" · 虚线标记样本外起点 {split:%Y-%m-%d}"
        for figure in (equity, drawdown):
            figure.add_vline(x=split, line_dash="dash", line_color=charts.FLAT)
    drawdown.update_yaxes(tickformat=".1%")
    if record["params"]["mode"] == "baseline":
        summary = _cards(rows[0][1], [
            ("累计收益", "total_return", ".2%"),
            ("年化波动", "ann_vol", ".2%"),
            ("最大回撤", "max_drawdown", ".2%"),
            ("交易日", "n_days", ".0f"),
        ])
    else:
        summary = _comparison(rows)
    return [
        summary,
        _chart("净值走势", equity, note),
        _chart("全期回撤", drawdown, "相对于截至当日历史净值峰值的跌幅"),
    ]


def _specialized(service: ResearchService, record: dict) -> list[Component]:
    """Render forecast diagnostics or the full-market event path.

    Args:
        service: Research artifact reader.
        record: Completed forecast or descriptive event study.

    Returns:
        Model or event KPIs and the corresponding evidence chart.
    """
    run_id = record["run_id"]
    if record["params"]["mode"] == "predict":
        metrics = record["tasks"]["predict"]["metrics"]
        folds = service.table(run_id, "predict", "folds")
        figure = go.Figure()
        for key, name, color in (
            ("accuracy", "模型准确率", charts.DOWN),
            ("baseline_accuracy", "基准准确率", charts.FLAT),
        ):
            figure.add_trace(go.Bar(
                name=name,
                x=[f"第 {int(i)} 折" for i in folds.fold],
                y=folds[key],
                marker_color=color,
            ))
        figure.update_yaxes(tickformat=".0%", range=[0, 1])
        return [
            _cards(metrics, [
                ("AUC", "auc", ".3f"),
                ("F1", "f1", ".3f"),
                ("准确率", "accuracy", ".2%"),
                ("最新上涨概率", "latest_proba_up", ".2%"),
            ]),
            _chart("时序验证", figure, "基准按训练集多数类别预测。最新概率尚无已实现标签。"),
        ]

    metrics = record["tasks"]["event"]["metrics"]
    curve = service.table(run_id, "event", "curve").set_index("relative_day")
    figure = go.Figure(_line("平均 CAR", curve.mean_car, charts.DOWN))
    figure.add_trace(go.Bar(
        name="平均 AR",
        x=curve.index,
        y=curve.mean_ar,
        marker_color=charts.FLAT,
    ))
    figure.update_xaxes(title_text="相对事件日（交易日）")
    figure.update_yaxes(tickformat=".1%")
    return [
        _cards(metrics, [
            ("纳入事件", "n_events", ",.0f"),
            ("候选事件", "n_candidates", ",.0f"),
            ("平均 CAR", "mean_car", ".2%"),
            ("事件日 AR", "event_day_ar", ".2%"),
        ]),
        _chart("异常收益路径", figure, "描述性 CAR · 基准为同行业可交易非 ST 股票，剔除事件股票自身。"),
    ]


def _evidence(record: dict) -> Component:
    """Bind a read-only follow-up to the experiment whose results are visible.

    Args:
        record: Completed run with an immutable ID and selected method.

    Returns:
        Evidence lookup panel with a method-specific, editable question.
    """
    mode = record["params"]["mode"]
    if mode.startswith("st_"):
        question = "有多少个完整 ST 事件？平均 CAR 是多少？"
        scope = "完整事件数、平均 CAR 与最后事件日"
    elif mode == "predict":
        question = "预测准确率及基准准确率是多少？"
        scope = "最新上涨概率、测试样本量、AUC、预测准确率与基准"
    else:
        question = "最大回撤发生在哪一天？"
        scope = "最大回撤与累计收益"
        if mode != "baseline":
            scope += "、Sharpe、交易次数与累计费用。可加“样本外”限定区间"

    run_id = record["run_id"]
    return html.Section(
        [
            html.H2("核对本次结果"),
            html.P(f"只查询已保存的结果，不会重新运行。可查{scope}。", className="note"),
            dcc.Store(id="rs-run-ref", data=run_id),
            html.Div([
                html.Label([
                    html.Span("核对问题", className="field-label"),
                    dcc.Input(
                        id="rs-question",
                        type="text",
                        value=question,
                        maxLength=300,
                    ),
                ], className="rs-field"),
                html.Button("核对结果", id="rs-check", className="rs-secondary"),
            ], className="rs-evidence-form"),
            html.Div(id="rs-answer", role="status"),
        ],
        className="panel",
        key=run_id,
    )


def result(service: ResearchService, record: dict) -> Component:
    """Display a single immutable run without mixing in pending editor changes.

    Args:
        service: API for stored research artifacts.
        record: Run state, logs and task summaries.

    Returns:
        Status, optional results and an auditable run history.
    """
    params = record["params"]
    status = record["status"]
    period = f"{params.get('start', '')} 至 {params.get('end', '')}"
    title = record.get("query") or "研究结果"
    origin = record.get("plan_mode", "表单")
    label = f"{STATUS.get(status, status)} · {period} · {origin} · {record['run_id'][:8]}"
    content = [panel(title, html.Div(label, className="rs-state"))]
    if status == "succeeded":
        content.append(_evidence(record))
        if params["mode"] in {"predict", "st_enter", "st_exit"}:
            content.extend(_specialized(service, record))
        else:
            content.extend(_returns(service, record))
        content.append(panel("研究报告", dcc.Markdown(record["report"], className="rs-report")))
    elif record.get("error"):
        content.append(html.P(str(record["error"]), className="empty", role="alert"))

    if record.get("review"):
        content.append(panel("审查意见", html.Ul([html.Li(str(item)) for item in record["review"]])))
    content.append(panel("执行记录", html.Ol([
        html.Li(str(item)) for item in record["log"]
    ], className="rs-steps")))
    return html.Div(content)
