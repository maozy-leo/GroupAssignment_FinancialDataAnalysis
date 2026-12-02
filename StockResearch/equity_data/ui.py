"""Warehouse coverage, daily capital, and saved source checks for the data center."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo
from urllib.parse import urlencode

from dash import Dash, Input, Output, ctx, dcc, html
from plotly import graph_objects as go

from .. import views
from .api import register_api
from .audit import AuditLog
from .coverage import coverage as measure_coverage
from .store import EquityStore
from .query import CapitalResearch

if TYPE_CHECKING:
    from ..service import ResearchService


def section(service: ResearchService, query: dict[str, str] | None = None) -> html.Div:
    """Render local capital coverage and a reconciliation action linked to the chosen date.

    Args:
        service: Research workspace currently shown in the data center.
        query: Optional date and symbol selected through a stock research deep link.

    Returns:
        Data-center card with coverage, stock lookup and date-specific source audits.
    """
    selection = query or {}
    latest = selection.get("date") or EquityStore(service.directory).status()["end"]
    return views.card(
        "每日股本与市值",
        html.P(
            "东方财富股数以股计，市值以人民币元计。选择日期可对照 BaoStock 行情、估值和已归档的腾讯收盘股本与市值。"
        ),
        html.Div(id="equity-coverage"),
        html.Details(
            [
                html.Summary("查看历史股本与市值可用率"),
                html.Button("核算归档区间", id="equity-count-usable", className="btn secondary"),
                dcc.Loading(html.Div(id="equity-usable", role="status")),
            ],
            className="catalog",
        ),
        html.Div(
            [
                views.field(
                    "交易日期",
                    dcc.Input(
                        id="equity-date",
                        type="date",
                        value=latest or datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat(),
                    ),
                ),
                views.field(
                    "股票代码",
                    dcc.Input(
                        id="equity-symbol",
                        placeholder="600036.SH",
                        value=selection.get("symbol") or "600036.SH",
                        debounce=True,
                    ),
                ),
                html.Button("运行跨来源校验", id="equity-audit", className="btn secondary"),
            ],
            className="parameter-grid",
        ),
        html.Div(id="equity-quote"),
        dcc.Loading(html.Div(id="equity-audit-result", role="status")),
    )


def audit_panel(audits: AuditLog, report: dict) -> list:
    """Render rule coverage and genuine discrepancies, distinguishing identity checks.

    Args:
        audits: Saved immutable reconciliation log.
        report: Audit summary with sample universe and per-rule counts.

    Returns:
        Stacked coverage chart and a bounded discrepancy drilldown.
    """
    checks = report["checks"]
    chart = go.Figure()
    types = {
        "cross_source": "双源对照",
        "mixed_source": "换手率复核",
        "source_identity": "同源恒等式",
    }
    labels = [f"{rule['label']} · {types[rule['kind']]}" for rule in checks]
    for field, name, color in [
        ("matched", "容差内", "#34867b"),
        ("differences", "差异", "#c65a4f"),
        ("unavailable", "不可比", "#ced5d8"),
    ]:
        chart.add_bar(
            name=name,
            y=labels,
            x=[rule[field] for rule in checks],
            orientation="h",
            marker_color=color,
            hovertemplate="%{y}<br>%{x:,} 只<extra>%{fullData.name}</extra>",
        )
    chart.update_layout(
        barmode="stack",
        height=385,
        template="plotly_white",
        margin=dict(
            l=10,
            r=10,
            t=30,
            b=20,
        ),
        yaxis=dict(autorange="reversed", automargin=True),
        xaxis_title="当日沪深 A 股数量",
        legend=dict(orientation="h", y=1.15, x=0),
        showlegend=True,
    )
    page = audits.details(
        report["id"],
        "difference",
        12,
        0,
    )
    children = [
        html.Small(
            f"{report['date']} · 股票池 {report['expected']:,} 只 · 东方财富 {report['capital_rows']:,} 条 · "
            f"BaoStock 日线 {report['local_bar_rows']:,} 条 · 腾讯收盘快照 {report.get('tencent_rows', 0):,} 条 · 校验于 {report['created_at'][:19].replace('T', ' ')} UTC"
        ),
        dcc.Graph(figure=chart, config={"displayModeBar": False}),
        html.Details(
            [
                html.Summary("校验口径与容差"),
                html.Ul(
                    [
                        html.Li(
                            f"{rule['label']}：{rule['observed']} 对照 {rule['reference']}。容差取 "
                            f"{rule['absolute_tolerance']:g} {rule['unit']} 与参考值绝对值的 {rule['relative_tolerance']:.5g} 倍中较大者。"
                        )
                        for rule in checks
                    ]
                ),
            ]
        ),
    ]
    if page["total"]:
        by_key = {rule["key"]: rule for rule in checks}
        children.append(
            html.Details(
                [
                    html.Summary(
                        f"查看差异样本（{min(12, page['total'])} / {page['total']:,} 条）"
                    ),
                    html.Ul(
                        [
                            html.Li(
                                f"{row['symbol']} · {by_key[row['field']]['label']} · 观察 {row['observed']:.6g}，"
                                f"参考 {row['reference']:.6g}，差额 {row['delta']:.6g}"
                            )
                            for row in page["issues"]
                        ]
                    ),
                ]
            )
        )
    return children


def register(app: Dash, service: ResearchService) -> None:
    """Register the share-capital API and data center callbacks in the active workspace.

    Args:
        app: Dash application owning the Flask server.
        service: Workspace shared with all other modules.
    """
    store = EquityStore(service.directory)
    audits = AuditLog(store)
    register_api(app.server, store, audits)

    @app.callback(Output("equity-coverage", "children"), Input("hub-tick", "n_intervals"))
    def coverage(_tick: int) -> html.Div:
        receipt = store.status()
        target = receipt["backfill"]
        sessions = (
            f"{target['examined_sessions']:,} / {target['sessions']:,}"
            if target
            else f"{receipt['sessions']:,}"
        )
        return views.metrics(
            [
                ("已取交易日", sessions),
                ("股本与市值记录", f"{receipt['rows']:,}"),
                ("已取日期原表缺行", f"{receipt['source_missing']:,}"),
                ("最近交易日", receipt["end"] or "—"),
            ]
        )

    @app.callback(
        Output("equity-usable", "children"),
        Input("equity-count-usable", "n_clicks"),
        prevent_initial_call=True,
    )
    def usable_coverage(_clicks: int) -> list:
        """Measure the current source and disclosure coverage when requested by the reader."""
        status = store.status()
        if not status["start"]:
            return [html.P("尚无已归档的股本交易日。")]
        counts = measure_coverage(store, status["start"], status["end"])
        expected = counts["expected_stock_days_on_examined_dates"]
        figure = go.Figure()
        for title, keys, color in (
            ("日频原表", ("published_with_both_shares", "published_with_both_caps"), "#24645a"),
            ("公告补充", ("disclosure_with_both_shares", "disclosure_with_both_caps"), "#8db3a3"),
            ("缺失", ("remaining_both_shares", "remaining_both_caps"), "#be7c62"),
        ):
            figure.add_bar(
                name=title,
                x=[counts[key] for key in keys],
                y=["股本", "市值"],
                orientation="h",
                marker_color=color,
                hovertemplate=title + " · %{y}<br>%{x:,} 个股票日<extra></extra>",
            )
        figure.update_layout(
            barmode="stack",
            height=215,
            margin={"l": 55, "r": 20, "t": 10, "b": 50},
            legend={"orientation": "h"},
            xaxis_title="股票日",
        )
        return [
            html.P(
                f"{status['start']} 至 {status['end']}，已核算 {counts['examined_sessions']:,}"
                f" 个交易日，应有 {expected:,} 个股票日。股本和市值均要求总量、流通 A 股量两项齐备。"
            ),
            views.graph(figure),
            html.P(
                f"股本仍缺 {counts['remaining_both_shares']:,} 个股票日，"
                f"市值仍缺 {counts['remaining_both_caps']:,} 个股票日。"
            ),
        ]

    @app.callback(
        Output("equity-quote", "children"),
        Input("equity-date", "value"),
        Input("equity-symbol", "value"),
        Input("hub-tick", "n_intervals"),
    )
    def quote(day: str | None, symbol: str | None, _tick: int) -> list | str:
        if not day:
            return "请选择交易日期。"
        try:
            receipt = store.receipt(day)
        except ValueError:
            return "请选择有效的交易日期。"
        if not receipt:
            return f"{day} 尚无已发布的股本与市值记录。"
        prefix = f"{day} · 已取 {receipt['observed']:,} / {receipt['expected']:,} 只。"
        if not symbol or not symbol.strip():
            return prefix
        try:
            rows = CapitalResearch(store).page(
                day,
                day,
                [symbol.upper().strip()],
                "with_disclosures",
                1,
                0,
            )["rows"]
        except ValueError as error:
            return str(error)
        if not rows:
            return f"{prefix}　未查询到该只股票的记录。"
        single = rows[0]
        if single["observation_basis"] == "disclosure":
            prefix += (
                f"　股本来自 {single['notice_date']} 公告（{single['effective_date']} 生效），"
                f"市值依据 {single['price_source'] or '缺失'} 当日不复权收盘价，缺价时留空。"
            )
        else:
            prefix += "　东方财富交易日日频原值。"

        fields = [
            ("总股本（亿股）", "total_shares"),
            ("流通 A 股（亿股）", "circulating_a_shares"),
            ("总市值（亿元）", "total_market_cap"),
            ("流通 A 股市值（亿元）", "circulating_a_market_cap"),
        ]
        url = "/api/v1/equity-data/export.csv?" + urlencode(
            {
                "symbol": symbol.upper().strip(),
                "start": "2020-01-01",
                "end": day,
                "basis": "with_disclosures",
            }
        )
        return [
            html.Small(prefix),
            html.A("下载该股截至所选日期的历史 CSV", href=url, className="text-link"),
            views.metrics(
                [
                    (
                        label,
                        f"{single[key] / 1e8:,.4f}" if single[key] is not None else "—",
                    )
                    for label, key in fields
                ]
            ),
        ]

    @app.callback(
        Output("equity-audit-result", "children"),
        Input("equity-date", "value"),
        Input("equity-audit", "n_clicks"),
    )
    def review(day: str | None, clicks: int | None) -> list | str:
        if not day:
            return ""
        try:
            report = (
                audits.run(day)
                if ctx.triggered_id == "equity-audit" and clicks
                else audits.latest(day)
            )
        except ValueError as error:
            return str(error)
        return audit_panel(audits, report) if report else "所选日期尚无校验记录。"
