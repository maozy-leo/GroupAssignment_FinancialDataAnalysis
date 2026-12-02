"""Views for the local stock research application."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import pandas as pd
from dash import dcc, html

from . import visuals

if TYPE_CHECKING:
    from .service import ResearchService


ROUTES = {
    "/": ("研究工作区", "方案与执行"),
    "/data": ("股票数据", "行情与覆盖"),
    "/signals": ("预测与信号", "估计与检验"),
    "/allocation": ("组合配置", "权重与风险"),
    "/backtest": ("策略回测", "成交与绩效"),
}
STATUS = {"completed": "已完成", "running": "计算中", "failed": "失败"}
COL_LABELS = {
    "date": "日期",
    "symbol": "股票",
    "name": "名称",
    "rows": "行情条数",
    "start": "起始日",
    "end": "截止日",
    "weight": "权重",
    "risk_contribution": "风险贡献",
    "value": "信号值",
    "quantity": "股数",
    "price": "成交价",
    "fee": "费用（元）",
    "signal_date": "信号日",
    "market_value": "市值",
    "strategy": "策略",
    "node_id": "结果节点",
    "total_return": "累计收益",
    "annual_volatility": "年化波动",
    "max_drawdown": "最大回撤",
    "sharpe": "Sharpe",
    "halted_sessions": "停牌日",
    "missing_sessions": "缺失日",
    "score": "选股分数",
    "gate_value": "门控值",
    "is_eligible": "满足条件",
    "cash_weight": "现金权重",
    "gross_exposure": "股票敞口",
    "target_turnover": "目标换手",
    "eligible_count": "通过筛选数",
    "selected_count": "入选数",
    "last_label_date": "最后标签日",
    "train_start": "训练起点",
    "train_end": "训练终点",
    "observations": "观测数",
}


def fid(name: str) -> dict[str, str]:
    return {"kind": "field", "key": name}


def button(label: str, action: str, secondary: bool = False) -> html.Button:
    return html.Button(
        label,
        id={"kind": "command", "action": action},
        n_clicks=0,
        className="btn secondary" if secondary else "btn",
    )


def field(label: str, control: Any) -> html.Label:
    return html.Label([html.Span(label), control], className="field")


def card(title: str, *children: Any, extra: Any = None) -> html.Div:
    return html.Div(
        [html.Div([html.H3(title), extra], className="card-head"), *children], className="card"
    )


def graph(figure: Any, graph_id: str | None = None) -> dcc.Graph:
    options = {"id": graph_id} if graph_id else {}
    return dcc.Graph(
        figure=figure,
        style={"height": f"{figure.layout.height or 310}px", "width": "100%"},
        config={
            "displaylogo": False,
            "responsive": True,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
        **options,
    )


def table(data: pd.DataFrame, count: int = 14) -> html.Div:
    """Render an evidence table with an explicit visible row count."""
    if data.empty:
        return html.P("该结果表当前为空。", className="empty-small")
    cols = list(data.columns)

    def cell(value: Any) -> str:
        if pd.isna(value):
            return "—"
        if isinstance(value, float):
            return f"{value:,.5g}"
        return str(value)

    return html.Div(
        [
            html.Div(
                html.Table(
                    [
                        html.Thead(html.Tr([html.Th(COL_LABELS.get(c, c)) for c in cols])),
                        html.Tbody(
                            [
                                html.Tr([html.Td(cell(v)) for v in row])
                                for row in data.head(count).itertuples(index=False, name=None)
                            ]
                        ),
                    ]
                ),
                className="scroll-table",
            ),
            html.Small(f"显示 {min(len(data), count)} / {len(data):,} 行", className="table-note"),
        ]
    )


def metrics(values: list[tuple[str, str]]) -> html.Div:
    return html.Div(
        [html.Div([html.Span(label), html.Strong(value)]) for label, value in values],
        className="kpis",
    )


def empty(message: str) -> html.Div:
    return html.Div([html.H3(message), dcc.Link("前往研究工作区 →", href="/")], className="empty")


def node_ids(run: dict, artifact: str) -> list[str]:
    """Find persisted nodes exposing a particular table."""
    return [n for n, names in run.get("artifacts", {}).items() if artifact in names]


def chain(run: dict, node_id: str) -> html.Div:
    """Render actual upstream ancestry, with direct links into module pages."""
    nodes = {n["id"]: n for n in run["plan"]["nodes"]}
    ordered: list[str] = []

    def visit(key: str) -> None:
        if key in ordered:
            return
        for parent in nodes.get(key, {}).get("inputs", {}).values():
            if isinstance(parent, str):
                visit(parent)
        ordered.append(key)

    visit(node_id)
    components = []
    links = {
        "market": "/data",
        "allocate": "/allocation",
        "strategy": "/allocation",
        "backtest": "/backtest",
        "compare": "/backtest",
    }
    for key in ordered:
        tool = nodes.get(key, {}).get("tool", "market")
        href = links.get(tool, "/signals") + "?node=" + quote(key)
        if tool == "market":
            href = "/data?snapshot=" + quote(run["snapshot_id"])
        components.append(dcc.Link(key, href=href, className="chip"))
    return html.Div([html.Span("依赖节点"), *components], className="lineage")


def node_screen(
    run: dict,
    kind: str,
    title: str,
    artifact: str,
    preferred: str | None = None,
) -> html.Div:
    """Select a compatible node and offer its result tables for export.

    Args:
        run: Completed manifest with output table names.
        kind: Routing key for signal, allocation or backtest controls.
        title: Human-readable module name.
        artifact: Output table required by this view.
        preferred: Optional node requested through the URL.

    Returns:
        Node selector, detail pane and experiment artifact explorer."""
    eligible = set(node_ids(run, artifact))
    nodes = [
        n["id"]
        for n in run["plan"]["nodes"]
        if n["id"] in eligible and (kind != "test" or n["tool"] == "backtest")
    ]
    if not nodes:
        return empty(f"当前运行没有{title}结果。")
    desired = (
        next(
            (
                n["inputs"]["signal"]
                for n in run["plan"]["nodes"]
                if n["tool"] == "evaluate" and n["inputs"].get("signal") in nodes
            ),
            nodes[0],
        )
        if kind == "signal"
        else nodes[0]
    )
    selected = preferred if preferred in nodes else desired
    return html.Div(
        [
            html.Div(
                [
                    field(
                        title + "节点",
                        dcc.Dropdown(
                            id=f"{kind}-node",
                            options=nodes,
                            value=selected,
                            clearable=False,
                        ),
                    )
                ],
                className="node-select",
            ),
            dcc.Loading(html.Div(id=f"{kind}-body"), delay_show=250),
            html.Details(
                [
                    html.Summary("研究产物与 CSV 导出"),
                    field(
                        "节点 / 结果表",
                        dcc.Dropdown(
                            id="export-ref",
                            options=[
                                {"label": f"{n} / {t}", "value": json.dumps([n, t])}
                                for n, ts in run["artifacts"].items()
                                for t in ts
                            ],
                            value=json.dumps([selected, artifact]),
                            clearable=False,
                        ),
                    ),
                    html.Div(id="export-preview"),
                    html.Button("导出完整 CSV", id="export-table", className="btn secondary"),
                ],
                className="catalog",
            ),
        ]
    )


def holdout_panel(run: dict, snapshot: dict) -> html.Details:
    """Build the forward-only experiment form using the parent's actual data coverage.

    Args:
        run: Selected completed parent experiment and its evaluation dates.
        snapshot: Immutable market vintage used by that parent.

    Returns:
        A panel with executable dates or an explanation when the vintage is exhausted.
    """
    earliest = (pd.Timestamp(run["end"]) + pd.Timedelta(days=1)).date().isoformat()
    last = snapshot["end"]
    contents = [
        html.Summary("锁定研究图做样本外检验"),
        html.P(
            f"父实验 {run['name']} 使用 {run['start']} 至 {run['end']} 的样本。此次检验沿用相同股票池、行情版本、研究图与参数。"
        ),
    ]
    if earliest >= last:
        contents.append(
            html.P(
                f"该版本的行情截至 {last}。可先在研究工作台缩短评估区间并运行，再对保留区间进行检验。"
            )
        )
    else:
        controls = []
        for key, label, selected in (
            ("start", "样本外起点", earliest),
            ("end", "样本外终点", last),
        ):
            controls.append(
                field(
                    label,
                    dcc.Input(
                        id=fid("holdout-" + key),
                        type="date",
                        value=selected,
                        min=earliest,
                        max=last,
                    ),
                )
            )
        controls.append(button("执行锁定方案", "holdout"))
        contents.append(html.Div(controls, className="inline-form"))
    return html.Details(contents, className="catalog")


def workspace(service: ResearchService, draft: dict, snaps: list[dict]) -> list:
    """Build an editable plan canvas from the session draft and market snapshots."""
    plan = draft["plan"]
    choices = [
        {
            "label": f"{s['start']} — {s['end']} · {len(s['symbols'])} 只 · {s['snapshot_id'][:12]}",
            "value": s["snapshot_id"],
        }
        for s in snaps
    ]
    source = draft.get("parent_run_id")
    plan_nodes = plan.get("nodes", [])
    return [
        html.Div(
            [
                card(
                    "研究问题",
                    dcc.Textarea(
                        id=fid("prompt"),
                        value=draft.get("prompt", ""),
                        placeholder="例如：预测未来收益，以波动率约束仓位，并与等权策略比较。",
                        className="prompt",
                    ),
                    html.Div(
                        [
                            html.Span("DeepSeek", className="llm"),
                            button("生成或修改方案", "suggest"),
                        ],
                        className="end-row",
                    ),
                ),
                card(
                    "行情与评估区间",
                    field(
                        "研究快照",
                        dcc.Dropdown(
                            id=fid("snapshot"),
                            options=choices,
                            value=draft.get("snapshot_id"),
                            clearable=False,
                        ),
                    ),
                    html.Div(
                        [
                            field(
                                "评估起点",
                                dcc.Input(id=fid("start"), type="date", value=draft.get("start")),
                            ),
                            field(
                                "评估终点",
                                dcc.Input(id=fid("end"), type="date", value=draft.get("end")),
                            ),
                        ],
                        className="two",
                    ),
                ),
            ],
            className="grid-main",
        ),
        card(
            "研究流程",
            html.Div(
                className="graph-frame", children=graph(visuals.plan_graph(plan), "plan-graph")
            ),
            html.Div(
                [
                    html.Span(f"{len(plan_nodes)} 个节点"),
                    html.Span(f"派生自 {source[:10]}" if source else "独立草稿"),
                ],
                className="plan-meta",
            ),
            extra=html.Span(plan.get("name", "研究草稿"), className="pill"),
        ),
        card(
            "方案编辑器",
            html.Details(
                [
                    html.Summary("查看与编辑节点 JSON"),
                    dcc.Textarea(
                        id=fid("plan"),
                        value=json.dumps(plan, ensure_ascii=False, indent=2),
                        className="code-edit",
                    ),
                ]
            ),
            html.Div(
                [button("保存到草稿", "save", True), button("执行研究", "execute")],
                className="actions",
            ),
        ),
        html.Details(
            [
                html.Summary("可调用工具与输入协议"),
                html.Pre(json.dumps(service.catalog(), ensure_ascii=False, indent=2)),
            ],
            className="catalog",
        ),
    ]


def data_page(service: ResearchService, snaps: list[dict], selected: str | None) -> list:
    """Offer independent market ingestion and a view of the selected frozen dataset."""
    universe = service.universe()
    options = [
        {"label": f"{item['symbol']}  {item.get('name', '')}", "value": item["symbol"]}
        for item in universe
    ]
    snap_ids = [s["snapshot_id"] for s in snaps]
    selected = selected if selected in snap_ids else (snap_ids[0] if snap_ids else None)
    return [
        card(
            "更新股票行情",
            html.Div(
                [
                    field(
                        "股票池",
                        dcc.Dropdown(
                            id=fid("symbols"),
                            options=options,
                            value=[o["value"] for o in options[:8]],
                            multi=True,
                        ),
                    ),
                    field(
                        "追加股票代码",
                        dcc.Input(
                            id=fid("custom"), placeholder="600900.SH, 000001.SZ", type="text"
                        ),
                    ),
                ],
                className="grid-main",
            ),
            html.Div(
                [
                    field(
                        "起始日期",
                        dcc.Input(type="date", id=fid("fetch-start"), value="2020-01-01"),
                    ),
                    field(
                        "截止日期",
                        dcc.Input(
                            type="date",
                            id=fid("fetch-end"),
                            value=pd.Timestamp.now(tz="Asia/Shanghai").date().isoformat(),
                        ),
                    ),
                    button("获取行情并创建快照", "refresh"),
                ],
                className="refresh-row",
            ),
        ),
        card(
            "已保存快照",
            field(
                "选择数据版本",
                dcc.Dropdown(
                    id="data-snap",
                    options=[
                        {
                            "label": f"{s['snapshot_id']} · {s['start']} — {s['end']}",
                            "value": s["snapshot_id"],
                        }
                        for s in snaps
                    ],
                    value=selected,
                    clearable=False,
                ),
            ),
        ),
        button("使用所选快照创建研究", "use-snapshot", True),
        dcc.Loading(html.Div(id="data-body"), delay_show=200),
    ]


def data_body(service: ResearchService, snap: str) -> list:
    """Describe observed stock coverage and show rebased prices and return correlations.

    Args:
        service: Workspace holding the immutable source observations.
        snap: Identifier of the selected real-market vintage.

    Returns:
        Coverage and quality indicators and price-level and daily-return charts."""
    info = service.snapshot(snap)
    prices = service.prices(snap)
    close = prices.divide(
        prices.apply(
            lambda series: series.dropna().iloc[0] if series.notna().any() else float("nan")
        )
    )
    normalized = (
        close.rename_axis("date")
        .reset_index()
        .melt(id_vars="date", var_name="symbol", value_name="nav")
    )
    return [
        metrics(
            [
                ("股票", str(len(info["symbols"]))),
                ("交易日", f"{info['session_count']:,}"),
                ("行情记录", f"{info['row_count']:,}"),
                ("行情来源", str(info["source"])),
            ]
        ),
        html.Div(
            [
                card(
                    "股票价格走势",
                    graph(visuals.line_chart(normalized, "nav", "symbol")),
                    extra=html.Small("各股首个有效收盘 = 1"),
                ),
                card("日收益相关性", graph(visuals.correlation_chart(prices))),
            ],
            className="grid-main",
        ),
        card(
            "股票覆盖",
            table(pd.DataFrame(info["coverage"])),
            extra=html.Span(info.get("price_basis", ""), className="pill"),
        ),
        html.Details(
            [
                html.Summary("快照来源与质量记录"),
                html.Pre(
                    json.dumps(
                        info,
                        ensure_ascii=False,
                        indent=2,
                        default=str,
                    )
                ),
            ],
            className="catalog",
        ),
    ]


def signal_body(service: ResearchService, run: dict, key: str) -> list:
    """Show a signal's dated scores, latest cross-section and linked study actions.

    Args:
        service: Persistent research workspace.
        run: Run whose outputs supply every displayed statistic.
        key: Node ID with a signals table.

    Returns:
        Signal charts, learning diagnostics when available, and portfolio branching controls."""
    signal = service.table(run["run_id"], key, "signals")
    if signal.empty:
        return [empty("所选信号没有可用观测。")]
    scores = signal[signal["value"].notna()].copy()
    if scores.empty:
        return [empty("当前区间尚无有效信号。")]
    last = scores["date"].max()
    cross = scores[scores["date"] == last].sort_values("value", ascending=False)
    learning = []
    if {"fits", "importance"} <= set(run["artifacts"].get(key, [])):
        records = service.table(run["run_id"], key, "fits").sort_values("date", ascending=False)
        importance = service.table(run["run_id"], key, "importance")
        learning.append(
            html.Div(
                [
                    card("滚动训练记录", table(records, 10)),
                    card(
                        "各期特征贡献",
                        graph(visuals.line_chart(importance, "value", "feature")),
                        extra=html.Small(
                            "标准化回归系数"
                            if "coefficient" in str(importance["statistic"].iloc[0])
                            else "树模型特征重要度"
                        ),
                    ),
                ],
                className="grid-even",
            )
        )
    return [
        chain(run, key),
        metrics(
            [
                ("最新观测", str(last)[:10]),
                ("当期股票", str(len(cross))),
                ("有效信号", f"{len(scores):,}"),
                ("当期中位数", f"{cross['value'].median():.4g}"),
            ]
        ),
        html.Div(
            [
                card(
                    "截面信号热图",
                    graph(visuals.signal_heatmap(scores)),
                    extra=html.Small("最近 100 个信号日"),
                ),
                card("最新信号排序", table(cross[["symbol", "value"]], 12)),
            ],
            className="grid-main",
        ),
        card("信号时间序列", graph(visuals.line_chart(scores, "value", "symbol"))),
        *learning,
        card(
            "由信号生成策略",
            html.Div(
                [
                    field(
                        "作为组合输入",
                        dcc.Dropdown(
                            id=fid("signal-role"),
                            options=[
                                {"label": "预期收益排序", "value": "alpha"},
                                {"label": "风险预测", "value": "risk"},
                                {"label": "规则策略的选股分数", "value": "score"},
                            ],
                            value="alpha",
                            clearable=False,
                        ),
                    ),
                    button("派生组合与回测方案", "use-signal"),
                ],
                className="inline-form",
            ),
        ),
    ]


def allocation_body(service: ResearchService, run: dict, key: str) -> list:
    """Inspect optimizer and rule-based targets alongside their actual downstream ledgers.

    Args:
        service: Repository of persisted study tables.
        run: Active experiment manifest with node dependencies and output table names.
        key: Allocation or rules node supplying target weights.

    Returns:
        Target holdings, dated weights, sample NAV and available risk diagnostics.
    """
    rid = run["run_id"]
    weights = service.table(rid, key, "weights")
    if weights.empty:
        return [empty("当前组合没有目标仓位。")]
    dates = sorted(weights["date"].astype(str).unique())
    by_date = weights[weights["date"].astype(str) == dates[-1]]
    linked = [
        n["id"]
        for n in run["plan"]["nodes"]
        if n["tool"] == "backtest"
        and n["inputs"].get("weights") == key
        and "nav" in run["artifacts"].get(n["id"], [])
    ]
    figures = [
        card("目标权重变化", graph(visuals.weight_chart(weights)), extra=html.Small("按决策日"))
    ]
    if linked:
        result = pd.concat(
            [service.table(rid, node, "nav").assign(strategy=node) for node in linked],
            ignore_index=True,
        )
        figures.append(
            card(
                "样本期组合净值",
                graph(visuals.line_chart(result, "nav", "strategy")),
                extra=dcc.Link("查看回测 →", href="/backtest?node=" + quote(linked[0])),
            )
        )
    else:
        figures.append(
            card(
                "样本期组合净值",
                html.P("为这些目标仓位接入成交回测后可查看净值。"),
                button("添加回测节点", "use-weights"),
            )
        )
    additional = []
    if {"frontier", "covariance", "diagnostics"} <= set(run["artifacts"].get(key, [])):
        additional.append(
            html.Div(
                [
                    card(
                        "期末有效前沿",
                        graph(
                            visuals.frontier_chart(
                                service.table(rid, key, "frontier"),
                                service.table(rid, key, "diagnostics"),
                            )
                        ),
                    ),
                    card(
                        "期末预测相关矩阵",
                        graph(
                            visuals.conditional_correlation(service.table(rid, key, "covariance"))
                        ),
                    ),
                ],
                className="grid-even",
            )
        )
    if "decisions" in run["artifacts"].get(key, []):
        diagnostics = service.table(rid, key, "diagnostics")
        exposure = diagnostics.melt(
            id_vars="date",
            value_vars=["gross_exposure", "cash_weight"],
            var_name="position",
            value_name="share",
        )
        exposure["position"] = exposure["position"].map(COL_LABELS)
        additional.append(
            card(
                "股票与现金敞口",
                graph(
                    visuals.line_chart(
                        exposure,
                        "share",
                        "position",
                        True,
                    )
                ),
            )
        )
    date_options = [{"label": day[:10], "value": day} for day in reversed(dates)]
    producer = next(node for node in run["plan"]["nodes"] if node["id"] == key)
    mode = (
        [
            html.P(
                "规则策略根据选股分数和门控条件生成目标仓位，剩余权重保留为现金。",
                className="tool-description",
            )
        ]
        if producer["tool"] == "strategy"
        else []
    )
    return [
        chain(run, key),
        *mode,
        metrics(
            [
                ("权重决策日", str(len(dates))),
                ("最新决策日", dates[-1][:10]),
                ("最新持股数", str(int((by_date["weight"] > 1e-8).sum()))),
                ("最大目标仓位", f"{by_date['weight'].max():.1%}"),
            ]
        ),
        html.Div(figures, className="grid-even"),
        card(
            "决策截面",
            field(
                "查看决策日",
                dcc.Dropdown(
                    id="alloc-date",
                    options=date_options,
                    value=dates[-1],
                    clearable=False,
                ),
            ),
            html.Div(id="alloc-cross"),
        ),
        *additional,
        *([button("基于此权重派生回测", "use-weights")] if linked else []),
    ]


def backtest_body(service: ResearchService, run: dict, key: str) -> list:
    """Compare strategies executed in the same research window and inspect trades.

    Args:
        service: Workspace containing dated orders, positions and strategy ledgers.
        run: Experiment owning the active strategy.
        key: Actual backtest node to inspect.

    Returns:
        Equity curves, drawdowns, trading costs, trades and comparable studies."""
    rid = run["run_id"]
    nav = service.table(rid, key, "nav")
    m = service.table(rid, key, "metrics").iloc[0]
    branches = [
        n["id"]
        for n in run["plan"]["nodes"]
        if n["tool"] == "backtest" and "nav" in run["artifacts"].get(n["id"], [])
    ]
    paths = pd.concat(
        [service.table(rid, b, "nav").assign(strategy=b) for b in branches], ignore_index=True
    )
    compare = pd.concat(
        [service.table(rid, b, "metrics").assign(strategy=b) for b in branches], ignore_index=True
    )
    trade = service.table(rid, key, "trades").sort_values("date", ascending=False)
    opts = [
        {"label": f"{s['name']} · {s['run_id'][:8]}", "value": s["run_id"]}
        for s in service.history()
        if s["run_id"] != rid
        and s["status"] == "completed"
        and all(s[k] == run[k] for k in ("snapshot_id", "start", "end"))
    ]
    return [
        chain(run, key),
        metrics(
            [
                ("累计收益", f"{m['total_return']:.2%}"),
                ("年化波动", f"{m['annual_volatility']:.2%}"),
                ("最大回撤", f"{m['max_drawdown']:.2%}"),
                ("Sharpe", f"{m['sharpe']:.3f}" if pd.notna(m.get("sharpe")) else "—"),
            ]
        ),
        html.Div(
            [
                card("样本净值对照", graph(visuals.line_chart(paths, "nav", "strategy"))),
                card(
                    "历史回撤",
                    graph(
                        visuals.line_chart(
                            paths,
                            "drawdown",
                            "strategy",
                            True,
                        )
                    ),
                ),
            ],
            className="grid-even",
        ),
        card("分支绩效", table(compare[["strategy", *[c for c in compare if c != "strategy"]]])),
        html.Div(
            [
                card("换手与交易成本", graph(visuals.turnover_cost(nav))),
                card("最近成交", table(trade, 10)),
            ],
            className="grid-main",
        ),
        card(
            "跨运行实验比较",
            field(
                "历史研究",
                dcc.Dropdown(
                    id="compare-run", options=opts, placeholder="选择相同快照和区间的运行"
                ),
            ),
            html.Div(id="cross-runs"),
        ),
    ]


def signal_validation(service: ResearchService, run: dict, key: str) -> list:
    """Show only validations of the signal selected in this run."""
    views = []
    for node in run["plan"]["nodes"]:
        if node["tool"] != "evaluate" or node["inputs"].get("signal") != key:
            continue
        eval_id = node["id"]
        if "ic" not in run["artifacts"].get(eval_id, []):
            continue
        ic = service.table(run["run_id"], eval_id, "ic")
        groups = service.table(run["run_id"], eval_id, "quantiles")
        views.append(
            html.Div(
                [
                    card(
                        "截面 Rank IC",
                        graph(visuals.line_chart(ic, "rank_ic")),
                        extra=html.Small(eval_id),
                    ),
                    card(
                        "分组未来收益",
                        graph(
                            visuals.line_chart(
                                groups,
                                "forward_return",
                                "group",
                                True,
                            )
                        ),
                    ),
                ],
                className="grid-even",
            )
        )
    return views
