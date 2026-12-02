"""User-facing conversations, research results, and stock factor catalog pages."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from dash import dcc, html
import pandas as pd
import plotly.graph_objects as go

from . import views, visuals

if TYPE_CHECKING:
    from ..service import ResearchService


IDEAS = {
    "factor": (
        "因子检验",
        "动量因子能预测未来收益吗？",
        "检验股票池20日动量预测未来5日收益的能力，展示每日 Rank IC 和分组收益。",
    ),
    "portfolio": (
        "组合对照",
        "风险平价能降低组合回撤吗？",
        "比较月度风险平价和等权股票组合，保持相同交易成本，分析净值与最大回撤。",
    ),
    "forecast": (
        "模型研究",
        "滚动预测比简单排名好吗？",
        "比较滚动岭回归和动量排名的预测能力。使用相同的股票池和评估期，展示五日 Rank IC。",
    ),
}
STATUS = {
    "draft": "待提问",
    "planned": "待运行",
    "completed": "已完成",
    "busy": "处理中",
    "failed": "失败",
}
INSPECTORS = [
    ("/signals", "预测与信号", "signals"),
    ("/allocation", "组合与权重", "weights"),
    ("/backtest", "回测与成交", "nav"),
]


def href(path: str, **parameters: Any) -> str:
    """Build a shareable page address with explicit scope."""
    query = urlencode({k: v for k, v in parameters.items() if v is not None})
    return path + ("?" + query if query else "")


def composer(snaps: list[dict], study: dict, query: dict[str, str]) -> html.Div:
    """Show the question composer with an optional explicit data scope.

    Args:
        snaps: Real stock market snapshot manifests.
        study: Current conversation or an empty dictionary for a fresh question.
        query: Navigation parameters for a suggested question or snapshot.

    Returns:
        One text input and optional market/date controls.
    """
    chosen = query.get("snapshot") or study.get("snapshot_id")
    snap = next((s for s in snaps if s["snapshot_id"] == chosen), {})
    end = study.get("end") or snap.get("end")
    start = study.get("start")
    if not start and end:
        start = max(
            snap.get("start") or end, str((pd.Timestamp(end) - pd.DateOffset(years=2)).date())
        )
    options = [
        {
            "label": f"{len(s['symbols'])} 只股票 · {s['start']} 至 {s['end']} · {s['snapshot_id'][-6:]}",
            "value": s["snapshot_id"],
        }
        for s in snaps
    ]
    scope = html.Details(
        [
            html.Summary(
                f"研究范围 · {len(snap['symbols'])} 只股票" if snap else "研究范围 · 按问题获取行情"
            ),
            views.field(
                "行情版本",
                dcc.Dropdown(
                    id=views.fid("snapshot"),
                    options=options,
                    value=chosen,
                    clearable=True,
                ),
            ),
            html.Div(
                [
                    views.field(
                        "评估起点", dcc.Input(type="date", id=views.fid("start"), value=start)
                    ),
                    views.field("评估终点", dcc.Input(type="date", id=views.fid("end"), value=end)),
                ],
                className="two",
            ),
        ],
        className="scope",
    )
    follow = bool(study.get("messages"))
    pinned = query.get("factor_key") and query.get("factor_snapshot")
    prompt = query.get("prompt", "")
    if query.get("idea") in IDEAS:
        prompt = IDEAS[query["idea"]][2]
    from ..skills.ui import selector

    pinned_skills = [query["skill"]] if query.get("skill") else study.get("selected_skills", [])
    return html.Div(
        [
            html.Label(
                "继续研究" if follow else "提出研究问题",
                htmlFor="question-input",
                className="input-label",
            ),
            *([html.Small(f"已选因子版本　{query['factor_key']} · {pinned}")] if pinned else []),
            selector(pinned_skills),
            dcc.Textarea(
                id="question-input",
                value=prompt,
                className="question",
                maxLength=8000,
                placeholder=(
                    "询问结果、调整假设，或提出新的对照…"
                    if follow
                    else "例如：月度风险平价组合比等权组合更抗跌吗？"
                ),
            ),
            html.Div(
                [scope, views.button("发送问题  ↗" if follow else "生成研究方案  ↗", "send")],
                className="composer-foot",
            ),
        ],
        className="composer",
    )


def history_rows(entries: list[dict], maximum: int = 8) -> list:
    """List persistent research conversations and experiments by timestamp."""
    rows = []
    for item in entries[:maximum]:
        chat = bool(item.get("session_id"))
        url = (
            href("/", session=item["session_id"]) if chat else href("/results", run=item["run_id"])
        )
        timestamp = pd.Timestamp(item.get("updated_at") or item["created_at"])
        if timestamp.tz is not None:
            timestamp = timestamp.tz_convert("Asia/Shanghai")
        rows.append(
            dcc.Link(
                [
                    html.Span("◇" if chat else "▤", className="record-icon"),
                    html.Div(
                        [
                            html.Strong(item.get("title") or item.get("name") or "新研究"),
                            html.Small(
                                "研究对话"
                                if chat
                                else f"{item.get('start', '')} — {item.get('end', '')}"
                            ),
                        ]
                    ),
                    html.Time(timestamp.strftime("%m/%d %H:%M")),
                    html.Span(STATUS.get(item.get("status"), ""), className="state-tag"),
                    html.B("↗", className="arrow"),
                ],
                href=url,
                className="record",
            )
        )
    return rows or [html.P("这里会保留你的研究会话和运行结果。", className="muted")]


def market_tile(service: ResearchService, snap: dict | None) -> html.Aside:
    """Display the selected pool's rolling equal-weight cumulative simple return."""
    if not snap:
        return html.Aside(
            [
                html.H3("股票行情"),
                html.P("研究时可联网获取行情，也可先设置股票池。"),
                dcc.Link("打开数据中心 →", href="/data"),
            ],
            className="market-tile",
        )
    prices = service.prices(snap["snapshot_id"]).tail(61)
    daily = prices.pct_change(fill_method=None).mean(axis=1).dropna()
    levels = pd.concat([pd.Series([1.0], index=prices.index[:1]), (1 + daily).cumprod()])
    spark = go.Figure(
        go.Scatter(
            x=levels.index,
            y=levels,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(153,210,197,.12)",
            line={"color": "#a6e1c8", "width": 2.5},
            hovertemplate="%{x|%Y-%m-%d}　%{y:.4f}<extra></extra>",
        )
    )
    spread = max(float(levels.max() - levels.min()), 0.015)
    spark.update_yaxes(
        visible=False,
        range=[float(levels.min()) - 0.15 * spread, float(levels.max()) + 0.16 * spread],
    )
    spark.update_xaxes(visible=False)
    spark.update_layout(
        height=82,
        margin={"l": 0, "r": 0, "b": 0, "t": 1},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return html.Aside(
        [
            html.Div(
                [
                    html.Span("当前股票池"),
                    dcc.Link("查看行情 ↗", href=href("/data", snapshot=snap["snapshot_id"])),
                ],
                className="tile-head",
            ),
            html.H3(f"{len(snap['symbols'])} 只沪深股票"),
            html.Span(f"{snap['source']} · 截至 {snap['end']}", className="tile-date"),
            dcc.Graph(
                figure=spark,
                config={"displayModeBar": False, "responsive": True},
                style={"height": "82px"},
            ),
            html.Div(
                [
                    html.Span(f"近 {len(daily)} 日等权收益"),
                    html.Strong(f"{levels.iloc[-1] - 1:+.2%}"),
                ],
                className="tile-foot",
            ),
        ],
        className="market-tile",
    )


def landing(service: ResearchService, query: dict[str, str]) -> list:
    """Present an obvious first action, genuine market context and recent work."""
    snaps = service.snapshots()
    selected = next(
        (s for s in snaps if s["snapshot_id"] == query.get("snapshot")), snaps[0] if snaps else None
    )
    sessions = service.sessions()
    runs = [r for r in service.history() if r["status"] == "completed"]
    return [
        html.Div(
            [html.H1("研究工作台"), html.P("提出一个关于股票的问题，和研究 Agent 一起检验。")],
            className="heading",
        ),
        html.Div(
            [composer(snaps, {}, query), market_tile(service, selected)], className="launch-grid"
        ),
        html.H2("从一个问题开始", className="section-title"),
        html.Div(
            [
                dcc.Link(
                    [html.Span(label, className="idea-type"), html.Strong(title), html.B("↗")],
                    href=href("/", idea=key, snapshot=query.get("snapshot")),
                    className="idea",
                )
                for key, (label, title, _) in IDEAS.items()
            ],
            className="ideas",
        ),
        html.Div(
            [html.H2("最近研究"), dcc.Link("全部历史 →", href="/history")], className="section-row"
        ),
        html.Div(history_rows([*sessions[:3], *runs], 4), className="record-list"),
    ]


def _text(value: Any) -> str:
    if isinstance(value, dict):
        return " · ".join(str(v) for v in value.values() if isinstance(v, str))
    return str(value)


def plan_panel(study: dict) -> html.Section:
    """Explain the pending checks and assumptions before running a proposed graph."""
    plan = study["plan"]
    brief = study.get("brief") or {}
    steps = brief.get("steps") or list(
        dict.fromkeys(visuals.TOOL_LABELS.get(n["tool"], n["tool"]) for n in plan["nodes"])
    )
    assumptions = brief.get("assumptions") or []
    scope = study.get("market_request") or {}
    symbols = scope.get("symbols", [])
    checks = brief.get("ranking_rules") or []
    done = study.get("executed_revision") == study.get("plan_revision") and bool(
        study.get("run_id")
    )
    skills = study.get("skills") or brief.get("skills") or []
    return html.Section(
        [
            html.Div(
                [
                    html.Span("研究方案", className="input-label"),
                    html.Span("已执行" if done else "待确认", className="state-tag"),
                ],
                className="section-row",
            ),
            html.H2(plan["name"]),
            html.P(brief.get("objective", "")),
            html.Div(
                [
                    html.Div(
                        [
                            html.Strong("评估区间"),
                            html.Span(
                                f"{study.get('start') or '待定'} — {study.get('end') or '待定'}"
                            ),
                        ]
                    ),
                    *(
                        [
                            html.Div(
                                [
                                    html.Strong(f"股票池 · {len(symbols)} 只"),
                                    html.Span("　".join(symbols)),
                                ]
                            )
                        ]
                        if symbols
                        else []
                    ),
                    *(
                        [
                            html.Div([html.Strong("选股方向"), html.Span(_text(rule))])
                            for rule in checks
                        ]
                    ),
                ],
                className="plan-checks",
            ),
            html.Ol([html.Li(_text(x)) for x in steps], className="steps"),
            *(
                [
                    html.Details(
                        [
                            html.Summary("研究假设与约束"),
                            html.Ul([html.Li(_text(x)) for x in assumptions]),
                        ],
                        open=True,
                    )
                ]
                if assumptions
                else []
            ),
            html.Details(
                [
                    html.Summary("技能、研究图与工具参数"),
                    html.P(
                        " · ".join(
                            str(s.get("title") or s.get("name")) if isinstance(s, dict) else str(s)
                            for s in skills
                        )
                    ),
                    views.graph(visuals.plan_graph(plan)),
                    html.Pre(json.dumps(plan, ensure_ascii=False, indent=2)),
                ],
                className="technical",
            ),
            *([] if done else [views.button("运行这份方案  →", "execute")]),
        ],
        className="plan-panel",
    )


def inspector_links(run: dict) -> html.Nav:
    """Link to model, portfolio and execution screens that have actual artifacts."""
    return html.Nav(
        [
            dcc.Link(title + "  ↗", href=href(path, run=run["run_id"]), className="inspect-link")
            for path, title, table in INSPECTORS
            if views.node_ids(run, table)
        ],
        className="inspect-links",
    )


def results(
    service: ResearchService, run: dict, show_experiment_link: bool = False
) -> html.Section:
    """Display the run's strategy NAVs or available factor evidence and deep links."""
    rid = run["run_id"]
    ledgers = [
        n["id"]
        for n in run["plan"]["nodes"]
        if n["tool"] == "backtest" and "nav" in run["artifacts"].get(n["id"], [])
    ]
    body = [
        html.Div(
            [
                html.Span("研究结果", className="input-label"),
                html.Small(f"{run['start']} — {run['end']}"),
                *(
                    [dcc.Link("完整实验 ↗", href=href("/results", run=rid))]
                    if show_experiment_link
                    else []
                ),
            ],
            className="section-row",
        )
    ]
    for node in views.node_ids(run, "stationarity"):
        tests = service.table(rid, node, "stationarity")
        body.append(
            views.card(
                "期末平稳性检验",
                views.table(tests, 25),
                extra=html.Small("ADF 原假设为存在单位根，KPSS 原假设为水平平稳。"),
            )
        )
    if ledgers:
        nav = pd.concat(
            [service.table(rid, k, "nav").assign(strategy=k) for k in ledgers], ignore_index=True
        )
        metric = service.table(rid, ledgers[0], "metrics").iloc[0]
        body.extend(
            [
                views.metrics(
                    [
                        ("累计收益", f"{metric['total_return']:+.2%}"),
                        ("最大回撤", f"{metric['max_drawdown']:.2%}"),
                        ("年化波动", f"{metric['annual_volatility']:.2%}"),
                        ("首个回测分支", ledgers[0]),
                    ]
                ),
                html.H3("策略净值"),
                views.graph(visuals.line_chart(nav, "nav", "strategy")),
            ]
        )
    else:
        node = next(iter(views.node_ids(run, "ic")), None)
        if node:
            metrics = run.get("metrics", {}).get(node, [])
            if metrics:
                values = metrics[0]
                body.append(
                    views.metrics(
                        [
                            ("平均 Rank IC", f"{values['mean_rank_ic']:+.3f}"),
                            ("正 IC 比例", f"{values['positive_ic_fraction']:.1%}"),
                            ("有效截面", str(values["observations"])),
                            (
                                "头尾组平均收益差",
                                f"{values['mean_top_minus_bottom']:+.2%}"
                                if values.get("mean_top_minus_bottom") is not None
                                else "—",
                            ),
                        ]
                    )
                )
            body.extend(
                [
                    html.H3("截面 Rank IC"),
                    views.graph(visuals.line_chart(service.table(rid, node, "ic"), "rank_ic")),
                ]
            )
        else:
            for table_name in ("weights", "signals"):
                node = next(iter(views.node_ids(run, table_name)), None)
                if node:
                    panel = service.table(rid, node, table_name)
                    body.extend(
                        [
                            html.H3("最新权重" if table_name == "weights" else "最新信号"),
                            views.table(panel[panel.date == panel.date.max()]),
                        ]
                    )
                    break
    return html.Section([*body, inspector_links(run)], className="result-panel")


def version_results(left: dict, right: dict) -> html.Div:
    """Compare available backtest and signal diagnostics across two study versions.

    Args:
        left: Previous completed experiment manifest.
        right: Revised completed experiment manifest.

    Returns:
        Metric tables for shared result types, or links identifying mismatched scopes.
    """
    dimensions = {
        "snapshot_id": "行情快照",
        "start": "起点",
        "end": "终点",
        "code_sha256": "计算实现",
        "libraries": "依赖",
    }
    differences = [label for key, label in dimensions.items() if left.get(key) != right.get(key)]
    tables = (
        [html.P("以下为各版本独立统计。两次运行有差异的条件包括" + "、".join(differences) + "。")]
        if differences
        else []
    )
    for tool, label in (("backtest", "回测绩效"), ("evaluate", "因子检验")):
        rows = []
        for run, version in ((left, "上一版"), (right, "当前版")):
            for node in run["plan"]["nodes"]:
                if node["tool"] == tool:
                    for metric in run.get("metrics", {}).get(node["id"], []):
                        rows.append({"版本": version, "节点": node["id"], **metric})
        if len({row["版本"] for row in rows}) == 2:
            tables.extend([html.H3(label), views.table(pd.DataFrame(rows), len(rows))])
    return views.card(
        "版本对照", *tables, dcc.Link("打开上一版结果 ↗", href=href("/results", run=left["run_id"]))
    )


def _turn(message: dict) -> html.Div:
    """Link the assistant's answer to the exact experiment rows returned to the model."""
    evidence = []
    for citation in message.get("evidence") or []:
        if not isinstance(citation, dict) or not citation.get("table"):
            continue
        evidence.append(
            html.Details(
                [
                    html.Summary(
                        f"{citation.get('evidence_id', '')} · {citation['node_id']} / {citation['table']}"
                    ),
                    html.Small(
                        f"来源实验 {citation['run_id'][:8]} · 全表 {citation.get('total', '—')} 行"
                    ),
                    views.table(pd.DataFrame(citation.get("rows", []))),
                    dcc.Link("打开来源实验 →", href=href("/results", run=citation["run_id"])),
                ],
                className="citation",
            )
        )
    return html.Div(
        [
            html.Strong("你" if message["role"] == "user" else "Quant Lab"),
            html.Div([dcc.Markdown(message["content"]), *evidence]),
        ],
        className=f"turn {message['role']}",
    )


def _versions(study: dict) -> html.Details:
    """Reopen recorded versions and compare adjacent completed experiments."""
    runs = study.get("runs", [])
    links = []
    for index, run in reversed(list(enumerate(runs))):
        prev = runs[index - 1] if index else None
        actions = [dcc.Link("查看结果 ↗", href=href("/results", run=run["run_id"]))]
        if prev and all(run.get(k) == prev.get(k) for k in ("start", "end")):
            actions.append(
                dcc.Link(
                    "与上版对照 ↗", href=href("/results", run=run["run_id"], compare=prev["run_id"])
                )
            )
        links.append(
            html.Div(
                [
                    html.B(f"版本 {run.get('revision', index + 1)}"),
                    html.Span(run.get("name", "")),
                    *actions,
                ],
                className="version-row",
            )
        )
    return html.Details([html.Summary(f"运行版本 · {len(runs)}"), *links], className="chat-archive")


def conversation(service: ResearchService, study: dict, query: dict[str, str]) -> list:
    """Reopen the selected conversation, plan, results and follow-up composer."""
    turns = [_turn(message) for message in study.get("messages", [])]
    body = [
        html.Div(
            [
                dcc.Link("← 研究工作台", href="/"),
                html.H1(study.get("title") or "新研究"),
                html.P(
                    " · ".join(
                        str(x)
                        for x in (
                            study.get("start"),
                            study.get("end"),
                            STATUS.get(study.get("status"), ""),
                        )
                        if x
                    )
                ),
            ],
            className="heading session-heading",
        )
    ]
    if len(turns) > 2:
        body.append(
            html.Details(
                [html.Summary(f"较早的 {len(turns) - 2} 条对话"), *turns[:-2]],
                className="chat-archive",
            )
        )
    if turns:
        body.append(html.Section(turns[-2:], className="turns"))
    done = bool(study.get("run_id")) and study.get("executed_revision") == study.get(
        "plan_revision"
    )
    if study.get("plan"):
        panel = plan_panel(study)
        body.append(
            html.Details([html.Summary("查看已执行的方案"), panel], className="chat-archive")
            if done
            else panel
        )
    if study.get("run_id"):
        result = results(service, service.get_run(study["run_id"]), show_experiment_link=True)
        body.append(
            result
            if done
            else html.Details([html.Summary("上次运行结果"), result], className="chat-archive")
        )
    if len(study.get("runs", [])) > 1:
        body.append(_versions(study))
    if study.get("last_error"):
        body.append(html.P(study["last_error"], className="problem"))
    body.append(composer(service.snapshots(), study, query))
    return body


def factors(service: ResearchService) -> html.Section:
    """Display provider selection, acquisition and stored observations."""
    labels = {
        row["provider"]: row.get("provider_label", row["provider"])
        for row in service.factor_catalog()
    }
    providers = list(labels)
    return html.Section(
        [
            html.Div(
                [html.H2("开源因子库"), html.Small("按行情版本保存")], className="section-row"
            ),
            html.P("选择因子并获取数值快照，可用于后续因子检验、组合与回测。", className="muted"),
            html.Div(
                [
                    views.field(
                        "因子来源",
                        dcc.Dropdown(
                            id="factor-provider",
                            options=[{"label": labels[p], "value": p} for p in providers],
                            value=providers[0] if providers else None,
                            clearable=False,
                        ),
                    ),
                    html.Div(id="factor-choices"),
                ],
                className="grid-even",
            ),
            html.Div(id="factor-definition"),
            views.button("获取因子快照", "acquire"),
            html.H3("本地因子快照"),
            html.Div(id="factor-vintages"),
        ],
        className="card feature-card",
    )


def factor_vintages(service: ResearchService, market_id: str | None) -> html.Div:
    """List immutable factor observations under the selected market version."""
    snapshots = service.factor_snapshots(market_id) if market_id else []
    options = [
        {
            "label": f"{key} · {item['start']} 至 {item['end']} · {item['factor_snapshot_id'][-6:]}",
            "value": f"{item['factor_snapshot_id']}|{key}|{market_id}",
        }
        for item in snapshots
        for key in item["factor_keys"]
    ]
    if not options:
        return html.Div("此行情版本尚无因子快照。", className="muted")
    return html.Div(
        [
            dcc.Dropdown(
                id="factor-preview-select",
                options=options,
                value=options[0]["value"],
                clearable=False,
            ),
            html.Div(id="factor-preview"),
        ]
    )


def factor_preview(service: ResearchService, selection: str) -> html.Div:
    """Expose recent actual factor values and a scoped research composer link."""
    vintage, key, market_id = selection.split("|", 2)
    panel = service.factor_values(vintage, key)
    latest = panel.dropna(how="all").tail(5)
    return html.Div(
        [
            views.table(latest.rename_axis("日期").reset_index(), 5),
            dcc.Link(
                "使用该因子开始研究 →",
                href=href(
                    "/",
                    snapshot=market_id,
                    factor_key=key,
                    factor_snapshot=vintage,
                    prompt=f"使用因子快照 {vintage} 中的 {key}，检验五日 Rank IC 并与等权组合比较。",
                ),
                className="inspect-link",
            ),
        ]
    )
