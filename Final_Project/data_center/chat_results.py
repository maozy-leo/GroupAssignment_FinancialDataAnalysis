"""Render a conversation from summaries and authorized artifact references only."""

from __future__ import annotations

import json
import re
from typing import Any

from dash import dcc, html
from dash.development.base_component import Component

from workspace import ARTIFACT_FORMATS


IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,128}")
FIGURE_TITLES = {
    "equity_plot": "累计净值走势",
    "comparison_plot": "不同策略的净值对比",
    "factor_plot": "因子表现与信息系数",
    "risk_plot": "组合波动风险贡献",
    "did_plot": "双重差分与干预前趋势",
    "event_plot": "事件日异常收益与累计路径",
    "prediction_plot": "样本外累计准确率与多数类基准",
    "tree_plot": "样本外累计 Brier 分数",
    "ar_plot": "收益预测的累计均方根误差",
    "volatility_plot": "样本外日波动率预测",
    "spread_plot": "样本外标准化价差",
}
TASK_LABELS = {
    "PENDING": "待安排",
    "READY": "已就绪",
    "RUNNING": "运行中",
    "SUCCEEDED": "已完成",
    "FAILED": "失败",
    "BLOCKED": "受阻",
    "CANCELLED": "已取消",
}
AGENTS = {"Data": "数据", "Tool": "工具", "Code": "代码"}
DECISIONS = {
    "continue": "补充实验",
    "revise": "修正假设",
    "repair": "修复后重试",
    "accept": "审查通过",
    "stop": "停止研究",
}
STATES = {
    "idle": "新对话",
    "running": "研究中",
    "succeeded": "已完成",
    "failed": "运行失败",
    "cancelled": "已取消",
}


def state_badge(status: str) -> html.Span:
    """Show the state of the most recent turn.

    Args:
        status: Conversation state reported by the service.

    Returns:
        A labeled indicator that remains readable without color.
    """
    return html.Span(STATES.get(status, status), className=f"chat-state is-{status}")


def _measurements(metrics: dict, receipt: dict) -> Component:
    """Pair each original measurement with its independently computed value.

    Args:
        metrics: Metrics supplied by the experimental task.
        receipt: Optional verification metadata, including partial failures.

    Returns:
        Collapsible table with the exact stored values and verification outcome.
    """
    title = f"查看指标 · {len(metrics)}"
    headings = ["指标", "实验结果"]
    columns = [metrics]
    if receipt:
        title += " · 独立复算通过" if receipt.get("status") == "passed" else " · 独立复算未通过"
        headings.append("独立复算")
        columns.append(receipt.get("metrics", {}))

    rows: list[Component] = []
    for name in metrics:
        cells = [
            html.Td(json.dumps(column[name], ensure_ascii=False) if column.get(name) is not None else "—")
            for column in columns
        ]
        rows.append(html.Tr([html.Th(name), *cells]))
    return html.Details([
        html.Summary(title),
        html.Table([
            html.Thead(html.Tr([html.Th(label) for label in headings])),
            html.Tbody(rows),
        ]),
    ])


def _tool_result(result: dict[str, Any]) -> Component:
    """Display a tool's measurements, warnings and actionable failures.

    Args:
        result: One serialized tool result with summary and scalar metrics.

    Returns:
        A compact block of text and optional expandable metric rows.
    """
    header = [html.Code(result["tool"]), html.Span(result.get("summary", ""))]
    notices = [html.P(str(warning)) for warning in result.get("warnings", [])]
    if error := result.get("error"):
        notices.append(html.P(f"{error['code']} · {error['message']}", role="alert"))
        if suggestions := error.get("suggestions"):
            notices.append(html.P("建议操作　" + "、".join(suggestions)))

    metrics = result.get("metrics") or {}
    provenance = result.get("provenance") or {}
    parts = [html.Div(header, className="chat-tool-heading"), *notices]
    if metrics:
        parts.append(_measurements(metrics, provenance.get("independent_verification", {})))
    if provenance:
        details = json.dumps(provenance, indent=2, ensure_ascii=False)
        version = result.get("version", "")
        parts.append(html.Details([
            html.Summary(f"参数与来源 · {version}"),
            html.Pre(details),
        ]))
    return html.Div(parts, className="chat-tool")


def _task(task: dict[str, Any]) -> html.Li:
    """Keep a task's dependencies, errors and tool outputs in the same round.

    Args:
        task: An individual scheduler checkpoint.

    Returns:
        A list item including the references used in the final report.
    """
    status = task["status"]
    agent = AGENTS.get(task["agent"], task["agent"])
    label = f"第 {task['round']} 轮 · {agent}"
    reference = f"r{task['round']}.{task['id']}"
    if parents := task.get("parents"):
        reference += "　依赖 " + "、".join(parents)
    return html.Li([
        html.Div([
            html.Small(label),
            html.Span(task["goal"]),
            html.Strong(TASK_LABELS.get(status, status), className=f"is-{status.lower()}"),
        ], className="chat-task"),
        html.Small(reference),
        html.P(task["error"], role="alert") if task.get("error") else None,
        *[_tool_result(result) for result in task.get("results", [])],
    ])


def _budget(state: dict[str, Any]) -> Component:
    """Compare recorded resource usage to the limits for this exchange.

    Args:
        state: Persisted research checkpoint, possibly awaiting its first task.

    Returns:
        Compact usage labels with units, omitting unrecorded counters.
    """
    limits = state.get("limits", {})
    usage = {"rounds": len(state.get("rounds", [])), **state.get("usage", {})}
    labels = {
        "rounds": "轮次",
        "tasks": "任务",
        "calls": "模型调用",
        "tokens": "Token",
        "elapsed_seconds": "耗时（秒）",
    }
    counters: list[Component] = []
    for field, label in labels.items():
        if field not in usage:
            continue
        count = f"{usage[field]:,}"
        if field in limits:
            count += f" / {limits[field]:,}"
        counters.append(html.Span(f"{label} {count}"))
    return html.Div(counters, className="chat-budget")


def _round_details(record: dict[str, Any], tasks: list[dict]) -> Component:
    """Show an experiment and its review with its own task evidence.

    Args:
        record: One saved round, including partial planning and review checkpoints.
        tasks: Scheduler nodes belonging to this round only.

    Returns:
        A labeled round with optional expandable task results.
    """
    number = record["number"]
    decision = DECISIONS.get(record.get("decision"), "")
    title = f"第 {number} 轮"
    if decision:
        title += f" · {decision}"
    if any(task.get("excluded") for task in tasks):
        title += " · 未采纳"

    fields = [
        ("研究假设", record.get("hypothesis")),
        ("证伪条件", record.get("falsifier")),
        ("规划依据", record.get("rationale")),
        ("实验设计", record.get("experiment")),
        ("审查意见", record.get("review")),
        ("证据编号", "、".join(record.get("evidence", []))),
        ("已核对项", "、".join(map(str, record.get("fulfilled", [])))),
        ("待解决", "、".join(record.get("unresolved", []))),
        ("后续检验", record.get("next_experiment")),
    ]
    entries: list[Component] = []
    for label, value in fields:
        if value:
            entries.extend([html.Dt(label), html.Dd(value)])
    parts = [html.Strong(title), html.Dl(entries)]
    if tasks:
        parts.append(html.Details([
            html.Summary(f"任务与证据 · {len(tasks)}"),
            html.Ol([_task(task) for task in tasks]),
        ]))
    return html.Div(parts, className="chat-round", key=f"round-{number}")


def _progress(message: dict[str, Any], running: bool) -> Component:
    """Show the current research round and keep previous rounds inspectable.

    Args:
        message: Persisted tasks and optional autonomous research state.
        running: Whether this turn is still being executed.

    Returns:
        A compact live status or a disclosure with per-task evidence.
    """
    tasks = message.get("tasks", [])
    state = message.get("research_state")
    completed = sum(task["status"] == "SUCCEEDED" for task in tasks)
    label = "研究过程"
    if state and state.get("rounds"):
        label += f" · {len(state['rounds'])} 轮"
    if tasks:
        label += f" · 已完成 {completed}/{len(tasks)} 项任务"
    if running:
        active = [task["goal"] for task in tasks if task["status"] == "RUNNING"]
        if active:
            label += f"　{active[0]}"

    parts: list[Component] = [html.Summary(label)]
    if state:
        parts.append(_budget(state))
        if goal := state.get("goal"):
            parts.append(html.P([html.Strong("研究目标　"), goal]))
        if requirements := state.get("requirements"):
            last = next(
                (
                    entry for entry in reversed(state.get("rounds", []))
                    if entry.get("decision") in {"accept", "continue", "revise"}
                ),
                {},
            )
            fulfilled = set(last.get("fulfilled", []))
            parts.append(html.Strong(f"交付要求 · 已核对 {len(fulfilled)}/{len(requirements)}"))
            parts.append(html.Ol([
                html.Li([
                    html.Small("已核对" if index in fulfilled else "待核对"),
                    f"　{index}. {requirement}",
                ])
                for index, requirement in enumerate(requirements, 1)
            ]))
        # Planning and scheduling may checkpoint separately. Never drop a task
        # whose corresponding round metadata has not yet arrived.
        rounds = {record["number"]: record for record in state.get("rounds", [])}
        by_round: dict[int, list[dict]] = {}
        for task in tasks:
            number = task["round"]
            by_round.setdefault(number, []).append(task)
            rounds.setdefault(number, {"number": number})
        for number in sorted(rounds):
            parts.append(_round_details(rounds[number], by_round.get(number, [])))
        if reason := state.get("stop_reason"):
            parts.append(html.P([html.Strong("结束原因　"), reason]))
    else:
        parts.append(html.Ol([_task(task) for task in tasks]))
    return html.Details(parts, className="chat-progress")


def report_filename(identifier: str) -> str:
    """Name a Markdown export consistently in the UI and download response.

    Args:
        identifier: Validated content digest of the report.

    Returns:
        ASCII file name with a digest prefix to distinguish saved reports.
    """
    return f"research-report-{identifier[:12]}.md"


def _attachments(conversation: str, message: dict[str, Any]) -> list[Component]:
    """Link to the scoped artifact endpoint without embedding large payloads.

    Args:
        conversation: Owning conversation ID.
        message: Assistant response containing tasks and deduplicated file grants.

    Returns:
        Inline pictures and a list of downloadable evidence files.
    """
    reports: list[Component] = []
    parts: list[Component] = []
    files: list[Component] = []
    excluded_tasks: set[str] = set()
    retained_rounds: dict[str, set[int]] = {}
    state = message.get("research_state") or {}
    has_multiple_rounds = len(state.get("rounds", [])) > 1
    is_unpublished = bool(state) and message.get("status", "succeeded") != "succeeded"
    for task in message.get("tasks", []):
        for result in task.get("results", []):
            if task.get("excluded") and result.get("task_id"):
                excluded_tasks.add(result["task_id"])
            else:
                for ref in result.get("artifacts", []):
                    retained_rounds.setdefault(ref["id"], set()).add(task["round"])

    for reference in message.get("artifacts", []):
        identifier = reference["id"]
        extension = reference["format"]
        if not IDENTIFIER.fullmatch(identifier) or extension not in ARTIFACT_FORMATS:
            continue
        url = f"/research/artifacts/{conversation}/{identifier}"
        label = reference["type"]
        caption = reference.get("caption", "")
        # A later successful rerun may reproduce an identical image. Only the
        # first publication carries a grant, so check for reuse by digest.
        rounds = retained_rounds.get(identifier, set())
        excluded = reference.get("task_id") in excluded_tasks and not rounds
        if excluded:
            caption = "未采纳 · " + caption
        elif is_unpublished and extension == "png":
            caption = "未形成报告 · " + caption
        elif has_multiple_rounds and len(rounds) == 1:
            caption = f"第 {next(iter(rounds))} 轮 · " + caption
        name = f"{caption}{label} · {identifier[:8]}.{extension}"
        if extension == "md" and label == "final_report":
            reports.append(html.A(
                ["下载完整报告", html.Small("Markdown ↓")],
                className="chat-download",
                href=url,
                download=report_filename(identifier),
            ))
        elif extension == "png" and not excluded and not is_unpublished:
            title = caption + FIGURE_TITLES.get(label, f"研究图表 · {label}")
            parts.append(html.Figure([
                html.A(
                    html.Img(src=url, alt=title),
                    href=url,
                    target="_blank",
                    rel="noopener noreferrer",
                    title="在新标签页查看原图",
                ),
                html.Figcaption([
                    html.Span(title),
                    html.A("下载图片", href=url, download=f"{identifier}.png"),
                ]),
            ]))
        else:
            files.append(html.A(name, href=url, download=f"{identifier}.{extension}"))
    if files:
        parts.append(html.Details([
            html.Summary(f"下载研究文件 · {len(files)}"),
            html.Div(files, className="chat-files"),
        ]))
    return [*reports, *parts]


def _suggestions(cards: list[dict[str, str]]) -> Component:
    """Present verified observations beside optional, editable follow-up questions.

    Args:
        cards: Validated titles, motivations, evidence citations and questions.

    Returns:
        Non-submitting buttons that only update the question editor.
    """
    return html.Section([
        html.H3("后续研究建议"),
        html.Div([
            html.Button(
                [
                    html.Strong(card["title"]),
                    html.Span(card["reason"]),
                    html.Small(card["evidence"]),
                    html.Span(card["prompt"], className="chat-next-method"),
                    html.Span("填入问题框 ↗", className="chat-next-action"),
                ],
                type="button",
                className="chat-next",
                **{"data-prompt": card["prompt"]},
            )
            for card in cards
        ], className="chat-next-list"),
    ], className="chat-suggestions")


def _reply(
    conversation: str,
    message: dict[str, Any],
    running: bool,
) -> Component:
    """Format a research response without trusting model-supplied HTML or images.

    Args:
        conversation: Owning conversation ID.
        message: Assistant Markdown and related research metadata.
        running: True for the final message of an active turn.

    Returns:
        The report with charts, review findings and evidence references.
    """
    parts: list[Component] = [
        html.Div([
            html.I(className="chat-glyph", **{"aria-hidden": "true"}),
            html.Strong("研究助手"),
            html.Small(
                "直接计算" if message.get("research_state", {}).get("mode") == "calculation"
                else message["planner"]
            ) if message.get("planner") else None,
            html.Small(message.get("run_id", "")[:8]),
        ], className="chat-author"),
    ]
    has_process = message.get("tasks") or message.get("research_state")
    successful = not running and message.get("status") == "succeeded"
    if not successful and has_process:
        parts.append(_progress(message, running))
    elif running and not message.get("content"):
        parts.append(html.Span("正在规划研究…"))

    cards = message.get("suggestions", []) if successful else []
    if content := message.get("content"):
        if cards and "\n### 后续研究建议\n" in content:
            content = content.rpartition("\n### 后续研究建议\n")[0]
        # Only the artifact service can supply images. Keep report links as links.
        parts.append(dcc.Markdown(
            content.replace("![", r"\!["),
            className="chat-markdown",
            dangerously_allow_html=False,
            mathjax=True,
            link_target="_blank",
            dedent=False,
        ))
    parts.extend(_attachments(conversation, message))
    if cards:
        parts.append(_suggestions(cards))
    if successful and has_process:
        parts.append(_progress(message, running))
    if review := message.get("review"):
        parts.append(html.Details([
            html.Summary(f"审查意见 · {len(review)}"),
            html.Ul([html.Li(item) for item in review]),
        ], className="chat-review"))
    return html.Article(parts, className="chat-reply")


def transcript(record: dict[str, Any]) -> list[Component]:
    """Build the ordered conversation without exposing other sessions or raw tables.

    Args:
        record: One conversation fetched from ChatService.

    Returns:
        Message components in chronological order.
    """
    messages = record["messages"]
    parts: list[Component] = []
    for index, message in enumerate(messages):
        if message["role"] == "user":
            turn = message.get("run_id") or f"{record['id']}-{index}"
            parts.append(html.P(
                message["content"],
                className="chat-user",
                **{"data-turn": turn},
            ))
        else:
            running = record["status"] == "running" and index == len(messages) - 1
            parts.append(_reply(record["id"], message, running))
    if record["status"] == "running" and (not messages or messages[-1]["role"] == "user"):
        parts.append(_reply(record["id"], {}, True))
    return parts
