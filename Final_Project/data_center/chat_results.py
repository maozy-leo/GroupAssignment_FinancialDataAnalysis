"""Render a conversation from summaries and authorized artifact references only."""

from __future__ import annotations

import json
import re
from typing import Any

from dash import dcc, html
from dash.development.base_component import Component

IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,128}")
ARTIFACT_FORMATS = {"png", "parquet", "py", "txt", "json", "csv", "md"}
FIGURE_TITLES = {
    "equity_plot": "累计净值走势",
    "comparison_plot": "不同策略的净值对比",
    "factor_plot": "因子表现与信息系数",
    "risk_plot": "组合波动风险贡献",
    "did_plot": "双重差分与干预前趋势",
    "prediction_plot": "样本外累计准确率与多数类基准",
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
    parts = [html.Div(header, className="chat-tool-heading"), *notices]
    if metrics:
        rows = [
            html.Tr([
                html.Th(name),
                html.Td(json.dumps(value, ensure_ascii=False) if value is not None else "—"),
            ])
            for name, value in metrics.items()
        ]
        parts.append(html.Details([
            html.Summary(f"查看指标 · {len(metrics)}"),
            html.Table(html.Tbody(rows)),
        ]))
    provenance = result.get("provenance") or {}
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


def _progress(tasks: list[dict[str, Any]], running: bool) -> Component:
    """Show the current research round and keep previous rounds inspectable.

    Args:
        tasks: Persisted tasks with execution status, round and results.
        running: Whether this turn is still being executed.

    Returns:
        A compact live status or a disclosure with per-task evidence.
    """
    if not tasks:
        return html.Span("正在规划研究…", className="chat-pending")

    completed = sum(task["status"] == "SUCCEEDED" for task in tasks)
    label = f"研究过程 · 已完成 {completed}/{len(tasks)} 项任务"
    if running:
        active = [task["goal"] for task in tasks if task["status"] == "RUNNING"]
        if active:
            label += f"　{active[0]}"
        elif completed == len(tasks):
            label += "　正在复核结果"
    return html.Details([
        html.Summary(label),
        html.Ol([_task(task) for task in tasks]),
    ], className="chat-progress")


def report_filename(identifier: str) -> str:
    """Name a Markdown export consistently in the UI and download response.

    Args:
        identifier: Validated content digest of the report.

    Returns:
        ASCII file name with a digest prefix to distinguish saved reports.
    """
    return f"research-report-{identifier[:12]}.md"


def _attachments(conversation: str, references: list[dict[str, str]]) -> list[Component]:
    """Link to the scoped artifact endpoint without embedding large payloads.

    Args:
        conversation: Owning conversation ID.
        references: Tool output references containing id, type and format.

    Returns:
        Inline pictures and a list of downloadable evidence files.
    """
    reports: list[Component] = []
    parts: list[Component] = []
    files: list[Component] = []
    for reference in references:
        identifier = reference["id"]
        extension = reference["format"]
        if not IDENTIFIER.fullmatch(identifier) or extension not in ARTIFACT_FORMATS:
            continue
        url = f"/research/artifacts/{conversation}/{identifier}"
        label = reference["type"]
        caption = reference.get("caption", "")
        name = f"{caption}{label} · {identifier[:8]}.{extension}"
        if extension == "md" and label == "final_report":
            reports.append(html.A(
                ["下载完整报告", html.Small("Markdown ↓")],
                className="chat-download",
                href=url,
                download=report_filename(identifier),
            ))
        elif extension == "png":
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
            html.Small(message["planner"]) if message.get("planner") else None,
            html.Small(message.get("run_id", "")[:8]),
        ], className="chat-author"),
    ]
    if message.get("tasks") or (running and not message.get("content")):
        parts.append(_progress(message.get("tasks", []), running))
    if content := message.get("content"):
        # Only the artifact service can supply images. Keep report links as links.
        parts.append(dcc.Markdown(
            content.replace("![", r"\!["),
            className="chat-markdown",
            dangerously_allow_html=False,
            mathjax=True,
            link_target="_blank",
            dedent=False,
        ))
    if review := message.get("review"):
        parts.append(html.Details([
            html.Summary(f"审查意见 · {len(review)}"),
            html.Ul([html.Li(item) for item in review]),
        ], className="chat-review"))
    parts.extend(_attachments(conversation, message.get("artifacts", [])))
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
