"""Conversation UI, background progress and scoped artifact delivery for Dash."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import TYPE_CHECKING
from urllib.parse import urlencode

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.development.base_component import Component
from dash.exceptions import PreventUpdate
from flask import Response, abort

from .chat_results import (
    ARTIFACT_FORMATS,
    IDENTIFIER,
    report_filename,
    state_badge,
    transcript,
)
from .runtime import DataCenter

if TYPE_CHECKING:
    from orchestration.chat import ChatService


EXAMPLES = (
    ("策略回测", "回测贵州茅台近三年的 20/120 双均线策略", "trend"),
    ("策略比较", "比较 600519.SH 和 000858.SZ 近两年动量与双均线策略", "compare"),
    ("因子研究", "研究 600519.SH、000858.SZ、600036.SH 近两年的低波动因子", "factor"),
)
NEW_CHAT = "?view=research"


@lru_cache(maxsize=1)
def _chat() -> ChatService:
    # Market browsing alone should not initialize a research workspace.
    from orchestration.chat import ChatService

    return ChatService()


def _url(conversation: str) -> str:
    return NEW_CHAT + "&" + urlencode({"conversation": conversation})


def _validate_selection(current: str | None) -> None:
    if current is not None and (not isinstance(current, str) or not IDENTIFIER.fullmatch(current)):
        raise ValueError("请从历史列表重新选择对话。")


def _history_entry(thread: dict[str, str], current: str | None) -> Component:
    """Keep navigation and deletion separate even when the history order changes.

    Args:
        thread: Conversation metadata at the last refresh.
        current: ID open in this tab, or None for a draft.

    Returns:
        A keyed row containing a link and an independent deletion button.
    """
    identifier = thread["id"]
    title = thread["title"]
    is_running = thread["status"] == "running"
    label = "研究进行中，结束后可删除" if is_running else f"删除对话「{title}」"
    return html.Div(
        [
            dcc.Link(
                [
                    html.Strong(title),
                    html.Div([
                        html.Time(thread["updated_at"][:16].replace("T", " ")),
                        state_badge(thread["status"]),
                    ]),
                ],
                title=title,
                href=_url(identifier),
            ),
            html.Button(
                html.I(**{"aria-hidden": "true"}),
                className="chat-delete",
                type="button",
                title=label,
                disabled=is_running,
                **{
                    "aria-label": label,
                    "aria-haspopup": "dialog",
                    "data-conversation": identifier,
                    "data-updated": thread["updated_at"],
                },
            ),
        ],
        key=identifier,
        className="chat-entry is-active" if identifier == current else "chat-entry",
    )


def _history(threads: list[dict[str, str]], current: str | None) -> list[Component]:
    """Show conversation labels and current selection, without loading their content.

    Args:
        threads: Most recently updated thread first.
        current: Selected conversation identifier, or None for a draft.

    Returns:
        Links to resumable conversations, or an empty state.
    """
    if not threads:
        return [html.P("发送问题后，对话会自动保存在这里。", className="chat-no-history")]
    return [_history_entry(thread, current) for thread in threads]


def _delete_dialog() -> Component:
    """Build one modal outside the polling history list to preserve its target.

    Returns:
        Native dialog with cancellation as the first focusable action.
    """
    return html.Dialog(
        [
            html.H2("删除这段对话？", id="chat-delete-heading"),
            html.Strong(id="chat-delete-title"),
            html.P(
                "此操作将永久删除这段对话和它的专属研究文件。"
                "其他对话仍在使用的共享文件会保留。此操作无法撤销。",
                id="chat-delete-detail",
            ),
            html.Div([
                html.Button("取消", id="chat-delete-cancel", type="button"),
                html.Button("确认删除", id="chat-delete-confirm", type="button"),
            ]),
        ],
        id="chat-delete-dialog",
        **{
            "aria-labelledby": "chat-delete-heading",
            "aria-describedby": "chat-delete-title chat-delete-detail",
        },
    )


def _sidebar(
    threads: list[dict[str, str]],
    current: str | None,
    cutoff: str,
) -> Component:
    """Build chat navigation and the current market data cutoff.

    Args:
        threads: Conversation metadata in reverse chronological order.
        current: Optional selected conversation identifier.
        cutoff: Latest available trading day as YYYY-MM-DD.

    Returns:
        Sidebar that collapses into a toolbar on small screens.
    """
    return html.Aside([
        dcc.Link(
            [html.Span("＋"), "新建对话"],
            href=NEW_CHAT,
            refresh=current is None,
            className="chat-new",
        ),
        html.H2("历史对话"),
        html.Button(
            "历史对话",
            id="chat-toggle",
            **{"aria-controls": "chat-history", "aria-expanded": "false"},
        ),
        html.Div(_history(threads, current), id="chat-history"),
        html.Div([
            html.Strong("沪深 A 股 · 日频"),
            html.Span(f"本地行情截至 {cutoff}"),
        ], className="chat-data"),
    ], className="chat-sidebar")


def _welcome() -> html.Div:
    return html.Div([
        html.I(className="chat-glyph", **{"aria-hidden": "true"}),
        html.H2("想验证什么研究假设？"),
        html.P("输入研究问题，或选择示例后修改标的、参数和区间。"),
        html.Div([
            html.Button(
                [
                    html.Span([
                        html.I(className=f"chat-icon icon-{icon}", **{"aria-hidden": "true"}),
                        html.Strong(title),
                    ]),
                    html.Span(prompt),
                ],
                title="填入问题",
                **{"data-prompt": prompt},
            )
            for title, prompt, icon in EXAMPLES
        ], className="chat-examples"),
    ], className="chat-welcome")


def _composer(draft: str, running: bool) -> Component:
    """Keep the question field available while the answer is being prepared.

    Args:
        draft: Editable draft imported from a stock page, otherwise empty.
        running: True if another turn in this conversation is in progress.

    Returns:
        Question editor with send, cancel and feedback controls.
    """
    return html.Footer([
        html.Div(id="chat-error", role="alert"),
        html.Div([
            dcc.Textarea(
                id="chat-question",
                title="研究问题",
                placeholder="输入研究问题，或对上次的结果继续追问…",
                rows=2,
                value=draft,
                maxLength=4000,
                spellCheck=False,
            ),
            html.Div([
                html.Small("⌘ / Ctrl + Enter 发送"),
                html.Button(
                    ["停止研究", html.I(className="icon-stop")],
                    id="chat-stop",
                    hidden=not running,
                ),
                html.Button(
                    ["发送", html.I(className="icon-send")],
                    id="chat-send",
                    disabled=running,
                    hidden=running,
                ),
            ], className="chat-actions"),
        ], className="chat-composer"),
        html.P("启用模型时，问题、本对话上下文与研究摘要会发送到所配置的模型服务。原始行情留在本机。"),
    ], className="chat-footer")


def _draft(params: dict[str, str], cutoff: str) -> str:
    """Transfer a stock selection as editable text without submitting a request.

    Args:
        params: Dashboard URL parameters.
        cutoff: Last trading day for unpinned data.

    Returns:
        A local draft for a stock link, or empty text for normal navigation.
    """
    code = params.get("item", "")
    if not re.fullmatch(r"\d{6}\.(SH|SZ)", code):
        return ""
    start = params.get("start", "")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", start):
        return f"分析 {code} 的历史表现"
    return f"分析 {code} 在 {start} 至 {params.get('date', cutoff)} 的历史表现"


def chat_page(params: dict[str, str], cutoff: str) -> list[Component]:
    """Open a conversation from its URL or render an unsaved draft.

    Args:
        params: Dashboard query parameters including an optional conversation ID.
        cutoff: Latest available market session as YYYY-MM-DD.

    Returns:
        Page components, without creating or submitting a research task.
    """
    current = params.get("conversation")
    try:
        _validate_selection(current)
        record = _chat().get(current) if current else None
        threads = _chat().history()
    except (ValueError, OSError, RuntimeError):
        return [html.P([
            "无法读取该对话。", dcc.Link("返回智能研究", href=NEW_CHAT),
        ], className="empty", role="alert")]

    status = record["status"] if record else "idle"
    running = status == "running"
    is_polling = running or any(item["status"] == "running" for item in threads)
    messages = transcript(record) if record and record["messages"] else _welcome()
    draft = "" if current else _draft(params, cutoff)
    title = record["title"] if record else "研究对话"
    return [
        dcc.Store(id="chat-current", data=current),
        dcc.Store(id="chat-revision"),
        dcc.Store(id="chat-delete-target"),
        dcc.Store(id="chat-rendered", data=record["updated_at"] if record else ""),
        dcc.Interval(id="chat-tick", interval=1200, disabled=not is_polling),
        html.Div([
            _sidebar(threads, current, cutoff),
            _delete_dialog(),
            html.Div(id="chat-delete-feedback", role="status"),
            html.Section([
                html.Header([
                    html.H1(title, title=title),
                    html.Div(state_badge(status), id="chat-status", role="status"),
                ]),
                html.Div(
                    messages,
                    id="chat-thread",
                    role="log",
                    **{"aria-label": "研究对话"},
                ),
                _composer(draft, running),
            ], className="chat-main"),
        ], id="chat-shell", key=current or "draft"),
    ]


def _serve_artifact(conversation: str, identifier: str) -> Response:
    """Serve verified research files without accepting paths or client-selected MIME types.

    Args:
        conversation: Owner identifier to be checked by the research store.
        identifier: Artifact identifier to resolve within this conversation.

    Returns:
        Valid PNG bytes inline, all other supported files as downloads.
    """
    if not IDENTIFIER.fullmatch(conversation) or not IDENTIFIER.fullmatch(identifier):
        abort(404)
    try:
        content, extension = _chat().artifact(conversation, identifier)
    except (ValueError, OSError, RuntimeError, KeyError):
        abort(404)
    is_image = extension == "png"
    if extension not in ARTIFACT_FORMATS or (is_image and not content.startswith(b"\x89PNG\r\n\x1a\n")):
        abort(404)

    disposition = "inline" if is_image else "attachment"
    filename = report_filename(identifier) if extension == "md" else f"{identifier}.{extension}"
    mimetypes = {"png": "image/png", "md": "text/markdown"}
    return Response(
        content,
        mimetype=mimetypes.get(extension, "application/octet-stream"),
        headers={
            "Content-Disposition": f'{disposition}; filename="{filename}"',
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
            "Cross-Origin-Resource-Policy": "same-origin",
            "Content-Security-Policy": "default-src 'none'; sandbox",
        },
    )


def register_chat(app: Dash, center: DataCenter) -> None:
    """Register the research chat actions and read-only artifact route.

    Args:
        app: The local dashboard.
        center: Data synchronization coordinator.

    Returns:
        None. Installs Dash callbacks and Flask handlers.
    """
    app.server.add_url_rule(
        "/research/artifacts/<conversation>/<identifier>",
        view_func=_serve_artifact,
    )

    @app.server.after_request
    def privacy(response: Response) -> Response:
        # Dash is a single-page application. Image policy must cover all entry URLs.
        if response.mimetype == "text/html":
            response.headers.add("Content-Security-Policy", "img-src 'self' data: blob:")
            response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.callback(
        Output("route", "search", allow_duplicate=True),
        Output("chat-revision", "data", allow_duplicate=True),
        Output("chat-delete-feedback", "children"),
        Input("chat-delete-confirm", "n_clicks"),
        State("chat-delete-target", "data"),
        State("chat-current", "data"),
        prevent_initial_call=True,
    )
    def delete_conversation(
        clicks: int | None,
        target: dict[str, str] | None,
        current: str | None,
    ) -> tuple:
        """Delete only the version shown when the user opened the confirmation.

        Args:
            clicks: Number of explicit confirmation clicks in this page.
            target: Conversation ID and timestamp captured from the selected row.
            current: Conversation currently displayed, or None for a draft.

        Returns:
            Navigation for a deleted current chat, a refresh for another chat,
            and feedback when the user remains on the same page.
        """
        if type(clicks) is not int or clicks < 1:
            raise PreventUpdate
        try:
            _validate_selection(current)
            if not isinstance(target, dict) or not target.get("id"):
                raise ValueError("请重新选择要删除的对话。")
            identifier = target["id"]
            _validate_selection(identifier)
            updated_at = target.get("updated_at")
            if not isinstance(updated_at, str) or not updated_at:
                raise ValueError("请重新选择要删除的对话。")

            # Check both version and running state inside the deletion transaction.
            removed = _chat().delete(identifier, expected_updated_at=updated_at)
        except ValueError as error:
            return no_update, no_update, html.Span(str(error), role="alert", key=str(clicks))
        except (RuntimeError, OSError):
            notice = html.Span("无法删除对话，请稍后重试。", role="alert", key=str(clicks))
            return no_update, no_update, notice

        if identifier == current:
            return NEW_CHAT, no_update, no_update
        notice = f"已删除对话和 {removed} 个专属文件。" if removed else "已删除对话。"
        return no_update, f"deleted-{identifier}", html.Span(notice, key=identifier)

    @app.callback(
        Output("route", "search", allow_duplicate=True),
        Output("chat-revision", "data"),
        Output("chat-question", "value"),
        Output("chat-error", "children"),
        Input("chat-send", "n_clicks"),
        Input("chat-stop", "n_clicks"),
        State("chat-current", "data"),
        State("chat-question", "value"),
        prevent_initial_call=True,
    )
    def action(
        send: int | None,
        cancel: int | None,
        current: str | None,
        question: str | None,
    ) -> tuple:
        """Queue exactly one user action. Never create a thread for a blank draft.

        Args:
            send: Send button count.
            cancel: Stop button count.
            current: Selected thread or None for a draft.
            question: Current editor content.

        Returns:
            Optional new URL, refresh marker, draft text and inline feedback.
        """
        try:
            _validate_selection(current)
            if ctx.triggered_id == "chat-stop" and cancel and current:
                _chat().cancel(current)
                notice = html.Span("正在停止，等待当前任务结束。", className="chat-stopping")
                return no_update, no_update, no_update, notice
            if ctx.triggered_id != "chat-send" or not send:
                raise PreventUpdate
            if not isinstance(question, str) or not 1 <= len(question.strip()) <= 4000:
                raise ValueError("请输入 1 至 4000 字的研究问题。")
            if center.status.running:
                raise ValueError("行情正在同步，请稍后重试。")
            conversation = current or _chat().create()
            revision = _chat().submit(conversation, question.strip())
            if current:
                return no_update, revision, "", ""
            return _url(conversation), no_update, "", ""
        except ValueError as error:
            return no_update, no_update, no_update, str(error)
        except (OSError, RuntimeError):
            return no_update, no_update, no_update, "研究服务暂不可用，请稍后重试。"

    @app.callback(
        Output("chat-history", "children"),
        Output("chat-thread", "children"),
        Output("chat-status", "children"),
        Output("chat-send", "disabled"),
        Output("chat-send", "hidden"),
        Output("chat-stop", "hidden"),
        Output("chat-tick", "disabled"),
        Output("chat-rendered", "data"),
        Input("chat-revision", "data"),
        Input("chat-tick", "n_intervals"),
        State("chat-current", "data"),
        State("chat-rendered", "data"),
        prevent_initial_call=True,
    )
    def refresh(
        _revision: str | None,
        _ticks: int,
        current: str | None,
        rendered: str | None,
    ) -> tuple:
        """Refresh the open conversation and stop polling when all work is done.

        Args:
            _revision: Trigger on a successful submission or history deletion.
            _ticks: Timer for active jobs, including background conversations.
            current: Conversation displayed in this tab.
            rendered: Timestamp of the last rendered checkpoint in this tab.

        Returns:
            History, transcript, status, control and timer states, and checkpoint.
        """
        try:
            _validate_selection(current)
            threads = _chat().history()
            history = _history(threads, current)
            is_done = all(item["status"] != "running" for item in threads)
            # Leave open disclosures and the viewport untouched when another
            # conversation is the only one with an updated checkpoint.
            selected = next((item for item in threads if item["id"] == current), None)
            unchanged = selected and selected["updated_at"] == rendered
            if not current or unchanged:
                return history, *([no_update] * 5), is_done, no_update
            record = _chat().get(current)
        except (ValueError, OSError, RuntimeError):
            notice = html.Span("暂时无法刷新，请重新打开对话。", role="alert")
            return no_update, no_update, notice, True, False, True, True, no_update

        status = record["status"]
        running = status == "running"
        messages = transcript(record) if record["messages"] else no_update
        return (
            history, messages, state_badge(status), running, running, not running,
            is_done and not running, record["updated_at"],
        )
