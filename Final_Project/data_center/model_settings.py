"""Browser-wide model overrides kept only in the local dashboard process."""

from __future__ import annotations

from collections import OrderedDict
from secrets import token_urlsafe
from threading import Lock

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from flask import request


# Full-width stars cannot be part of either valid input. Never send a saved
# credential, even a partial one, back to a browser that reopens the form.
MASK = "＊" * 8
COOKIE = "quant_lab_models"
CALLBACK_PATH = "/_dash-update-component"
MAX_SESSIONS = 64


def _field(identifier: str, label: str, hint: str) -> html.Label:
    return html.Label([
        label,
        dcc.Input(
            id=identifier,
            type="password",
            placeholder=hint,
            autoComplete="off",
            spellCheck=False,
            persistence=False,
        ),
    ])


def model_settings() -> html.Div:
    """Build the global header control without reading any local credentials.

    Returns:
        A native dialog and its trigger, independent of the active page.
    """
    return html.Div([
        html.Button(
            [html.I(**{"aria-hidden": "true"}), "模型设置"],
            id="model-open",
            type="button",
            **{"aria-haspopup": "dialog", "aria-controls": "model-dialog"},
        ),
        dcc.Store(id="model-visible"),
        html.Dialog(
            [
                html.H2("模型设置", id="model-heading"),
                html.P("适用于此浏览器的所有对话。每项留空时使用本机 .env 配置。"),
                _field("chat-api-key", "DeepSeek API Key", "留空使用本机密钥"),
                _field("chat-model-name", "模型名称", "例如 deepseek-v4-pro"),
                html.Small("设置仅保留在当前浏览器会话和本机服务运行期间。"),
                html.Div(id="model-error", role="alert"),
                html.Div([
                    html.Button("恢复本机配置", id="model-reset", type="button"),
                    html.Button("取消", id="model-cancel", type="button"),
                    html.Button("保存", id="model-save", type="button"),
                ], className="model-actions"),
            ],
            id="model-dialog",
            **{"aria-labelledby": "model-heading", "data-mask": MASK},
        ),
    ])


class BrowserModels:
    """Keep overrides separate by browser, with only an opaque session cookie."""

    def __init__(self) -> None:
        self._sessions: OrderedDict[str, dict[str, str]] = OrderedDict()
        self._lock = Lock()


    def current(self) -> dict[str, str]:
        """Snapshot the overrides for the current Dash request.

        Returns:
            Nonempty fields only, so each missing value follows local settings.
        """
        identifier = request.cookies.get(COOKIE, "")
        with self._lock:
            if identifier not in self._sessions:
                return {}
            self._sessions.move_to_end(identifier)
            return self._sessions[identifier].copy()


    def save(self, api_key: str | None, model_name: str | None) -> dict[str, str]:
        """Validate both fields before replacing the current browser's overrides.

        Args:
            api_key: New credential, unchanged mask or blank for local defaults.
            model_name: New model, unchanged mask or blank for local defaults.

        Returns:
            The new settings, for use only on the server.
        """
        previous = self.current()
        options: dict[str, str] = {}
        for name, value in (("api_key", api_key), ("model_name", model_name)):
            if value is None:
                continue
            if not isinstance(value, str):
                raise ValueError("请检查模型设置。")
            value = value.strip()
            if value == MASK:
                if name not in previous:
                    raise ValueError("设置已失效，请重新打开模型设置。")
                value = previous[name]
            if value:
                options[name] = value

        if options:
            from orchestration.model import Model

            Model(**options)

        # Dash's response adapter supports expiring a cookie via max_age.
        identifier = token_urlsafe(32) if options else ""
        ctx.response.set_cookie(
            COOKIE,
            identifier,
            path=CALLBACK_PATH,
            httponly=True,
            samesite="Strict",
            max_age=None if options else 0,
        )
        with self._lock:
            self._sessions.pop(request.cookies.get(COOKIE, ""), None)
            if options:
                # Bound abandoned sessions and rotate the handle on every save.
                if len(self._sessions) >= MAX_SESSIONS:
                    self._sessions.popitem(last=False)
                self._sessions[identifier] = options
        return options


def register_model_settings(app: Dash) -> BrowserModels:
    """Wire the header dialog to this app's private settings store.

    Args:
        app: Local dashboard with research enabled.

    Returns:
        Store used by the submission callback to snapshot the active settings.
    """
    models = BrowserModels()

    @app.callback(
        Output("model-visible", "data"),
        Output("chat-api-key", "value"),
        Output("chat-model-name", "value"),
        Output("model-error", "children"),
        Output("model-open", "className"),
        Input("model-open", "n_clicks"),
        Input("model-save", "n_clicks"),
        Input("model-reset", "n_clicks"),
        State("chat-api-key", "value"),
        State("chat-model-name", "value"),
    )
    def configure(
        _open: int | None,
        _save: int | None,
        _reset: int | None,
        api_key: str | None,
        model_name: str | None,
    ) -> tuple:
        """Load masked inputs, apply a valid edit or restore local defaults.

        Args:
            _open: Number of dialog opens.
            _save: Number of saves.
            _reset: Number of resets.
            api_key: Credential input from the dialog.
            model_name: Model input from the dialog.

        Returns:
            Dialog state, two masks, validation feedback and header indicator.
        """
        try:
            if ctx.triggered_id == "model-save":
                options = models.save(api_key, model_name)
            elif ctx.triggered_id == "model-reset":
                options = models.save("", "")
            else:
                options = models.current()
        except ValueError as error:
            return no_update, no_update, no_update, str(error), no_update

        return (
            ctx.triggered_id == "model-open",
            MASK if "api_key" in options else "",
            MASK if "model_name" in options else "",
            "",
            "is-configured" if options else "",
        )

    app.clientside_callback(
        """
        function(visible, cancel) {
            const dialog = document.getElementById("model-dialog");
            if (!dialog.onclose) {
                dialog.onclose = () => {
                    dash_clientside.set_props("model-open", {"aria-expanded": "false"});
                    for (const input of dialog.querySelectorAll("input")) {
                        dash_clientside.set_props(input.id, {value: ""});
                    }
                };
                // Leave a saved mask intact until the user edits it. Even after
                // repositioning the caret, the first edit replaces the whole mask.
                const selectMask = event => {
                    const input = event.target;
                    if (!input.matches("input") || input.value !== dialog.dataset.mask) return;
                    if (event.type === "mousedown") event.preventDefault();
                    input.select();
                };
                for (const event of ["focusin", "mousedown", "beforeinput"]) {
                    dialog.addEventListener(event, selectMask, true);
                }
                dialog.addEventListener("keydown", event => {
                    if (event.target.matches("input") && event.key === "Enter" && !event.isComposing) {
                        event.preventDefault();
                        document.getElementById("model-save").click();
                    }
                });
            }
            if (visible && dash_clientside.callback_context.triggered_id !== "model-cancel") {
                dialog.showModal();
            } else {
                dialog.close();
            }
            return String(dialog.open);
        }
        """,
        Output("model-open", "aria-expanded"),
        Input("model-visible", "data"),
        Input("model-cancel", "n_clicks"),
    )
    return models
