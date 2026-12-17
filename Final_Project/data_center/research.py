"""Editable research plans, experiment history and background runs in Dash."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.development.base_component import Component
from dash.exceptions import PreventUpdate

from .market import MarketReader
from .research_results import preview, result
from .runtime import DataCenter

if TYPE_CHECKING:
    from orchestration import ResearchService

MODES = {
    "compare": "双均线对比",
    "backtest": "单策略回测",
    "baseline": "持有基准",
    "predict": "涨跌预测",
    "st_enter": "ST 戴帽事件",
    "st_exit": "ST 摘帽事件",
}
COSTS = {
    "commission_bps": ("佣金 · bp", 3),
    "sell_tax_bps": ("卖出税费 · bp", 10),
    "slippage_bps": ("滑点 · bp", 2),
    "annual_risk_free_rate": ("年化无风险利率", 0.02),
}
FIELDS = (
    "mode", "symbol", "start", "end", "oos_start", "fast", "slow",
    "fast2", "slow2", "extra", "formula", "horizon", "window", *COSTS,
)


@lru_cache(maxsize=1)
def _service() -> ResearchService:
    # Avoid creating a workspace during ordinary visits to the market pages.
    from orchestration import ResearchService

    return ResearchService()


def _history() -> list[dict[str, str]]:
    """Build recent choices labeled by time, method, symbol and short run ID."""
    options = []
    for run in _service().history(limit=20):
        params = run["params"]
        mode = MODES.get(params.get("mode"), "研究")
        created = str(run["created_at"]).replace("T", " ")[:16]
        name = "" if mode.startswith("ST") else params.get("symbol", "")
        options.append({
            "label": f"{created} · {mode} {name} · {run['run_id'][:6]}",
            "value": run["run_id"],
        })
    return options


def form_params(values: dict[str, Any]) -> dict[str, Any]:
    """Extract the visible controls only, ignoring stale hidden field values.

    Args:
        values: Current form keyed by FIELDS.

    Returns:
        Explicit parameters for the selected research method.
    """
    mode = values["mode"]
    params = {key: values[key] for key in ("mode", "start", "end")}
    if mode.startswith("st_"):
        return {**params, "window": values["window"]}

    params["symbol"] = values["symbol"]
    if mode == "predict":
        params["horizon"] = values["horizon"]
    if mode in {"compare", "backtest"}:
        params.update({key: values[key] for key in COSTS})
        if values.get("oos_start"):
            params["oos_start"] = values["oos_start"]
        formula = (values.get("formula") or "").strip()
        if mode == "backtest" and formula:
            params["formula"] = formula
        else:
            suffixes = ("", "2") if mode == "compare" else ("",)
            params["variants"] = [
                {"fast": values[f"fast{s}"], "slow": values[f"slow{s}"]}
                for s in suffixes
            ]
            if mode == "compare" and (values.get("extra") or "").strip():
                for pair in re.split("[,，]", values["extra"]):
                    match = re.fullmatch(r"\s*(\d+)\s*[/／]\s*(\d+)\s*", pair)
                    if not match:
                        raise ValueError("额外均线请使用 5/30, 10/90 的格式。")
                    params["variants"].append({"fast": int(match[1]), "slow": int(match[2])})
    return params


def _values(defaults: dict, params: dict) -> list:
    """Unpack the persisted plan for editing.

    Args:
        defaults: Flat initial values for this URL.
        params: Submitted plan, possibly containing nested MA variants.

    Returns:
        Ordered field values suitable for Dash callback outputs.
    """
    values = {**defaults, **params}
    if not values.get("symbol"):
        values["symbol"] = defaults.get("symbol")
    values["extra"] = ", ".join(
        f"{pair['fast']}/{pair['slow']}" for pair in (params.get("variants") or [])[2:]
    )
    for variant, suffix in zip(params.get("variants") or [], ("", "2")):
        for name in ("fast", "slow"):
            values[name + suffix] = variant[name]
    return [values.get(key) for key in FIELDS]


def _field(label: str, control: Component) -> html.Label:
    return html.Label([html.Span(label, className="field-label"), control], className="rs-field")


def _inputs(labels: dict[str, str], defaults: dict) -> html.Div:
    """Build a compact group of typed controls.

    Args:
        labels: Field keys and labels in display order.
        defaults: Initial field values.

    Returns:
        Responsive grid of text or numeric inputs.
    """
    controls = []
    for key, label in labels.items():
        is_date = key in {"start", "end", "oos_start"}
        control = dcc.Input(
            id=f"rs-{key}",
            type="text" if is_date else "number",
            value=defaults.get(key),
            placeholder="自动切分" if key == "oos_start" else None,
            debounce=True,
            step="any" if key in COSTS else 1,
        )
        controls.append(_field(label, control))
    return html.Div(controls, className="rs-fields")


def _editor(defaults: dict, options: dict) -> html.Section:
    """Create the planning and manual run form.

    Args:
        defaults: URL-derived editable parameters.
        options: Dated symbol and name choices.

    Returns:
        Research controls with conditional sections for each mode.
    """
    return html.Section([
        html.H2("研究方案"),
        _field("研究问题（可选）", dcc.Textarea(
            id="rs-query",
            placeholder="例如，比较贵州茅台的 20/120 和 10/60 双均线策略",
            rows=3,
            maxLength=1500,
        )),
        html.Button("从问题生成方案", id="rs-plan", className="rs-secondary"),
        html.P("已配置在线模型时，生成方案会发送问题文本。直接按表单运行无需模型。", className="note"),
        html.Div(id="rs-feedback", role="status"),
        html.Hr(),
        _field("研究方法", dcc.Dropdown(
            id="rs-mode",
            options=MODES,
            value=defaults["mode"],
            clearable=False,
            searchable=False,
        )),
        html.Div(_field("股票名称或代码", dcc.Dropdown(
            id="rs-symbol",
            options=options,
            value=defaults["symbol"],
            clearable=False,
        )), id="rs-stock"),
        _inputs({"start": "起始日", "end": "截止日"}, defaults),
        html.Div([
            _inputs({"fast": "快线 A · 日", "slow": "慢线 A · 日"}, defaults),
            html.Div([
                _inputs({"fast2": "快线 B · 日", "slow2": "慢线 B · 日"}, defaults),
                _field("额外组合（可选）", dcc.Input(
                    id="rs-extra", type="text", placeholder="5/30, 10/90",
                )),
            ], id="rs-pair"),
        ], id="rs-ma"),
        html.Div([
            _field("自定义持仓信号（替代均线）", dcc.Input(
                id="rs-formula",
                placeholder="mean(close, 20) > mean(close, 120)",
                type="text",
            )),
            html.P("留空使用均线。信号为真时持有，仅支持受限表达式。", className="note"),
        ], id="rs-signal", hidden=True),
        html.Details([
            html.Summary("样本切分与交易成本"),
            _inputs({"oos_start": "样本外起点 · YYYY-MM-DD"}, defaults),
            _inputs({key: label for key, (label, _) in COSTS.items()}, defaults),
            html.P("1 bp = 0.01%，无风险利率使用小数。", className="note"),
        ], id="rs-costs"),
        html.Div(_inputs({"horizon": "预测周期 · 交易日"}, defaults), id="rs-ml", hidden=True),
        html.Div([
            _inputs({"window": "事件后窗口 · 交易日"}, defaults),
            html.P("全市场事件，采用同行业基准计算描述性 CAR。", className="note"),
        ], id="rs-st", hidden=True),
        html.Hr(),
        html.Button("运行研究", id="rs-run", className="rs-primary"),
        html.Button(
            "取消运行",
            id="rs-cancel",
            className="rs-secondary",
            hidden=True,
        ),
        html.Div(id="rs-error", role="alert"),
        html.P("按上方表单执行。修改历史方案后运行将保留原记录。", className="note"),
    ], className="rs-editor panel")


def research_page(reader: MarketReader, days: list[str], params: dict[str, str]) -> list[Component]:
    """Open a research editor for a market session or linked stock.

    Args:
        reader: Active market reader.
        days: Available trading days in descending ISO order.
        params: URL fields from the selected stock and date range.

    Returns:
        Page heading, history selector, parameter editor and result area.
    """
    end = params.get("date", days[0])
    symbols = reader.stock_options(end)
    default_symbol = "600519.SH" if "600519.SH" in symbols else next(iter(symbols))
    symbol = params.get("item", default_symbol)
    if symbol not in symbols:
        return [html.P(f"{end} 未找到 {symbol}，请从个股详情重新选择。", className="empty")]

    defaults = {
        "mode": "compare",
        "symbol": symbol,
        "start": params.get("start") or days[min(days.index(end) + 503, len(days) - 1)],
        "end": end,
        "fast": 20, "slow": 120, "fast2": 10, "slow2": 60,
        "window": 20, "horizon": 5,
        **{key: value for key, (_, value) in COSTS.items()},
    }
    options = {key: params[key] for key in ("item", "date", "start") if key in params}
    chat_url = "?" + urlencode({"view": "research", **options})
    return [
        dcc.Store(id="rs-defaults", data=defaults),
        dcc.Store(id="rs-origin", data="表单"),
        dcc.Interval(id="rs-tick", interval=1200, disabled=True),
        html.Div([
            html.Div([
                dcc.Link("← 返回研究对话", href=chat_url, className="chat-return"),
                html.H1("参数研究"),
                html.P(f"本地行情 · {days[-1]} 至 {days[0]}"),
            ]),
            _field("历史研究 · 清空选择以新建", dcc.Dropdown(
                id="rs-history",
                options=_history(),
                placeholder="新研究",
                clearable=True,
                optionHeight=50,
            )),
        ], className="heading rs-heading"),
        html.Div([
            _editor(defaults, symbols),
            html.Div([
                html.Div(id="rs-preview"),
                html.Div(id="rs-result", role="status"),
            ], className="rs-work"),
        ], className="rs-grid"),
    ]


def register_research(app: Dash, center: DataCenter) -> None:
    """Register page-local callbacks for plan editing and asynchronous execution.

    Args:
        app: Dash application with dynamic page callbacks enabled.
        center: Existing coordinator for preview reads and manual data sync.

    Returns:
        None. Callbacks are installed on app.
    """
    fields = {key: State(f"rs-{key}", "value") for key in FIELDS}
    sections = ("stock", "ma", "pair", "signal", "costs", "ml", "st")

    @app.callback(
        [Output(f"rs-{name}", "hidden") for name in sections],
        Input("rs-mode", "value"),
        Input("rs-formula", "value"),
    )
    def visible(mode: str, formula: str | None) -> tuple:
        is_event = mode.startswith("st_")
        is_strategy = mode in {"backtest", "compare"}
        use_formula = mode == "backtest" and bool((formula or "").strip())
        return (
            is_event, not is_strategy or use_formula, mode != "compare",
            mode != "backtest", not is_strategy, mode != "predict", not is_event,
        )

    @app.callback(
        Output("rs-preview", "children"),
        Input("rs-history", "value"),
        Input("rs-mode", "value"),
        Input("rs-symbol", "value"),
        Input("rs-start", "value"),
        Input("rs-end", "value"),
    )
    def show_preview(
        run_id: str | None,
        mode: str,
        symbol: str,
        start: str,
        end: str,
    ) -> Component | None:
        """Show the selected instrument only while editing a new research plan.

        Args:
            run_id: Selected historical run or None.
            mode: Research method.
            symbol: Stock identifier.
            start: Requested first session.
            end: Requested last session.

        Returns:
            Input preview for a new plan or None when viewing a previous run.
        """
        if run_id:
            return None
        return preview(center, {"mode": mode, "symbol": symbol, "start": start, "end": end})

    @app.callback(
        output=[
            *[Output(f"rs-{key}", "value") for key in FIELDS],
            Output("rs-query", "value"),
            Output("rs-origin", "data"),
            Output("rs-feedback", "children"),
        ],
        inputs={
            "plan": Input("rs-plan", "n_clicks"),
            "run_id": Input("rs-history", "value"),
            "form": fields,
            "query": State("rs-query", "value"),
            "defaults": State("rs-defaults", "data"),
        },
        prevent_initial_call=True,
        running=[(Output("rs-plan", "disabled"), True, False)],
    )
    def prepare(
        plan: int,
        run_id: str | None,
        form: dict,
        query: str | None,
        defaults: dict,
    ) -> list:
        """Load saved parameters or translate a research question into an editable plan.

        Args:
            plan: Generation button click count.
            run_id: History selection.
            form: Current values for the visible and hidden fields.
            query: Optional natural-language question.
            defaults: Initial form values.

        Returns:
            Edited controls, question, planning source and user-facing feedback.
        """
        try:
            if ctx.triggered_id == "rs-plan" and plan:
                if not (query or "").strip():
                    raise ValueError("请先输入研究问题，或直接按表单运行。")
                params = _service().plan(query, form_params(form))
                source = params.get("plan_mode", "本地规则")
                message = f"{source}已填入下方参数，请核对后运行。"
            elif run_id:
                saved = _service().get(run_id)
                query = saved["query"]
                params = saved["params"]
                source = saved.get("plan_mode", "表单")
                message = "已载入历史参数。右侧结果对应原始方案。"
            else:
                params, query, source, message = {}, "", "表单", ""
            return [*_values(defaults, params), query, source, message]
        except (ValueError, KeyError, RuntimeError, OSError) as error:
            return [no_update] * (len(FIELDS) + 2) + [f"无法载入方案，请检查输入。{error}"]

    @app.callback(
        output=[
            Output("rs-history", "options"),
            Output("rs-history", "value"),
            Output("rs-error", "children"),
        ],
        inputs={
            "run": Input("rs-run", "n_clicks"),
            "cancel": Input("rs-cancel", "n_clicks"),
            "form": fields,
            "query": State("rs-query", "value"),
            "origin": State("rs-origin", "data"),
            "run_id": State("rs-history", "value"),
        },
        prevent_initial_call=True,
    )
    def launch(
        run: int,
        cancel: int,
        form: dict,
        query: str | None,
        origin: str,
        run_id: str | None,
    ) -> tuple:
        """Submit a variant or request cancellation without blocking the polling callback.

        Args:
            run: Run button click count.
            cancel: Cancel button click count.
            form: Current editor values.
            query: Optional question associated with the form.
            origin: Planning method.
            run_id: Selected experiment to fork or cancel.

        Returns:
            Updated history, selected ID and an optional error notice.
        """
        try:
            if ctx.triggered_id == "rs-cancel" and cancel and run_id:
                _service().cancel(run_id)
                return no_update, no_update, ""
            if ctx.triggered_id != "rs-run" or not run:
                raise PreventUpdate
            if center.status.running:
                raise ValueError("行情同步中，请稍后重试。")
            params = form_params(form)
            params["plan_mode"] = origin
            parent = run_id if run_id and _service().get(run_id)["status"] == "succeeded" else None
            identifier = _service().submit(query or "", params, parent)
            return _history(), identifier, ""
        except (ValueError, KeyError, RuntimeError, OSError) as error:
            return no_update, no_update, f"无法执行研究。{error}"

    @app.callback(
        Output("rs-result", "children"),
        Output("rs-tick", "disabled"),
        Output("rs-run", "disabled"),
        Output("rs-cancel", "hidden"),
        Input("rs-history", "value"),
        Input("rs-tick", "n_intervals"),
    )
    def poll(run_id: str | None, _ticks: int) -> tuple:
        if not run_id:
            return None, True, False, True
        try:
            record = _service().get(run_id)
            running = record["status"] in {"queued", "running"}
            return result(_service(), record), not running, running, not running
        except (ValueError, KeyError, RuntimeError, OSError) as error:
            return html.P(f"无法读取实验结果。{error}", className="empty"), True, False, True

    @app.callback(
        Output("rs-answer", "children"),
        Input("rs-check", "n_clicks"),
        Input("rs-question", "n_submit"),
        State("rs-question", "value"),
        State("rs-run-ref", "data"),
        State("rs-history", "value"),
        prevent_initial_call=True,
    )
    def answer(
        clicks: int | None,
        submitted: int | None,
        question: str | None,
        run_id: str,
        selection: str | None,
    ) -> Component:
        """Answer using saved evidence, never the editable parameters.

        Args:
            clicks: Count of explicit lookup requests.
            submitted: Count of Enter key submissions.
            question: Short question for this experiment.
            run_id: Identifier bound to the visible results.
            selection: Current history choice, which may be changing.

        Returns:
            Source-bound answer or an inline correction message.
        """
        if not (clicks or submitted) or not run_id or run_id != selection:
            raise PreventUpdate
        text = (question or "").strip()
        if not text or len(text) > 300:
            return html.P("请输入 1 至 300 个字符的核对问题。", role="alert")
        try:
            response = _service().answer(run_id, text)
        except (ValueError, KeyError, RuntimeError, OSError) as error:
            return html.P(str(error), role="alert")
        return html.Div([html.Strong(f"{run_id[:8]} · {text}"), html.P(response)])
