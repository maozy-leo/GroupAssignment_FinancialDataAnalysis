"""Interactive factor-test setup and asynchronous results."""

from __future__ import annotations

from ..interface.stock_selection import stock_option

from datetime import date, timedelta
from typing import TYPE_CHECKING

from dash import Dash, Input, Output, State, dcc, html, no_update
from dash.exceptions import PreventUpdate

from .. import studio_views, views
from ..market import DEFAULT_SYMBOLS
from .lab import sector_pools, validate_request
from . import portfolio_ui

if TYPE_CHECKING:
    from ..service import ResearchService


_FIELD_MEANINGS = {
    "BaoStock.query_history_k_data_plus: pbMRQ": "以股票市值与最近披露的净资产相比。净资产为正时，倍数越高表示每元账面权益对应的市场价格越高。",
    "BaoStock.query_history_k_data_plus: pcfNcfTTM": "将市值与过去十二个月的现金流量净额相比。净额为负或接近零时，比值的大小难以直接解释为估值高低。",
    "BaoStock.query_history_k_data_plus: peTTM": "以过去十二个月的利润衡量市场定价。亏损公司的负值会排在正值之前，使用低值优先时应注意样本构成。",
    "BaoStock.query_history_k_data_plus: psTTM": "用股票市值除以过去十二个月的营业收入，衡量每元收入对应的市场价格。",
    "BaoStock.query_history_k_data_plus: turn": "反映当日成交股数相对流通股本的比例，数值越高表示换手越充分。",
    "(adj_close - adj_open) / adj_open": "数值为正表示收盘价高于开盘价，绝对值衡量日内实体相对开盘价的大小。",
    "BollingerBands(adj_close, window=20, window_dev=2).bollinger_pband()": "计算收盘价在布林带中的相对位置。0 对应下轨，1 对应上轨，越过上下轨会得到区间外的数值。",
    "ta.trend.EMAIndicator(adj_close, window=20).ema_indicator()": "对近期收盘价给予较大权重。指标保留价格单位，按原值跨股票排序会受到股价水平影响。",
    "MFIIndicator(high, low, close, volume, window=14).money_flow_index()": "用最高、最低和收盘价的均值与成交股数估算资金流，再比较典型价格上涨与下跌日的资金流量。接近 100 表示上涨方向占优。",
    "RSIIndicator(adj_close, window=14).rsi()": "比较最近价格上涨与下跌的平滑幅度。数值接近 100 表示近期上涨幅度占优，接近 0 表示下跌幅度占优。",
    "ta.momentum.WilliamsRIndicator(adj_high, adj_low, adj_close, lbp=14).williams_r()": "比较收盘价与窗口内最高、最低价的位置。接近 0 表示靠近区间高点，接近 −100 表示靠近低点。",
}


def revision_options(releases: list[dict]) -> list[dict]:
    """Build searchable options retaining the full immutable revision as the value."""
    options = [{"label": "按所选行情自动匹配", "value": ""}]
    for item in releases:
        revision = item["revision"]
        label = f"{revision[:15]}… · {item['symbol_count']} 只 · {item['start']} 至 {item['end']}"
        options.append(
            {"label": label, "value": revision, "search": f"{label} {revision}", "title": revision}
        )
    return options


def factor_description(definition: dict) -> html.Div:
    """Display the definition and decision-time convention for the chosen factor."""
    meaning = _FIELD_MEANINGS.get(definition["formula"])
    return html.Div(
        [
            html.Strong(definition["label"]),
            html.P(definition["description"]),
            *([html.P(meaning)] if meaning else []),
            html.P(f"单位：{definition['unit']}。可用时点：{definition['availability']}"),
            html.P(f"计算或来源字段：{definition['formula']}"),
            html.P(
                "选股方向由研究者设定。"
            ),
        ],
        className="catalog",
    )


def layout(service: ResearchService, query: dict[str, str]) -> list:
    """Display a factor test against local stocks with shared execution costs.

    Args:
        service: Quant Lab workspace.
        query: Optional factor and version passed from the library.

    Returns:
        Input controls, an active job monitor and the result area.
    """
    is_portfolio = query.get("mode") == "portfolio"
    header = [
        html.H1("日频回测"),
        html.Nav(
            [
                dcc.Link("因子检验", href="/backtest", className="" if is_portfolio else "active"),
                dcc.Link(
                    "组合与择时",
                    href="/backtest?mode=portfolio",
                    className="active" if is_portfolio else "",
                ),
            ],
            className="data-tabs",
        ),
    ]
    if is_portfolio:
        return [*header, *portfolio_ui.layout(service)]
    universe = service.universe()
    catalog = service.factor_catalog()
    options = [
        {"label": f"{item['label']} · {item['factor_key']}", "value": item["factor_key"]}
        for item in catalog
    ]
    key = query.get("factor") or ("baostock.pb_mrq" if options else None)
    revision = query.get("revision") or ""
    definition = next((item for item in catalog if item["factor_key"] == key), None)
    releases = service.factors.library.revisions(key) if definition else []
    if definition is None or (revision and revision not in {item["revision"] for item in releases}):
        return [
            *header,
            views.card(
                "无法载入指定因子版本",
                html.P(
                    f"因子 {key} 与所选版本 {revision} 在本地没有对应的发布记录。", role="alert"
                ),
                dcc.Link("重新选择回测因子", href="/backtest"),
            )
        ]
    if revision:
        definition = next(item["definition"] for item in releases if item["revision"] == revision)
    dates = service.warehouse_status()
    end = service.hub.day().get("date") or dates.get("end") or date.today().isoformat()
    start = max(
        dates.get("start") or "2020-01-01",
        (date.fromisoformat(end) - timedelta(days=365)).isoformat(),
    )
    last = service.jobs.latest("factor_backtest")
    return [
        *header,
        dcc.Store(id="bt-job", data=last["id"] if last else None),
        dcc.Interval(id="bt-poll", interval=4000),
        views.card(
            "因子与股票池",
            html.Div(
                [
                    views.field(
                        "因子",
                        dcc.Dropdown(
                            id="bt-factor",
                            options=options,
                            value=key,
                            clearable=False,
                        ),
                    ),
                    views.field(
                        "因子数据版本",
                        dcc.Dropdown(
                            id="bt-version",
                            value=revision,
                            options=revision_options(releases),
                            searchable=True,
                            clearable=False,
                        ),
                    ),
                ],
                className="grid-main",
            ),
            html.Div(id="bt-factor-definition", children=factor_description(definition)),
            html.Div(
                [
                    views.field("评估起点", dcc.Input(id="bt-start", type="date", value=start)),
                    views.field("评估终点", dcc.Input(id="bt-end", type="date", value=end)),
                    views.field(
                        "选股方向",
                        dcc.Dropdown(
                            id="bt-order",
                            options=[
                                {"label": "低值优先", "value": "ascending"},
                                {"label": "高值优先", "value": "descending"},
                            ],
                            value="ascending",
                            clearable=False,
                        ),
                    ),
                    views.field(
                        "持股数",
                        dcc.Input(
                            id="bt-k",
                            type="number",
                            min=1,
                            step=1,
                            value=3,
                        ),
                    ),
                    views.field(
                        "调仓",
                        dcc.Dropdown(
                            id="bt-frequency",
                            options=[
                                {"label": s, "value": v}
                                for s, v in [
                                    ("每月", "monthly"),
                                    ("每周", "weekly"),
                                    ("每日", "daily"),
                                ]
                            ],
                            value="daily",
                            clearable=False,
                        ),
                    ),
                ],
                className="parameter-grid",
            ),
            views.field(
                "股票选择方式",
                dcc.RadioItems(
                    id="bt-pool-mode",
                    options=[
                        {"label": "手动选择", "value": "manual"},
                        {"label": "按起点行业批量选择", "value": "industry"},
                    ],
                    value="manual",
                    inline=True,
                ),
            ),
            html.Div(
                [
                    views.field(
                        "起点行业", dcc.Dropdown(id="bt-sector", placeholder="搜索行业代码或名称")
                    ),
                    html.Div(id="bt-sector-status", role="status"),
                ],
                id="bt-sector-controls",
                style={"display": "none"},
            ),
            dcc.Store(id="bt-sector-data"),
            dcc.Store(id="bt-sector-applied"),
            views.field(
                "本次回测股票（可增删）",
                dcc.Dropdown(
                    id="bt-symbols",
                    multi=True,
                    value=list(DEFAULT_SYMBOLS),
                    options=[
                        stock_option(r["symbol"], r["name"])
                        for r in universe
                    ],
                ),
            ),
            html.Div(id="bt-selected-count", role="status"),
            html.Details(
                [
                    html.Summary("资金、成本与因子检验"),
                    html.Div(
                        [
                            views.field(
                                label,
                                dcc.Input(
                                    id=field_id,
                                    type="number",
                                    min=low,
                                    max=high,
                                    step=step,
                                    value=value,
                                ),
                            )
                            for label, field_id, low, high, step, value in [
                                ("初始资金（元）", "bt-capital", 1000, 1e12, 1000, 1000000),
                                ("佣金（bp）", "bt-commission", 0, 100, 0.1, 2.5),
                                ("最小佣金（元）", "bt-minfee", 0, 1000, 0.1, 5),
                                ("滑点（bp）", "bt-slippage", 0, 100, 0.1, 5),
                                ("单股权重上限", "bt-cap", 0.001, 1, 0.01, 1),
                                ("检验期限（交易日）", "bt-horizon", 1, 63, 1, 1),
                                ("分组数", "bt-groups", 2, 10, 1, 5),
                            ]
                        ],
                        className="parameter-grid",
                    ),
                ],
                className="catalog",
            ),
            html.Button("运行因子回测", id="bt-start-job", className="btn"),
            html.Div(id="bt-error", role="alert"),
        ),
        html.Div(id="bt-result", role="status"),
    ]


def register(app: Dash, service: ResearchService) -> None:
    """Connect the factor form and progress monitor to the shared workspace.

    Args:
        app: Main Dash application.
        service: Workspace used by both interactive and independent research.
    """

    portfolio_ui.register(app, service)

    @app.callback(
        Output("bt-version", "options"),
        Output("bt-version", "value"),
        Input("bt-factor", "value"),
        State("bt-version", "value"),
    )
    def versions(key: str, current: str | None) -> tuple:
        releases = service.factors.library.revisions(key)
        value = current if current in {row["revision"] for row in releases} else ""
        return revision_options(releases), value

    @app.callback(
        Output("bt-factor-definition", "children"),
        Input("bt-factor", "value"),
        Input("bt-version", "value"),
    )
    def explain(key: str, revision: str | None) -> html.Div | str:
        if revision:
            try:
                definition = service.factors.library.describe(key, revision)["definition"]
            except ValueError as error:
                return str(error)
        else:
            definition = next(
                item for item in service.factor_catalog() if item["factor_key"] == key
            )
        return factor_description(definition)

    @app.callback(
        Output("bt-sector-controls", "style"),
        Output("bt-sector", "options"),
        Output("bt-sector-data", "data"),
        Input("bt-pool-mode", "value"),
        Input("bt-start", "value"),
        Input("bt-end", "value"),
    )
    def industries(mode: str, start: str, end: str) -> tuple:
        if mode != "industry":
            return {"display": "none"}, [], {}
        try:
            data = sector_pools(service, start, end)
        except ValueError as error:
            return {}, [], {"error": str(error)}
        options = [{"label": name, "value": name} for name in data["pools"]]
        return {}, options, data

    @app.callback(
        Output("bt-symbols", "value"),
        Output("bt-sector-status", "children"),
        Output("bt-sector-applied", "data"),
        Input("bt-sector-data", "data"),
        Input("bt-sector", "value"),
        State("bt-pool-mode", "value"),
    )
    def select_industry(data: dict | None, industry: str | None, mode: str) -> tuple:
        if mode != "industry":
            return no_update, "", None
        data = data or {}
        pool = data.get("pools", {}).get(industry)
        if not pool:
            return [], data.get("error") or "请选择评估起点已有记录的行业。", None
        stocks = pool["symbols"]
        note = (
            f"行业快照 {data['vintage']}，起点在市名单 {data['member_date']}。"
            f"有可用价格历史（含预热期）的股票选入 {len(stocks)} 只，"
            f"起点已分类的该行业应有 {pool['expected']} 只。"
            "区间内退市的股票保留。切换日期或行业会重新选入。"
        )
        applied = {"industry": industry, "start": data["start"], "end": data["end"]}
        return stocks, note, applied

    @app.callback(Output("bt-selected-count", "children"), Input("bt-symbols", "value"))
    def selected_count(symbols: list[str] | None) -> str:
        return f"将按此处的 {len(symbols or [])} 个具体股票代码提交并冻结。"

    fields = [
        "bt-factor",
        "bt-version",
        "bt-start",
        "bt-end",
        "bt-symbols",
        "bt-order",
        "bt-frequency",
        "bt-k",
        "bt-capital",
        "bt-commission",
        "bt-minfee",
        "bt-slippage",
        "bt-cap",
        "bt-horizon",
        "bt-groups",
    ]

    @app.callback(
        Output("bt-job", "data"),
        Output("bt-error", "children"),
        Input("bt-start-job", "n_clicks"),
        *[State(key, "value") for key in fields],
        State("bt-pool-mode", "value"),
        State("bt-sector", "value"),
        State("bt-sector-applied", "data"),
        prevent_initial_call=True,
    )
    def start(clicks: int, *values: object) -> tuple:
        if not clicks:
            raise PreventUpdate
        form = dict(zip(fields, values[:-3], strict=True))
        mode, industry, applied = values[-3:]
        if mode == "industry" and applied != {
            "industry": industry,
            "start": form["bt-start"],
            "end": form["bt-end"],
        }:
            return no_update, "请等待行业和日期更新并选择起点行业，或切换到手动选择。"
        request = {
            "factor_key": form["bt-factor"],
            "library_revision": form["bt-version"],
            "start": form["bt-start"],
            "end": form["bt-end"],
            "symbols": form["bt-symbols"],
            "options": {
                name: form[key]
                for name, key in [
                    ("direction", "bt-order"),
                    ("frequency", "bt-frequency"),
                    ("top_k", "bt-k"),
                    ("initial_capital", "bt-capital"),
                    ("commission_bps", "bt-commission"),
                    ("minimum_commission", "bt-minfee"),
                    ("slippage_bps", "bt-slippage"),
                    ("max_weight", "bt-cap"),
                    ("horizon", "bt-horizon"),
                    ("groups", "bt-groups"),
                ]
            },
        }
        try:
            payload = validate_request(service, request)
            return service.jobs.submit("factor_backtest", payload)["id"], ""
        except (KeyError, ValueError) as error:
            return no_update, str(error)

    @app.callback(
        Output("bt-result", "children"),
        Output("bt-poll", "disabled"),
        Input("bt-job", "data"),
        Input("bt-poll", "n_intervals"),
    )
    def result(identifier: str | None, _tick: int) -> tuple:
        if not identifier:
            return "", True
        job = service.jobs.get(identifier)
        if job["status"] == "running":
            return html.P("正在读取本地因子、回放成交并计算对照组。"), False
        if job["status"] == "failed":
            return html.P(job["error"], className="problem"), True
        run = service.get_run(job["result"]["run_id"])
        return [
            studio_views.results(service, run),
            *views.signal_validation(service, run, "input_factor"),
            studio_views.inspector_links(run),
        ], True
