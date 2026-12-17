"""Compose the market pages and date-preserving dashboard navigation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from urllib.parse import urlencode

import pandas as pd
from dash import dash_table, dcc, html
from dash.dash_table.Format import Format, Group, Scheme
from dash.development.base_component import Component

from . import charts
from .heatmaps import market_maps
from .market import MarketReader

PAGES = {
    "market": "市场总览",
    "industry": "行业行情",
    "stock": "个股详情",
    "research": "智能研究",
}
PERIODS = {"60": "近 60 个交易日", "year": "近一年", "all": "全部历史"}
BASIS = {"adjusted": "前复权", "raw": "未复权"}


def page_url(view: str, day: str | None, item: str | None = None) -> str:
    """Build a dashboard URL, preserving a pinned date or following the latest.

    Args:
        view: Page key in PAGES.
        day: ISO trading date, or None to follow the latest.
        item: Optional industry label or stock code.

    Returns:
        Relative URL usable by Dash links and regular table hyperlinks.
    """
    params = {"view": view}
    if day:
        params["date"] = day
    if item:
        params["item"] = item
    return "?" + urlencode(params)


def picker(
    key: str,
    label: str,
    options: Mapping[str, str] | Sequence[str],
    value: str | None,
) -> html.Div:
    """Create a labeled selector whose value maps to a URL parameter.

    Args:
        key: URL parameter name.
        label: Visible field label.
        options: Ordered values or a value-to-label mapping.
        value: Currently displayed option.

    Returns:
        Field wrapper with a searchable dropdown for long option lists.
    """
    choices = (
        [{"value": option, "label": text} for option, text in options.items()]
        if isinstance(options, Mapping) else list(options)
    )
    return html.Div([
        html.Span(label, className="field-label"),
        dcc.Dropdown(
            id={"type": "filter", "key": key},
            options=choices,
            value=value,
            searchable=len(options) > 10,
            clearable=False,
            placeholder=f"选择{label}",
        ),
    ], className=f"field field-{key}")


def card(label: str, value: str, detail: str) -> html.Div:
    """Color signed returns consistently with the market heatmaps.

    Args:
        label: Display name and units.
        value: Formatted metric, with an explicit sign for returns.
        detail: Relevant scope or sample information.

    Returns:
        Summary card using the local red-up and green-down convention.
    """
    tone = ""
    if value.endswith("%") and value not in {"+0.00%", "-0.00%"}:
        tone = {"+": "up", "-": "down"}.get(value[:1], "")
    return html.Div([
        html.Span(label, className="card-label"),
        html.Strong(value, className=tone),
        html.Small(detail),
    ], className="metric-card")


def panel(title: str, content: Component, note: str = "") -> html.Section:
    return html.Section([
        html.H2(title), html.P(note, className="note") if note else None, content,
    ], className="panel")


def number(value: float, fmt: str = ",.2f") -> str:
    return "—" if pd.isna(value) else format(value, fmt)


def table(
    frame: pd.DataFrame,
    columns: dict[str, str],
    link_key: str,
    target: str,
    day: str | None,
) -> dash_table.DataTable:
    """Build a paginated, numerically sortable table with drill-down links.

    Args:
        frame: Rows for the selected session, amounts already scaled to display units.
        columns: Field keys mapped to column headings including units.
        link_key: Field containing the industry name or stock code.
        target: Destination page of the first column.
        day: Pinned ISO trading date, or None to follow the latest session.

    Returns:
        Table with numeric formatting and same-tab navigation.
    """
    rows = frame[list(columns)].copy()
    rows[link_key] = [
        f"[{label}]({page_url(target, day, label)})" for label in rows[link_key]
    ]
    specs = []
    for key, label in columns.items():
        spec = {"id": key, "name": label}
        if key == link_key:
            spec.update(type="text", presentation="markdown")
        elif pd.api.types.is_numeric_dtype(rows[key]):
            fmt = Format(
                precision=2,
                scheme=Scheme.fixed,
                nully="—",
                group=Group.yes,
            )
            if key in {"members", "observed", "advancing", "declining"}:
                fmt = fmt.precision(0)
            if key in {"mean_return", "change"}:
                fmt = fmt.scheme(Scheme.percentage)
            spec.update(type="numeric", format=fmt)
        specs.append(spec)

    return dash_table.DataTable(
        data=rows.astype(object).where(rows.notna(), None).to_dict("records"),
        columns=specs,
        sort_action="native",
        page_action="native",
        page_size=12,
        markdown_options={"link_target": "_self"},
        style_table={"overflowX": "auto"},
    )


@dataclass
class Page:
    """Page contents and displayed filter values used to detect user edits."""

    content: list[Component]
    filters: dict[str, str | None]


def market_page(reader: MarketReader, day: str, pinned: str | None) -> Page:
    """Build breadth, return distribution and the complete sortable industry ranking.

    Args:
        reader: Open project database reader.
        day: Actual ISO trading date.
        pinned: Date to preserve in links or None for latest.

    Returns:
        Market page with drill-down links to industry views.
    """
    summary = reader.overview(day)
    market = summary.iloc[0]
    sectors = summary.iloc[1:].copy()
    maps = market_maps(sectors, day)
    sectors["amount"] /= 1e8
    positive, flat, negative = (int(market[key]) for key in ("advancing", "flat", "declining"))
    breadth = [("上涨", positive, "up"), ("平盘", flat, "flat"), ("下跌", negative, "down")]
    unobserved = int(market.members - market.observed - market.suspended)

    cards = html.Div([
        card("两市成交额（亿元）", number(market.amount / 1e8), "沪深普通 A 股"),
        card("涨跌幅中位数", number(market.median_return, "+.2%"), f"{market.observed:,.0f} 只有效样本"),
        card("上涨家数", f"{positive:,}", f"下跌 {negative:,} 只"),
        card("当日股票数", f"{market.members:,.0f}", f"停牌 {market.suspended:,.0f} 只"),
    ], className="cards")

    breadth_panel = panel("市场涨跌家数", html.Div([
        html.Div([
            html.Span(style={"flexGrow": count}, className=tone)
            for _, count, tone in breadth if count
        ], className="breadth-bar"),
        html.Div([
            html.Div([
                html.Span(label, className=f"legend {tone}"),
                html.B(f"{count:,}"),
                html.Small(number(count / market.observed, ".1%") if market.observed else "—"),
            ], className="breadth-row") for label, count, tone in breadth
        ]),
    ]), f"按有效涨跌幅统计 · 停牌 {market.suspended:,.0f} 只 · 其余无有效收益 {unobserved:,} 只")
    ranking = table(
        sectors,
        {"industry": "行业", "mean_return": "等权涨跌幅", "amount": "成交额（亿元）",
         "advancing": "上涨", "declining": "下跌", "observed": "有效样本", "members": "成分数"},
        "industry",
        "industry",
        pinned,
    )
    return Page([
        cards,
        *maps,
        html.Div([
            panel("个股涨跌幅分布", charts.distribution(market), "复权收盘价日收益 · 单位：只"),
            breadth_panel,
        ], className="overview-charts"),
        panel("行业排行", ranking, "按行业等权日涨跌幅排序，可点击列名排序或选择行业查看成分股。"),
    ], {})


def window_start(days: list[str], day: str, period: str) -> str:
    """Resolve the inclusive start of the selected historical window.

    Args:
        days: All ISO trading dates in descending order.
        day: Selected ISO trading date in days.
        period: One of the PERIODS keys.

    Returns:
        ISO lower bound for queries ending at day.
    """
    if period == "all":
        return days[-1]
    if period == "year":
        anniversary = pd.Timestamp(day) - pd.DateOffset(years=1) + timedelta(days=1)
        return anniversary.date().isoformat()
    return days[min(days.index(day) + 59, len(days) - 1)]


@dataclass(frozen=True)
class Selection:
    """Validated session window and requested entity for one detail page."""

    day: str
    start: str
    period: str
    pinned: str | None
    item: str | None


def industry_page(reader: MarketReader, selection: Selection) -> Page:
    """Build the as-of industry summary, equal-weight history and constituent table.

    Args:
        reader: Open project database reader.
        selection: Date, optional industry and visible history window.

    Returns:
        Industry page or an explicit empty state for a missing dated classification.
    """
    sectors = reader.overview(selection.day).iloc[1:].set_index("industry")
    sectors = sectors.sort_values("amount", ascending=False)
    choices = sectors.index.tolist()
    industry = selection.item or choices[0]
    selected = industry if industry in choices else None
    controls = html.Div([
        picker(
            "item",
            "行业",
            choices,
            selected,
        ),
        picker(
            "period",
            "区间",
            PERIODS,
            selection.period,
        ),
    ], className="controls")
    page = Page([controls], {"item": selected, "period": selection.period})
    if selected is None:
        page.content.append(html.P(f"所选交易日没有「{industry}」的成分记录，请选择其他行业。"))
        return page

    sector = sectors.loc[industry]
    history = reader.industry_history(industry, selection.start, selection.day)
    members = reader.constituents(selection.day, industry)
    members["stock_name"] = members.stock_name.fillna("—")
    members[["amount", "total_market_cap"]] /= 1e8
    members["status"] = [
        "停牌" if not tradable else "ST" if is_st else "交易"
        for tradable, is_st in zip(members.tradable, members.is_st)
    ]
    page.content.extend([
        html.Div([
            card("等权涨跌幅", number(sector.mean_return, "+.2%"), "有效交易成分等权"),
            card("成交额（亿元）", number(sector.amount / 1e8), f"成分 {sector.members:,.0f} 只"),
            card("上涨 / 下跌", f"{sector.advancing:,.0f} / {sector.declining:,.0f}", f"平盘 {sector.flat:,.0f} 只"),
            card("有效收益样本", f"{sector.observed:,.0f}", f"停牌 {sector.suspended:,.0f} 只"),
        ], className="cards"),
        panel("行业累计收益与成交额", charts.industry_trend(history),
              "按各交易日行业归属等权计算，从区间首日收益起复利累计。"),
        panel("当日成分股", table(
            members,
            {"symbol": "股票代码", "stock_name": "证券简称", "status": "状态", "close": "收盘（元）", "change": "涨跌幅",
             "amount": "成交额（亿元）", "total_market_cap": "总市值（亿元）"},
            "symbol",
            "stock",
            selection.pinned,
        ), "证券简称按最近收录值展示。点击代码查看日 K 和指标历史。"),
    ])
    return page


def stock_page(reader: MarketReader, selection: Selection, params: dict[str, str]) -> Page:
    """Build the security search, daily candlesticks and selected fundamental series.

    Args:
        reader: Open project database reader.
        selection: Date, stock code and historical window.
        params: Request parameters for price basis and fundamental metric.

    Returns:
        Security page with an empty state if a dated observation is unavailable.
    """
    symbols = reader.stock_options(selection.day)
    symbol = selection.item or ("600000.SH" if "600000.SH" in symbols else next(iter(symbols)))
    selected = symbol if symbol in symbols else None
    basis = params.get("basis", "adjusted")
    metric = params.get("metric", "pe_ttm")
    basis = basis if basis in BASIS else "adjusted"
    metric = metric if metric in charts.METRICS else "pe_ttm"

    page = Page([html.Div([
        picker(
            "item",
            "股票名称或代码",
            symbols,
            selected,
        ),
        picker(
            "period",
            "区间",
            PERIODS,
            selection.period,
        ),
        picker(
            "basis",
            "价格口径",
            BASIS,
            basis,
        ),
        dcc.Link(
            "带入智能研究 →",
            href=page_url("research", selection.day, symbol) + "&start=" + selection.start,
            className="stock-research-link",
        ) if selected else None,
    ], className="controls")], {
        "item": selected, "period": selection.period, "basis": basis, "metric": metric,
    })
    if selected is None:
        page.content.append(html.P(f"所选交易日没有 {symbol} 的行情，请选择其他股票。"))
        return page

    full_history = reader.stock(symbol, selection.day)
    history = full_history.loc[full_history.date >= selection.start]
    latest = history.iloc[-1]
    status = "交易" if latest.tradable else "停牌"
    if latest.is_st:
        status += " · ST"
    label, unit = charts.METRICS[metric]
    metric_panel = html.Section([
        html.Div([
            html.H2("个股指标"),
            picker(
                "metric",
                "指标",
                {k: v[0] for k, v in charts.METRICS.items()},
                metric,
            ),
        ], className="panel-controls"),
        html.P(f"{label} · {unit} · 区间有效 {history[metric].count():,} 日", className="note"),
        charts.metric_chart(history, metric) if history[metric].notna().any()
        else html.P("所选区间暂无该指标的有效记录。", className="empty"),
    ], className="panel")
    industry = latest.industry if pd.notna(latest.industry) else "未分类"
    page.content.extend([
        html.Div([
            card("收盘价（元）", number(latest.close), f"未复权 · {status}"),
            card("日涨跌幅", number(latest.change, "+.2%"), "复权收盘价日收益"),
            card("当日成交额（亿元）", number(latest.amount / 1e8), industry),
            card("总市值（亿元）", number(latest.total_market_cap / 1e8),
                 f"流通 A 股 {number(latest.circulating_a_market_cap / 1e8)} 亿元"),
        ], className="cards"),
        panel(
            f"{symbols[symbol]} 日 K 与成交量",
            charts.candlesticks(full_history, history, adjusted=basis == "adjusted"),
            f"{BASIS[basis]} · {history.date.iloc[0]:%Y-%m-%d} 至 {selection.day} · 证券简称为最近收录值。"
            "点击 MA 图例可叠加多条均线，再次点击可隐藏。均线按有效交易日收盘价计算，满周期后显示。",
        ),
        metric_panel,
    ])
    return page
