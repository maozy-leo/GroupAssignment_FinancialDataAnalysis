"""Turnover-weighted industry and stock maps for a single trading session."""

from __future__ import annotations

from html import escape

import duckdb
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html
from dash.development.base_component import Component
from plotly.colors import sample_colorscale

from .market import STOCK_MAP_LIMIT
from .runtime import DataCenter, SyncInProgress

SCALE = ["#176553", "#66a793", "#e2e5df", "#d88879", "#ad393e"]
RETURN_LIMIT = 0.05
ORDER_LABELS = {"amount": "成交额从高到低", "gainers": "涨幅优先", "losers": "跌幅优先"}
# Keep the full classification in hover text and in the stable click target.
INDUSTRY_LABELS = {
    "A05": "农林牧渔辅助", "B06": "煤炭采选", "B07": "油气开采",
    "B08": "黑色金属采选", "B09": "有色金属采选", "B10": "非金属采选",
    "B11": "开采辅助", "C15": "酒饮茶", "C18": "服装服饰", "C19": "皮革制鞋",
    "C20": "木材加工", "C22": "造纸", "C23": "印刷复制", "C24": "文体用品",
    "C25": "燃料加工", "C26": "化工原料", "C29": "橡胶塑料", "C31": "钢铁冶炼",
    "C32": "有色冶炼", "C37": "运输设备", "C38": "电气设备", "C39": "计算机通信电子",
    "C42": "资源利用", "C43": "设备修理", "D44": "电力热力", "D45": "燃气供应",
    "D46": "水务", "E50": "建筑装饰", "G58": "联运代理", "G59": "装卸仓储",
    "I63": "电信广电", "I64": "互联网服务", "I65": "软件与信息服务",
    "M73": "研究与试验", "M75": "科技推广", "N76": "水利管理", "N77": "生态环保",
    "N78": "公共设施", "O81": "维修服务", "R86": "新闻出版", "R87": "广播影视",
}


def industry_label(industry: str) -> str:
    """Shorten a coded industry name for use inside a turnover-weighted rectangle."""
    code, name = industry[:3], industry[3:]
    if len(code) != 3 or not code[1:].isdigit() or not name:
        return industry
    return INDUSTRY_LABELS.get(code, name.removesuffix("制造业") or name)


def treemap(rows: pd.DataFrame, key: str) -> Component:
    """Render positive-turnover cells with a fixed, neutral-centered return scale.

    Args:
        rows: Stocks or industries with change as a fraction and amount in yuan.
        key: Unique cell identifier column, either symbol or industry.

    Returns:
        Clickable treemap or a dated empty state when no cell can be drawn.
    """
    cells = rows.loc[rows.change.notna() & rows.amount.gt(0)]
    if cells.empty:
        return html.P("当前范围内没有同时具备有效涨跌幅和正成交额的记录。", className="empty")

    is_industry = key == "industry"
    if is_industry:
        labels = cells.industry.map(industry_label)
        titles = cells.industry.map(escape)
        descriptions = [f"有效样本 {count:,} 只" for count in cells.observed]
    else:
        labels = cells.stock_name.fillna(cells.symbol.str[:6])
        titles = [
            f"{escape(name)} · {symbol}" if pd.notna(name) else symbol
            for name, symbol in zip(cells.stock_name, cells.symbol)
        ]
        descriptions = cells.industry.map(escape)

    # Let Plotly fit each label to its actual rectangle on every resize. Give
    # the smaller cells a single line so the return does not shrink the name.
    shares = cells.amount / cells.amount.sum()
    texts = [
        escape(label) + (f"<br>{change:+.1%}" if share >= 0.008 else "")
        if share >= 0.003 else ""
        for label, change, share in zip(labels, cells.change, shares)
    ]
    # A numeric Plotly colorscale overrides root_color with a dark parent
    # tile. Sample that same fixed scale once so gutters match the panel.
    normalized = ((cells.change / RETURN_LIMIT + 1) / 2).clip(0, 1)
    figure = go.Figure(go.Treemap(
        ids=cells[key].tolist(),
        labels=list(titles),
        parents=[""] * len(cells),
        values=(cells.amount / 1e8).tolist(),
        text=texts,
        texttemplate="%{text}",
        textposition="middle center",
        hovertext=descriptions,
        customdata=cells.change.tolist(),
        hovertemplate=(
            "<b>%{label}</b><br>%{hovertext}<br>涨跌幅 %{customdata:+.2%}"
            "<br>成交额 %{value:,.2f} 亿元<extra></extra>"
        ),
        marker=dict(
            colors=sample_colorscale(SCALE, normalized.tolist()),
            pad=dict(
                t=0,
                l=0,
                r=0,
                b=0,
            ),
            cornerradius=4,
            line=dict(color="white", width=1),
        ),
        tiling_pad=1.5,
        pathbar_visible=False,
        root_color="white",
    ))
    figure.update_layout(
        margin=dict(
            t=0,
            r=0,
            b=0,
            l=0,
        ),
        font=dict(family="Inter, PingFang SC, sans-serif", size=16, color="#1a3441"),
        hoverlabel=dict(bgcolor="#102b3b", font_color="white"),
    )
    return dcc.Graph(
        id=f"map-{key}",
        figure=figure,
        config={"displayModeBar": False},
        responsive=True,
        className="heatmap",
    )


def map_heading(title: str, note: str) -> html.Div:
    return html.Div([
        html.Div([html.H2(title), html.P(note, className="note")]),
        html.Div(["≤ −5%", html.I(), "≥ +5%"], className="map-legend",
                 title="固定色阶，绿色下跌、红色上涨。悬停显示实际涨跌幅。"),
    ], className="map-heading")


def market_maps(sectors: pd.DataFrame, day: str) -> list[Component]:
    """Create linked sector and stock map panels using only project data.

    Args:
        sectors: Industry aggregates for day, with amounts in yuan.
        day: ISO trading date carried through map navigation.

    Returns:
        Industry heatmap followed by a filterable stock heatmap.
    """
    choices = [{"label": "全部行业", "value": ""}]
    choices.extend({"label": name, "value": name} for name in sorted(sectors.industry))
    sector_panel = html.Section([
        map_heading("行业涨跌热力图", "面积为行业成交额，颜色为等权日涨跌幅。点击行业查看下方股票分布。"),
        treemap(sectors.rename(columns={"mean_return": "change"}), "industry"),
    ], className="panel")
    stock_panel = html.Section([
        dcc.Store(id="map-day", data=day),
        map_heading("股票涨跌热力图", "面积为个股成交额，颜色为日涨跌幅。显示最近收录的证券简称，点击查看个股。"),
        html.Div([
            html.Div([html.Span("行业范围", className="field-label"),
                      dcc.Dropdown(
                          id="map-scope",
                          options=choices,
                          value="",
                          clearable=False,
                      )], className="field"),
            html.Div([html.Span("选股顺序", className="field-label"),
                      dcc.Dropdown(
                          id="map-order",
                          options=[{"label": label, "value": key} for key, label in ORDER_LABELS.items()],
                          value="amount",
                          clearable=False,
                          searchable=False,
                      )], className="field"),
            html.Label([html.Span("查找股票", className="field-label"),
                        dcc.Input(
                            id="map-term",
                            type="search",
                            placeholder="输入股票名称或代码",
                            debounce=0.35,
                        )], className="field"),
        ], className="map-controls"),
        dcc.Loading(html.Div(id="stock-map-body"), delay_show=300),
    ], id="stock-map-panel", className="panel")
    return [sector_panel, stock_panel]


def register_maps(app: Dash, center: DataCenter) -> None:
    """Register map selection, scoped ranking and click-through navigation.

    Args:
        app: Local Dash application.
        center: Database access shared with the synchronization action.

    Returns:
        None.
    """
    app.clientside_callback(
        """function(click) {
            const key = click?.points?.[0]?.id;
            if (!key) return [dash_clientside.no_update, dash_clientside.no_update];
            document.getElementById('stock-map-panel')?.scrollIntoView({block: 'start'});
            return [key, ''];
        }""",
        Output("map-scope", "value"),
        Output("map-term", "value"),
        Input("map-industry", "clickData", allow_optional=True),
        prevent_initial_call=True,
    )

    @app.callback(
        Output("stock-map-body", "children"),
        Input("map-scope", "value"),
        Input("map-order", "value"),
        Input("map-term", "value"),
        Input("map-day", "data"),
    )
    def stock_cells(
        scope: str | None,
        order: str,
        term: str | None,
        day: str,
    ) -> list[Component]:
        """Render the selected pool and its displayed share of eligible turnover.

        Args:
            scope: Industry filter, or empty for all industries.
            order: Stock ranking key.
            term: Optional stock name or code substring.
            day: Selected ISO trading date.

        Returns:
            Scoped chart and a coverage caption.
        """
        try:
            with center.reader() as reader:
                rows = reader.map_stocks(
                    day,
                    scope or "",
                    order,
                    term or "",
                )
        except (SyncInProgress, duckdb.Error, ValueError) as error:
            return [html.P(str(error), className="empty")]
        content = [treemap(rows, "symbol")]
        if not rows.empty:
            share = rows.amount.sum() / rows.eligible_amount.iloc[0]
            content.append(html.P(
                f"显示 {len(rows):,} / {rows.eligible.iloc[0]:,} 只可绘制股票"
                f"（上限 {STOCK_MAP_LIMIT} 只） · 占当前范围有效成交额 {share:.1%}",
                className="note",
            ))
        return content
