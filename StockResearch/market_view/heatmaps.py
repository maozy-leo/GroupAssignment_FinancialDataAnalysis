"""Interactive turnover-weighted maps of the dated stock and industry cross sections."""

from __future__ import annotations

from html import escape
import re
import textwrap

from dash import dcc, html
import plotly.graph_objects as go

from .. import views
from .analytics import STOCK_MAP_LIMIT


# A shared fixed scale makes colours comparable between sectors, sessions and filtered subsets.
RETURN_SCALE = [
    [0, "#176553"],
    [0.25, "#66a793"],
    [0.5, "#e2e5df"],
    [0.75, "#d88879"],
    [1, "#ad393e"],
]


def heatmap(
    rows: list[dict],
    *,
    is_industry: bool,
) -> go.Figure:
    """Build a treemap where area measures turnover and colour encodes daily return.

    Args:
        rows: Dated industry aggregates or a bounded page of eligible daily stock quotes.
        is_industry: Select equal-weight industry returns or individual stock returns.

    Returns:
        A Plotly figure with currency and unclipped returns in each cell's hover details.
    """
    cells = [
        row for row in rows if row["amount"] and row["amount"] > 0 and row["change"] is not None
    ]
    keys = [row["industry" if is_industry else "symbol"] for row in cells]
    labels = [
        re.sub(r"^[A-Z]\d{2}(?=[\u4e00-\u9fff])", "", row["industry"])
        if is_industry
        else row.get("name") or row["symbol"]
        for row in cells
    ]
    cell_text = []
    hover_text = []
    for label, row in zip(labels, cells, strict=True):
        lines = textwrap.wrap(label, width=8) if len(label) > 10 else [label]
        cell_text.append("<br>".join(map(escape, lines)) + f"<br>{row['change']:+.1%}")
        scope = (
            f"{row['observed']:,} 只 · 等权涨跌"
            if is_industry
            else (f"{row['symbol']} · {row['industry'] or '未分类'} · 日涨跌")
        )
        hover_text.append(f"{escape(scope)} {row['change']:+.2%}")
    figure = go.Figure(
        go.Treemap(
            ids=keys,
            labels=labels,
            parents=[""] * len(cells),
            values=[row["amount"] / 1e8 for row in cells],
            text=cell_text,
            texttemplate="%{text}",
            textposition="middle center",
            textfont={"size": 16},
            hovertext=hover_text,
            hovertemplate="<b>%{label}</b><br>%{hovertext}<br>成交额 %{value:,.2f} 亿元<extra></extra>",
            marker={
                "colors": [row["change"] for row in cells],
                "colorscale": RETURN_SCALE,
                "cmin": -0.05,
                "cmax": 0.05,
                "line": {"width": 1, "color": "#fff"},
                "showscale": False,
            },
            tiling={"pad": 2},
            pathbar_visible=False,
            root_color="rgba(0,0,0,0)",
        )
    )
    figure.update_layout(
        height=365 if is_industry else 400,
        margin={"t": 1, "l": 1, "r": 1, "b": 1},
        paper_bgcolor="rgba(0,0,0,0)",
        hoverlabel={"namelength": -1},
    )
    return figure


def legend() -> html.Div:
    """Render the fixed neutral-centred daily return scale with labels for clipped extremes."""
    return html.Div(
        [
            html.Span("跌 ≥5%"),
            html.Span(className="mv-scale-ramp", **{"aria-hidden": "true"}),
            html.Span("涨 ≥5%"),
        ],
        className="mv-legend",
        title="绿色下跌，中心为平盘，红色上涨。超过正负 5% 的变动使用两端色，悬停显示原值。",
    )


def map_graph(rows: list[dict], is_industry: bool) -> dcc.Graph:
    """Mount a responsive treemap whose cell IDs resolve to the original security or industry."""
    return dcc.Graph(
        id="mv-sector-map" if is_industry else "mv-stock-map",
        figure=heatmap(rows, is_industry=is_industry),
        config={"displayModeBar": False, "responsive": True},
        responsive=True,
        className="mv-map",
    )


def sector_card(report: dict) -> html.Div:
    """Show the dated industry map with classification coverage and an explicit missing state."""
    industries = report["industries"]
    coverage = report["industry_map_scope"]
    gap_labels = {
        "unclassified": "未分类",
        "no_change": "已分类但无有效涨跌幅",
        "missing_amount": "已计入行业收益、缺少有效成交额",
    }
    gaps = "，".join(
        f"{label} {coverage[key]:,} 只" for key, label in gap_labels.items() if coverage[key]
    )
    graph = (
        map_graph(industries, True)
        if any((row["amount"] or 0) > 0 for row in industries)
        else html.P("该日缺少同时具备行业分类、有效涨跌幅和正成交额的记录。", className="muted")
    )
    return views.card(
        "行业涨跌热力图",
        html.Div(
            [
                html.P("面积为成交额，颜色为等权涨跌幅。"),
                legend(),
            ],
            className="mv-map-key",
        ),
        graph,
        html.Small(
            f"有行业标签 {report['classified']:,} / {report['observed']:,} 只，"
            f"分类记录最近日期 {report['classification_date'] or '暂无'}。"
            "颜色采用有有效前收的成分，停牌计零；面积仅汇总有效成交额。"
            + (f"{gaps}。" if gaps else "")
            + (
                f"有 {coverage['no_area']} 个行业成交额为零或缺失，未绘制。"
                if coverage["no_area"]
                else ""
            )
        ),
    )


def stock_card(report: dict) -> html.Div:
    """Present bounded stock selection, area/colour encodings and drill-down outputs."""
    return views.card(
        "股票涨跌热力图",
        html.Div(
            [
                html.P(
                    f"面积为成交额，颜色为涨跌幅。最多 {STOCK_MAP_LIMIT} 只。"
                ),
                legend(),
            ],
            className="mv-map-key",
        ),
        html.Div(
            [
                views.field(
                    "行业范围",
                    dcc.Dropdown(
                        id="mv-map-sector",
                        options=[{"label": "全部股票", "value": ""}]
                        + [
                            {"label": row["industry"], "value": row["industry"]}
                            for row in report["industries"]
                        ],
                        value="",
                        clearable=False,
                    ),
                ),
                views.field(
                    "排序依据",
                    dcc.Dropdown(
                        id="mv-map-order",
                        options=[
                            {"label": label, "value": value}
                            for value, label in (
                                ("amount", "成交额从高到低"),
                                ("gainers", "涨跌幅从高到低"),
                                ("losers", "涨跌幅从低到高"),
                            )
                        ],
                        value="amount",
                        clearable=False,
                    ),
                ),
                views.field(
                    "查找股票",
                    dcc.Input(
                        id="mv-map-search",
                        type="search",
                        placeholder="股票名称或代码",
                        debounce=0.35,
                    ),
                ),
            ],
            className="mv-map-controls",
        ),
        html.Div(id="mv-sector-entry"),
        dcc.Loading(html.Div(id="mv-stock-map-area"), delay_show=200),
    )
