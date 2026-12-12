"""Interactive charts for the market, industry and security views."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from dash import dcc
from plotly.subplots import make_subplots

from .market import BANDS

UP = "#be5147"
DOWN = "#19816d"
FLAT = "#94a3ab"
BLUE = "#3569aa"
MA_COLORS = {
    5: "#3366ad",
    10: "#ba7615",
    20: "#8753a2",
    30: "#208d99",
    60: "#a24777",
    120: "#73752f",
    250: "#52697f",
}

METRICS = {
    "pe_ttm": ("滚动市盈率 PE", "倍"),
    "pb_mrq": ("市净率 PB", "倍"),
    "ps_ttm": ("滚动市销率 PS", "倍"),
    "pcf_ncf_ttm": ("滚动市现率 PCF", "倍"),
    "total_market_cap": ("总市值", "亿元"),
    "circulating_a_market_cap": ("流通 A 股市值", "亿元"),
}


def graph(figure: go.Figure, height: int) -> dcc.Graph:
    """Apply common axes, typography and responsive sizing to a Plotly figure.

    Args:
        figure: Configured chart and its data traces.
        height: Plot height in CSS pixels.

    Returns:
        Responsive Dash graph.
    """
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(
            l=18,
            r=20,
            t=30,
            b=15,
        ),
        font=dict(family="Inter, PingFang SC, sans-serif", size=12, color="#536778"),
        showlegend=bool(figure.layout.showlegend),
        hoverlabel=dict(bgcolor="#183246", font_color="white"),
        bargap=0.28,
    )
    figure.update_yaxes(gridcolor="#e8eef0", zerolinecolor="#c6d2d9", automargin=True)
    figure.update_xaxes(showgrid=False, automargin=True)
    return dcc.Graph(
        figure=figure,
        config={"displaylogo": False, "displayModeBar": "hover", "responsive": True},
        style={"minWidth": 0},
    )


def distribution(market: pd.Series) -> dcc.Graph:
    """Plot the count of valid returns in each disjoint market breadth band.

    Args:
        market: Market aggregate with one count column per band.

    Returns:
        Bar chart with counts and signed return interval labels.
    """
    counts = [int(market[f"band_{index}"]) for index in range(len(BANDS))]
    figure = go.Figure(go.Bar(
        x=[label for label, _ in BANDS],
        y=counts,
        text=[f"{count:,}" for count in counts],
        textposition="outside",
        cliponaxis=False,
        marker_color=[DOWN] * 3 + [FLAT] + [UP] * 3,
        hovertemplate="%{x} · %{y:,} 只<extra></extra>",
    ))
    figure.update_yaxes(rangemode="tozero", range=[0, max(max(counts), 1) * 1.18])
    return graph(figure, 245)


def paired_chart() -> go.Figure:
    """Create a price/return plot with a shared turnover or volume axis underneath."""
    return make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.73, 0.27],
    )


def industry_trend(history: pd.DataFrame) -> dcc.Graph:
    """Plot compounded equal-weight returns and turnover over the displayed window.

    Args:
        history: Ascending market sessions with fractional returns and turnover in yuan.

    Returns:
        Linked return and turnover panels; missing observations leave gaps.
    """
    days = history.date.dt.strftime("%Y-%m-%d").tolist()
    cumulative = (1 + history.change).cumprod() - 1
    figure = paired_chart()
    figure.add_trace(
        go.Scatter(
            x=days,
            y=cumulative.tolist(),
            line=dict(color=BLUE, width=2),
            customdata=history[["observed", "members", "change"]].to_numpy(),
            hovertemplate=(
                "%{x}<br>累计 %{y:.2%} · 当日 %{customdata[2]:.2%}"
                "<br>有效 %{customdata[0]} / 成分 %{customdata[1]}<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=days,
            y=(history.amount / 1e8).tolist(),
            marker_color="#84a8bb",
            hovertemplate="%{x} · %{y:,.2f} 亿元<extra></extra>",
        ),
        row=2,
        col=1,
    )
    figure.update_yaxes(tickformat=".1%", row=1, col=1)
    figure.update_yaxes(title_text="亿元", row=2, col=1)
    figure.update_xaxes(type="category", nticks=7)
    return graph(figure, 355)


def candlesticks(
    history: pd.DataFrame,
    adjusted: bool,
    start: str | None = None,
) -> dcc.Graph:
    """Draw OHLC, switchable simple moving averages and daily share volume.

    Args:
        history: Ascending security sessions through the selected end date,
            including pre-window observations for the rolling calculation.
        adjusted: Use stored adjusted prices when true.
        start: Inclusive ISO date for the visible chart, or None to display all rows.

    Returns:
        Red-up and green-down candlesticks with volume measured in ten thousand shares.
    """
    visible = history if start is None else history.loc[history.date >= start]
    days = visible.date.dt.strftime("%Y-%m-%d").tolist()
    bars = visible.loc[:, ["tradable", "volume"]].copy()
    prefix = "adj_" if adjusted else ""
    for field in ("open", "high", "low", "close"):
        bars[field] = visible[prefix + field].where(visible.tradable)
    colors = [
        UP if close > opening else DOWN if close < opening else FLAT
        for opening, close in zip(bars.open, bars.close)
    ]
    figure = paired_chart()
    figure.add_trace(
        go.Candlestick(
            x=days,
            open=bars.open.tolist(),
            high=bars.high.tolist(),
            low=bars.low.tolist(),
            close=bars.close.tolist(),
            increasing=dict(line_color=UP, fillcolor=UP),
            decreasing=dict(line_color=DOWN, fillcolor=DOWN),
            showlegend=False,
            hovertemplate=(
                "%{x}<br>开 %{open:.2f} · 高 %{high:.2f}"
                "<br>低 %{low:.2f} · 收 %{close:.2f}<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    closes = history[prefix + "close"]
    traded_closes = closes.loc[history.tradable & closes.gt(0)]
    for period, color in MA_COLORS.items():
        average = traded_closes.rolling(period, min_periods=period).mean()
        figure.add_trace(
            go.Scatter(
                x=days,
                y=average.reindex(visible.index).tolist(),
                mode="lines",
                name=f"MA{period}",
                uid=f"ma-{period}",
                line=dict(color=color, width=1.6),
                visible="legendonly",
                connectgaps=False,
                hovertemplate=f"%{{x}}<br>MA{period} %{{y:.2f}} 元<extra></extra>",
            ),
            row=1,
            col=1,
        )

    figure.add_trace(
        go.Bar(
            x=days,
            y=(bars.volume / 1e4).tolist(),
            marker_color=colors,
            showlegend=False,
            hovertemplate="%{x}<br>成交量 %{y:,.2f} 万股<extra></extra>",
        ),
        row=2,
        col=1,
    )
    figure.update_xaxes(type="category", nticks=7, rangeslider_visible=False)
    figure.update_yaxes(title_text="元 / 股", row=1, col=1)
    figure.update_yaxes(title_text="万股", row=2, col=1)
    figure.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            x=0,
            y=1.02,
            yanchor="bottom",
            itemdoubleclick=False,
            uirevision="stock-moving-averages",
        ),
    )
    return graph(figure, 410)


def metric_chart(history: pd.DataFrame, metric: str) -> dcc.Graph:
    """Plot a dated stock valuation or capitalization, preserving missing values.

    Args:
        history: Ordered daily prices joined to fundamentals.
        metric: A key in METRICS.

    Returns:
        Line chart in the unit indicated by the metric registry.
    """
    label, unit = METRICS[metric]
    series = history[metric] / (1e8 if unit == "亿元" else 1)
    figure = go.Figure(go.Scatter(
        x=history.date.dt.strftime("%Y-%m-%d").tolist(),
        y=series.tolist(),
        mode="lines+markers" if series.count() <= 2 else "lines",
        line=dict(color=BLUE, width=2),
        connectgaps=False,
        hovertemplate=f"%{{x}}<br>{label} %{{y:,.2f}} {unit}<extra></extra>",
    ))
    figure.update_yaxes(title_text=unit)
    figure.update_xaxes(type="category", nticks=7)
    return graph(figure, 240)
