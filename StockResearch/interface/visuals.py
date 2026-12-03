"""Interactive research figures built from persisted node artifacts."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


COLORS = ("#00796f", "#ef8051", "#547eb6", "#9980b1", "#7a9945", "#dbab46", "#5e9aa6", "#a96170")
TOOL_LABELS = {
    "signal": "信号估计",
    "factor": "因子快照",
    "optimize_factors": "因子组合优化",
    "learn": "滚动学习",
    "expression": "因子表达式",
    "factor_code": "因子计算代码",
    "evaluate": "信号评估",
    "transform": "信号变换",
    "combine": "信号合成",
    "allocate": "配置权重",
    "strategy": "规则策略",
    "timing_overlay": "择时后权重",
    "backtest": "交易回测",
    "compare": "策略比较",
}


def finish(figure: go.Figure, height: int = 310) -> go.Figure:
    """Apply the shared axes, hover, legend, and chart typography."""
    figure.update_layout(
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        colorway=list(COLORS),
        margin=dict(
            l=48,
            r=16,
            t=15,
            b=38,
        ),
        font=dict(family="Arial, PingFang SC, sans-serif", size=11, color="#57696a"),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1,
            x=0,
            font=dict(size=10),
        ),
    )
    figure.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    figure.update_yaxes(gridcolor="#e8efed", zeroline=False, automargin=True)
    return figure


def line_chart(
    frame: pd.DataFrame,
    column: str,
    group: str | None = None,
    percent: bool = False,
) -> go.Figure:
    """Plot a date-indexed measure with one trace per optional group.

    Args:
        frame: Table with date, numeric measure, and optional group columns.
        column: Value displayed on the vertical axis.
        group: Trace identifier column.
        percent: Format fractional values as percentages.

    Returns:
        Interactive time-series chart.
    """
    figure = go.Figure()
    series = frame.groupby(group, sort=False) if group else [(column, frame)]
    for name, rows in series:
        figure.add_scatter(
            x=rows["date"].tolist(),
            y=rows[column].tolist(),
            name=str(name),
            mode="lines",
            line=dict(width=2.2),
            showlegend=bool(group),
        )
    if percent:
        figure.update_yaxes(tickformat=".1%")
    return finish(figure)


def weight_chart(weights: pd.DataFrame) -> go.Figure:
    """Display dated asset weights in a stacked allocation chart.

    Args:
        weights: Target weight table with date, symbol, and weight.
    Returns:
        Stacked asset allocations on a percentage scale.
    """
    wide = weights.pivot_table(
        index="date",
        columns="symbol",
        values="weight",
        aggfunc="last",
    )
    wide = wide.fillna(0).sort_index()
    figure = go.Figure()
    for symbol, series in wide.items():
        figure.add_scatter(
            x=series.index.tolist(),
            y=series.tolist(),
            name=symbol,
            stackgroup="allocation",
            mode="lines",
            line=dict(width=0.5, shape="hv"),
        )
    figure.update_yaxes(tickformat=".0%", rangemode="tozero")
    return finish(figure, 330)


def signal_heatmap(signals: pd.DataFrame) -> go.Figure:
    """Show recent signal levels across stocks and decision dates.

    Args:
        signals: Long table with date, symbol, and numeric value.
    Returns:
        Time-by-stock heatmap using unscaled model outputs.
    """
    wide = (
        signals.pivot_table(index="date", columns="symbol", values="value").sort_index().tail(100)
    )
    figure = go.Figure(
        go.Heatmap(
            z=wide.T.to_numpy().tolist(),
            x=wide.index.tolist(),
            y=wide.columns.tolist(),
            colorscale=[[0, "#814b38"], [0.5, "#f5f1e7"], [1, "#00796f"]],
            colorbar=dict(thickness=10),
            hovertemplate="%{y}<br>%{x}<br>信号 %{z:.4g}<extra></extra>",
        )
    )
    return finish(figure)


def risk_chart(latest: pd.DataFrame) -> go.Figure:
    """Compare each stock's target weight and share of ex ante risk."""
    rows = latest.sort_values("weight", ascending=False)
    figure = go.Figure()
    for column, name in (("weight", "目标权重"), ("risk_contribution", "风险贡献")):
        if column in rows.columns:
            figure.add_bar(x=rows["symbol"].tolist(), y=rows[column].tolist(), name=name)
    figure.update_layout(barmode="group")
    figure.update_yaxes(tickformat=".0%")
    return finish(figure)


def turnover_cost(nav: pd.DataFrame) -> go.Figure:
    """Show turnover and fees on individually labeled scales for one strategy."""
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Bar(
            x=nav["date"].tolist(),
            y=nav["turnover"].tolist(),
            name="当期换手率",
            marker_color=COLORS[0],
        )
    )
    figure.add_trace(
        go.Scatter(
            x=nav["date"].tolist(),
            y=nav["cost"].cumsum().tolist(),
            name="累计成本（元）",
            line=dict(color=COLORS[1], width=2),
        ),
        secondary_y=True,
    )
    figure.update_yaxes(tickformat=".0%", secondary_y=False)
    figure.update_yaxes(title_text="元", secondary_y=True)
    return finish(figure)


def correlation_chart(prices: pd.DataFrame) -> go.Figure:
    """Calculate pairwise historical daily return correlations with at least 20 observations."""
    correlation = prices.pct_change(fill_method=None).corr(min_periods=20)
    figure = go.Figure(
        go.Heatmap(
            x=correlation.columns.tolist(),
            y=correlation.index.tolist(),
            z=correlation.to_numpy().tolist(),
            zmin=-1,
            zmax=1,
            colorscale=[[0, "#c26d4e"], [0.5, "#f6f5ed"], [1, "#00796f"]],
            colorbar=dict(thickness=10),
            hovertemplate="%{x} × %{y}<br>相关系数 %{z:.3f}<extra></extra>",
        )
    )
    return finish(figure)


def plan_graph(plan: dict[str, Any]) -> go.Figure:
    """Draw the actual node dependencies, including branches sharing earlier results.

    Args:
        plan: Research plan containing node IDs, tools, and named input references.
    Returns:
        Directed graph with one column per dependency level.
    """
    nodes = [{"id": "market", "tool": "market", "inputs": {}}] + list(plan.get("nodes", []))
    levels = {"market": 0}
    for _ in nodes:
        for node in nodes:
            parents = list(node.get("inputs", {}).values())
            if parents and all(isinstance(p, str) and p in levels for p in parents):
                levels[node["id"]] = 1 + max(levels[p] for p in parents)
    groups: dict[int, list[str]] = defaultdict(list)
    for node in nodes:
        groups[levels.get(node["id"], 0)].append(node["id"])
    positions = {
        name: (level, (len(ids) - 1) / 2 - rank)
        for level, ids in groups.items()
        for rank, name in enumerate(ids)
    }
    figure = go.Figure()
    for node in nodes:
        x, y = positions[node["id"]]
        for parent in node.get("inputs", {}).values():
            if not isinstance(parent, str) or parent not in positions:
                continue
            px, py = positions[parent]
            figure.add_annotation(
                x=x,
                y=y,
                ax=px,
                ay=py,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.1,
                arrowwidth=1.6,
                arrowcolor="#97aba6",
                standoff=11,
                startstandoff=11,
            )
    symbols = [node["id"] for node in nodes]
    figure.add_scatter(
        x=[positions[s][0] for s in symbols],
        y=[positions[s][1] for s in symbols],
        text=[TOOL_LABELS.get(n["tool"], "行情") for n in nodes],
        customdata=symbols,
        hovertemplate="%{customdata}<br>%{text}<extra></extra>",
        textposition="bottom center",
        mode="markers+text",
        marker=dict(
            size=18,
            color=[COLORS[1] if n["tool"] in {"backtest", "compare"} else COLORS[0] for n in nodes],
        ),
        showlegend=False,
    )
    figure.update_layout(
        height=max(200, 70 * max(map(len, groups.values())) + 65),
        margin=dict(
            t=18,
            b=25,
            l=30,
            r=30,
        ),
        paper_bgcolor="#f8faf8",
        plot_bgcolor="#f8faf8",
        font=dict(size=10, color="#3d5352"),
        dragmode=False,
    )
    figure.update_xaxes(visible=False, range=[-0.4, max(groups) + 0.4], fixedrange=True)
    ys = [xy[1] for xy in positions.values()]
    figure.update_yaxes(visible=False, range=[min(ys) - 0.66, max(ys) + 0.47], fixedrange=True)
    return figure


def frontier_chart(points: pd.DataFrame, diagnostics: pd.DataFrame) -> go.Figure:
    """Plot the portfolio's final conditional efficient frontier and achieved forecast."""
    figure = go.Figure(
        go.Scatter(
            x=points["volatility"].tolist(),
            y=points["expected_return"].tolist(),
            mode="lines+markers",
            name="约束有效前沿",
        )
    )
    actual = diagnostics.iloc[-1]
    figure.add_scatter(
        x=[actual["expected_volatility"]],
        y=[actual["expected_return"]],
        mode="markers",
        marker={"size": 12, "symbol": "diamond"},
        name="最终目标组合",
    )
    figure.update_xaxes(title_text="预期年化波动", tickformat=".1%")
    figure.update_yaxes(title_text="预期年化收益", tickformat=".1%")
    return finish(figure)


def conditional_correlation(matrix: pd.DataFrame) -> go.Figure:
    """Display correlations implied by the final allocation's covariance estimator."""
    wide = matrix.pivot(index="symbol", columns="peer", values="correlation")
    figure = go.Figure(
        go.Heatmap(
            x=wide.columns.tolist(),
            y=wide.index.tolist(),
            z=wide.to_numpy().tolist(),
            zmin=-1,
            zmax=1,
            colorscale=[[0, "#be6a4e"], [0.5, "#f6f4ea"], [1, "#00786e"]],
            colorbar={"thickness": 10},
            hovertemplate="%{x} × %{y}<br>相关系数 %{z:.3f}<extra></extra>",
        )
    )
    return finish(figure)
