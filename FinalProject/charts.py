"""Build Plotly charts directly from registered study artifacts."""

from collections.abc import Callable

import pandas as pd
import plotly.graph_objects as go


COLORS = ["#147d78", "#385aa3", "#c77930", "#865397", "#647685"]


def _line(
    data: pd.DataFrame,
    x: str,
    y: str,
    group: str,
) -> go.Figure:
    """Build lines from the long-format table of observations.

    Args:
        data: Artifact table with one row per series and observation time.
        x, y: Field names for the x and y axis values.
        group: Column identifying one strategy or forecast model per trace.

    Returns:
        Figure with traces in their original group order.
    """
    figure = go.Figure()
    for index, (name, rows) in enumerate(data.groupby(group, sort=False)):
        figure.add_scatter(
            x=rows[x],
            y=rows[y],
            name=str(name),
            mode="lines",
            line={"width": 2, "color": COLORS[index % len(COLORS)]},
        )
    return figure


def style_chart(figure: go.Figure, title: str) -> go.Figure:
    """Apply the dashboard's typography, legend and axes to a figure in place.

    Args:
        figure: Figure with task-specific traces and axis formats.
        title: Chinese chart heading for the dashboard.

    Returns:
        The same figure, updated for display.
    """
    figure.update_layout(
        title={"text": title, "font": {"size": 16}},
        height=310,
        margin={"l": 50, "r": 20, "t": 45, "b": 56},
        paper_bgcolor="white",
        plot_bgcolor="white",
        hovermode="x unified",
        font={"family": "Arial, sans-serif", "color": "#213748", "size": 11},
        legend={"orientation": "h", "y": -0.18, "font": {"size": 10}},
    )
    figure.update_xaxes(showgrid=False, zeroline=False)
    figure.update_yaxes(gridcolor="#e8eeed", zeroline=False)
    return figure


def make_charts(
    task: str,
    read: Callable[[str], pd.DataFrame],
    names: set[str],
) -> tuple[go.Figure, go.Figure]:
    """Read registered data for two task-specific analytic figures.

    Args:
        task: Registered research task, such as portfolio_comparison.
        read: Retrieve a named artifact from the selected run as a DataFrame.
        names: Published artifact IDs.

    Returns:
        For D, the realized returns with interval bands and a volatility
        comparison. Other tasks return account NAV and the frontier or drawdowns.
    """
    if task == "volatility_forecast":
        forecasts = read("forecasts")
        model = next(
            (name for name in forecasts["model"].unique() if "garch" in str(name).lower()),
            forecasts["model"].iloc[0],
        )
        sample = forecasts[forecasts["model"] == model]
        first = go.Figure()
        for column, label in (("upper", "预测上界"), ("lower", "预测下界"), ("actual", "实际收益")):
            first.add_scatter(
                x=sample["date"],
                y=sample[column],
                name=label,
                mode="lines",
                line={"width": 1.1, "color": COLORS[1] if column == "actual" else COLORS[0]},
                fill="tonexty" if column == "lower" else None,
                fillcolor="rgba(20,125,120,.12)",
            )
        first.update_yaxes(tickformat=".1%")
        second = _line(
            forecasts,
            "date",
            "annualized_volatility",
            "model",
        )
        second.update_yaxes(tickformat=".0%")
        return style_chart(first, f"实际收益与 {model} 预测区间"), style_chart(
            second, "预测年化波动率"
        )
    nav = read("nav")
    first = _line(
        nav,
        "date",
        "nav",
        "strategy_id",
    )
    if task == "portfolio_comparison" and "frontier" in names:
        frontier = read("frontier")
        second = go.Figure(
            go.Scatter(
                x=frontier["volatility"],
                y=frontier["expected_return"],
                mode="lines+markers",
                marker={"color": COLORS[0], "size": 5},
                name="有效前沿",
            )
        )
        second.update_xaxes(title="预期年化波动", tickformat=".2%")
        second.update_yaxes(title="预期年化收益", tickformat=".1%")
        title = "期末截面的有效前沿"
    else:
        second = _line(
            nav,
            "date",
            "drawdown",
            "strategy_id",
        )
        second.update_yaxes(tickformat=".0%")
        title = "样本外回撤"
    return style_chart(first, "扣除费用后的样本外净值"), style_chart(second, title)
