"""Time series and ranked daily cross sections for the local data center."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from dash import html

from . import views, visuals


def observation_chart(
    frame: pd.DataFrame,
    column: str,
    label: str,
    *,
    cross_section: bool,
) -> html.Div:
    """Plot dated observations with their original units.

    Args:
        frame: Long table [observations, date/symbol/measure], including missing values.
        column: Numeric measure in the table.
        label: Axis label with unit.
        cross_section: Draw the 25 largest valid values on one session when true.

    Returns:
        A Plotly chart with sample size or an explicit empty state.
    """
    valid = frame.dropna(subset=[column])
    if valid.empty:
        return html.Div("所选范围没有有效观测。", className="muted")
    if cross_section:
        if valid.date.nunique() != 1:
            raise ValueError("截面图需要单个交易日。")
        ranked = valid.sort_values([column, "symbol"], ascending=[False, True]).head(25)
        figure = go.Figure(go.Bar(x=ranked.symbol.tolist(), y=ranked[column].tolist()))
        figure.update_xaxes(type="category")
        visuals.finish(figure)
        caption = f"{str(valid.date.iloc[0])[:10]} · 有效 {len(valid):,} 只 · 最高 {len(ranked)} 只"
    else:
        figure = visuals.line_chart(frame.sort_values("date"), column, "symbol")
        figure.update_traces(mode="lines+markers", marker_size=3, connectgaps=False)
        caption = f"{len(valid):,} 条有效观测"
    figure.update_yaxes(title_text=label)
    return html.Div([html.Small(caption), views.graph(figure)])
