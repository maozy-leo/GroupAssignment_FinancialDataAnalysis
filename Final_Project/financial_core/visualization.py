"""Headless in-memory figures for research evidence."""

from io import BytesIO
from threading import Lock

import pandas as pd


_DRAW_LOCK = Lock()


def plot_series(frame: pd.DataFrame, columns: list[str], title: str) -> bytes:
    """Draw dated financial series using a non-interactive canvas.

    Args:
        frame: Evidence [observations, fields] including a date column.
        columns: Numeric fields to draw using a shared scale.
        title: Descriptive chart title.

    Returns:
        PNG bytes with a legend and automatic date ticks.
    """
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.figure import Figure

    if not columns or frame.empty or not {"date", *columns} <= set(frame):
        raise ValueError("frame 需要日期和指定的非空数值列")
    dates = pd.to_datetime(frame["date"])
    if not dates.is_monotonic_increasing or dates.hasnans:
        raise ValueError("frame.date 需为递增的有效日期")

    with _DRAW_LOCK:
        height = 3.8 if len(columns) <= 4 else 4.2 + 0.25 * (len(columns) // 4)
        figure = Figure(figsize=(9, height), dpi=140, layout="constrained")
        canvas = FigureCanvasAgg(figure)
        axis = figure.subplots()
        colors = ["#087f77", "#325eb0", "#d5802e", "#a64062"]
        if len(columns) > len(colors):
            colors = colormaps["turbo"].resampled(len(columns))(range(len(columns)))
        axis.set_prop_cycle(color=colors)
        for column in columns:
            axis.plot(
                dates,
                frame[column],
                linewidth=1.6,
                label=column.replace("_", " ").title(),
            )

        locator = AutoDateLocator(minticks=3, maxticks=8)
        axis.xaxis.set_major_locator(locator)
        axis.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        axis.spines[:].set_visible(False)
        axis.tick_params(colors="#52647a", length=0, pad=7)
        axis.grid(axis="y", color="#e4ebf1")
        axis.set_title(
            title,
            loc="left",
            color="#163046",
            fontweight="bold",
            pad=15,
        )
        if len(columns) <= 4:
            axis.legend(frameon=False, ncol=min(len(columns), 3))
        else:
            axis.legend(
                frameon=False,
                ncol=4,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                fontsize=8,
            )
        axis.margins(x=0.01)
        with BytesIO() as image:
            canvas.print_png(image)
            return image.getvalue()
