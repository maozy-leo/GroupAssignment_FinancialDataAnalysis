"""Headless in-memory figures for research evidence."""

from io import BytesIO
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes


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


def _group_heatmap(
    axis: "Axes",
    returns: pd.DataFrame,
    limit: float,
    title: str,
) -> None:
    """Show group returns using the same symmetric color range for both factors.

    Args:
        axis: Target heatmap axes.
        returns: Decimal gross returns [horizons, ascending score groups].
        limit: Absolute color scale bound across the two signals.
        title: Human-readable factor label.

    Returns:
        None. Adds the heatmap and percent annotations in place.
    """
    axis.imshow(
        returns,
        aspect="auto",
        cmap="RdBu",
        vmin=-limit,
        vmax=limit,
    )
    for (row, column), value in np.ndenumerate(returns.to_numpy()):
        axis.text(
            column,
            row,
            f"{value:+.3%}",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if abs(value) > 0.55 * limit else "#163046",
        )
    labels = [f"G{number + 1}" for number in range(len(returns.columns))]
    labels[0] += " (low)"
    labels[-1] += " (high)"
    axis.set_xticks(range(len(labels)), labels)
    axis.set_yticks(range(len(returns)), [f"{h}d" for h in returns.index])
    axis.set_title(f"{title}   ·   Mean gross forward return", loc="left", pad=10)


def plot_factor_horizons(summary: pd.DataFrame) -> bytes:
    """Compare daily IC and equal-weight gross return buckets across horizons.

    Args:
        summary: Factor statistics [factors × horizons, metrics], one row
            per pair. Groups are ordered by increasing signal score.

    Returns:
        PNG bytes, including date counts for each forward window.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    labels = {"momentum": "Momentum", "low_volatility": "Low volatility"}
    metrics = {"ic": "Mean IC", "rank_ic": "Mean Rank IC"}
    if "composite" in set(summary["factor"]):
        labels["composite"] = "Composite"
        metrics["spread"] = "Mean gross spread (high minus low)"
    groups = [column for column in summary if column.startswith("group_")]
    if not groups or set(summary["factor"]) != set(labels):
        raise ValueError("跨期图需要动量、低波动两种因子及各分组收益")
    counts = summary.pivot(index="horizon", columns="factor", values="n_days")
    if counts.isna().any().any() or counts.nunique(axis=1).ne(1).any():
        raise ValueError("同一期限下各因子应使用相同的有效天数")
    periods = counts.index
    x = np.arange(len(periods))
    ticks = [f"{h}d\nn={int(n)}" for h, n in counts.iloc[:, 0].items()]
    limit = max(float(summary[groups].abs().max().max()), 1e-12)

    with _DRAW_LOCK:
        width = len(labels) * max(5, 0.85 * len(groups), 0.8 * len(periods))
        size = (width, 5.3 + 0.4 * len(periods))
        figure = Figure(figsize=size, dpi=140, layout="constrained")
        canvas = FigureCanvasAgg(figure)
        axes = figure.subplots(2, len(labels))
        bar_width = 0.84 / len(labels)
        for axis in axes.flat:
            axis.spines[:].set_visible(False)
            axis.tick_params(colors="#52647a", length=0, pad=6)
        for position, (name, label) in enumerate(labels.items()):
            rows = summary.loc[summary["factor"] == name].set_index("horizon").loc[periods]
            for axis, metric in zip(axes[0], metrics):
                bars = axis.bar(
                    x + (position - (len(labels) - 1) / 2) * bar_width,
                    rows[metric],
                    width=0.95 * bar_width,
                    color=("#087f77", "#325eb0", "#d5802e")[position],
                    label=label,
                )
                if len(periods) * len(labels) <= 9:
                    axis.bar_label(
                        bars,
                        fmt="{:.2%}" if metric == "spread" else "{:.4f}",
                        padding=3,
                        fontsize=7,
                    )
                if metric == "spread":
                    axis.yaxis.set_major_formatter(PercentFormatter(1))
            _group_heatmap(
                axes[1, position],
                rows[groups],
                limit,
                label,
            )
        for axis, title in zip(axes[0], metrics.values()):
            axis.set_title(title, loc="left", fontweight="bold")
            axis.set_xticks(x, ticks)
            axis.margins(y=0.20)
            axis.axhline(0, lw=0.8, color="#52647a")
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#e4ebf1")
        handles, names = axes[0, 0].get_legend_handles_labels()
        figure.legend(
            handles,
            names,
            ncol=len(labels),
            frameon=False,
            loc="outside upper center",
        )
        with BytesIO() as image:
            canvas.print_png(image)
            return image.getvalue()


def plot_risk_attribution(table: pd.DataFrame) -> bytes:
    """Draw Euler risk shares against portfolio weights.

    Args:
        table: Contributions [assets, fields] including symbols and decimal shares.

    Returns:
        PNG bytes showing the largest risk contributors first.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    if table.empty or not {"symbol", "weight", "risk_share"} <= set(table):
        raise ValueError("风险贡献图需要 symbol、weight、risk_share 列及至少一行数据")
    rows = table.sort_values("risk_share")
    with _DRAW_LOCK:
        size = (8, max(3.5, 1.2 + 0.36 * len(rows)))
        figure = Figure(figsize=size, dpi=140, layout="constrained")
        canvas = FigureCanvasAgg(figure)
        axis = figure.subplots()
        axis.barh(
            rows["symbol"],
            rows["risk_share"],
            height=0.65,
            color="#087f77",
            label="Risk share",
        )
        for position, row in enumerate(rows.itertuples()):
            axis.annotate(
                f"{row.risk_share:.2%}",
                xy=(max(row.risk_share, row.weight), position),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
            )
        axis.scatter(
            rows["weight"],
            rows["symbol"],
            marker="|",
            s=180,
            color="#d5802e",
            linewidths=2.5,
            label="Portfolio weight",
        )
        axis.spines[:].set_visible(False)
        axis.tick_params(colors="#52647a", length=0, pad=6)
        axis.margins(x=0.16)
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.set_title("Share of portfolio volatility", loc="left", fontweight="bold")
        axis.legend(
            frameon=False,
            loc="lower right",
            bbox_to_anchor=(1, 1),
            ncol=2,
            borderaxespad=0,
        )
        with BytesIO() as image:
            canvas.print_png(image)
            return image.getvalue()


def plot_event_curve(curve: pd.DataFrame) -> bytes:
    """Draw a daily event profile and cumulative path on distinct scales.

    Args:
        curve: Ordered daily estimates [relative days, fields] in decimals,
            with mean_ar, cluster_se and mean_car starting at day zero.

    Returns:
        PNG bytes with relative session numbers and percentage units.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    with _DRAW_LOCK:
        figure = Figure(figsize=(9, 5), dpi=130, layout="constrained")
        canvas = FigureCanvasAgg(figure)
        daily, total = figure.subplots(2)
        days = curve["relative_day"]
        daily.bar(
            days,
            curve.mean_ar,
            color="#236c86",
            width=0.75,
        )
        daily.axvline(
            0,
            color="#bd603b",
            linestyle="--",
            linewidth=1,
        )
        daily.set_title("Daily abnormal return", loc="left", fontweight="bold")
        after = curve.loc[days.ge(0)]
        total.plot(
            after.relative_day,
            after.mean_car,
            color="#087f77",
            marker=".",
        )
        total.set_title("Cumulative abnormal return from day 0", loc="left", fontweight="bold")
        total.set_xlabel("Trading sessions relative to event")
        for axis in (daily, total):
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.axhline(0, color="#78909c", linewidth=0.7)
            axis.grid(axis="y", color="#e4ebf1")
            axis.spines[:].set_visible(False)
        with BytesIO() as image:
            canvas.print_png(image)
            return image.getvalue()
