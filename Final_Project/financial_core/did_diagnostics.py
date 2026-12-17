"""Two-group DID checks using a daily treated-minus-control outcome series."""

from dataclasses import dataclass
from io import BytesIO
from itertools import combinations
from math import comb, fsum, isclose

import numpy as np
import pandas as pd

from .econometrics import estimate_did
from .visualization import _DRAW_LOCK


MAX_LABELINGS = 4096


@dataclass(frozen=True)
class _GapFit:
    """Slope, Newey-West uncertainty and fitted daily values [sessions]."""

    slope: float
    std_error: float
    p_value: float | None
    fitted: pd.Series


def _fit_gap(gap: pd.Series, regressor: pd.Series, lags: int) -> _GapFit:
    """Regress the daily gap on an intercept and a single time or period variable.

    Args:
        gap: Daily equal-weight treatment minus control outcomes [days].
        regressor: Aligned time counter or post indicator [days].
        lags: Bartlett kernel truncation lag in trading sessions.

    Returns:
        OLS slope and two-sided asymptotic inference with finite-sample
        covariance correction. A degenerate standard error has no p-value.
    """
    import statsmodels.api as sm

    design = sm.add_constant(regressor.astype(float))
    fit = sm.OLS(gap, design).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": lags, "use_correction": True},
        use_t=False,
    )
    error = float(fit.bse.iloc[1])
    return _GapFit(
        slope=float(fit.params.iloc[1]),
        std_error=error,
        p_value=float(fit.pvalues.iloc[1]) if error > 1e-15 else None,
        fitted=fit.fittedvalues,
    )


def _daily_groups(panel: pd.DataFrame) -> pd.DataFrame | None:
    """Construct an aligned gap only for balanced groups and a shared intervention.

    Args:
        panel: Numeric outcome, treated and post fields [observations, fields]
            with optional date and symbol identifiers.

    Returns:
        Group means, gap and post indicator [days, fields]. Undated or unbalanced
        legacy panels remain eligible for the pooled 2x2 estimate alone.
    """
    if "date" not in panel:
        return None
    dates = pd.to_datetime(panel["date"], errors="coerce").dt.normalize()
    if dates.isna().any():
        return None
    rows = panel.assign(date=dates)
    if "symbol" in rows:
        if rows["symbol"].isna().any() or rows.duplicated(["date", "symbol"]).any():
            return None
        membership = rows.groupby("symbol").agg(
            group=("treated", "nunique"),
            days=("date", "size"),
        )
        if not membership["group"].eq(1).all() or not membership["days"].eq(dates.nunique()).all():
            return None

    by_day = rows.groupby(["date", "treated"])["outcome"]
    sizes = by_day.size().unstack(fill_value=0)
    if sizes.nunique().gt(1).any() or sizes.eq(0).any().any():
        return None
    periods = rows.groupby("date")["post"]
    post = periods.first()
    if periods.nunique().gt(1).any() or not post.is_monotonic_increasing:
        return None
    if post.eq(0).sum() < 4 or post.eq(1).sum() < 2:
        return None

    daily = by_day.mean().unstack().rename(columns={0: "control_return", 1: "treated_return"})
    daily.columns.name = None
    daily["gap"] = daily["treated_return"] - daily["control_return"]
    daily["post"] = post
    return daily


def _labelings(panel: pd.DataFrame, observed: float) -> pd.DataFrame:
    """Enumerate all same-size treatment assignments on a balanced panel.

    Args:
        panel: Balanced panel [stock days, fields] with fixed group membership.
        observed: Actual DID interaction, used as the absolute-value threshold.

    Returns:
        Label assignments and effects [assignments, fields]. An empty table
        indicates that exhaustive enumeration would exceed MAX_LABELINGS.
    """
    actual = frozenset(panel.loc[panel["treated"].eq(1), "symbol"])
    periods = panel.groupby(["symbol", "post"])["outcome"].mean().unstack()
    if comb(len(periods), len(actual)) > MAX_LABELINGS:
        return pd.DataFrame()

    # On a balanced panel the interaction equals the contrast of the stocks'
    # own changes. Reassign the labels only, keeping all daily observations.
    changes = (periods[1] - periods[0]).to_dict()
    records: list[dict] = []
    for members in combinations(changes, len(actual)):
        group = frozenset(members)
        treated = fsum(changes[key] for key in members) / len(group)
        controls = [value for key, value in changes.items() if key not in group]
        contrast = treated - fsum(controls) / len(controls)
        tied = isclose(
            abs(contrast),
            abs(observed),
            rel_tol=1e-12,
            abs_tol=1e-14,
        )
        records.append({
            "treated_symbols": ",".join(map(str, members)),
            "did": contrast,
            "is_observed": group == actual,
            "is_extreme": abs(contrast) > abs(observed) or tied,
        })
    return pd.DataFrame(records)


def _diagnostics(daily: pd.DataFrame, did: float) -> dict[str, float | str | int | None]:
    """Check daily effects and two pre-intervention falsification tests.

    Args:
        daily: Balanced daily gap table [days, fields], extended in place with
            pre-period fits and placebo flags for independent verification.
        did: Interaction estimate from the original stock-day panel.

    Returns:
        Daily Newey-West uncertainty, pre-period slope and midpoint placebo.
    """
    before = daily.loc[daily["post"].eq(0), "gap"]
    lags = min(5, len(before) - 2)
    effect = _fit_gap(daily["gap"], daily["post"], lags)
    if not isclose(effect.slope, did, abs_tol=1e-12):
        raise ValueError("逐日组间收益差和股票日双重差分估计不一致")

    # Only the pre-period enters either diagnostic. With an odd number of
    # sessions, the midpoint belongs to the second placebo period.
    index = pd.Series(range(len(before)), index=before.index, name="session")
    midpoint = len(before) // 2
    pseudo_post = index.ge(midpoint).astype(int)
    trend = _fit_gap(before, index, lags)
    placebo = _fit_gap(before, pseudo_post, lags)
    daily["pretrend_fit"] = trend.fitted
    daily["placebo_post"] = pseudo_post
    return {
        "did_hac_std_error": effect.std_error,
        "did_hac_p_value": effect.p_value,
        "pretrend_slope": trend.slope,
        "pretrend_std_error": trend.std_error,
        "pretrend_p_value": trend.p_value,
        "placebo_date": before.index[midpoint].date().isoformat(),
        "placebo_did": placebo.slope,
        "placebo_std_error": placebo.std_error,
        "placebo_p_value": placebo.p_value,
        "pre_days": len(before),
        "post_days": len(daily) - len(before),
        "hac_lags": lags,
    }


def diagnose_did(
    panel: pd.DataFrame,
    outcome: str = "outcome",
    treated: str = "treated",
    post: str = "post",
) -> dict[str, pd.DataFrame]:
    """Reconcile pooled DID with four cell means and balanced daily estimates.

    Args:
        panel: Observations [stock days, fields] with optional date and symbol.
        outcome: Numeric dependent variable, normally a daily simple return.
        treated: Binary treatment membership field.
        post: Binary period indicator, one from the intervention date inclusive.

    Returns:
        One-row metrics, four group-period means and counts, and a daily table
        when the panel supports trend and placebo tests on comparable groups.
        The label reassignment table is descriptive under nonrandom treatment.
    """
    estimates = estimate_did(
        panel,
        outcome,
        treated,
        post,
    )
    rows = pd.DataFrame(
        {
            "outcome": panel[outcome].astype(float),
            "treated": panel[treated].astype(int),
            "post": panel[post].astype(int),
        }
    )
    for field in ("date", "symbol"):
        if field in panel and field not in {outcome, treated, post}:
            rows[field] = panel[field]

    cells = rows.groupby(["treated", "post"]).agg(
        mean_return=("outcome", "mean"),
        n_obs=("outcome", "size"),
    )
    means = cells["mean_return"]
    did = float(estimates["did"].iloc[0])
    contrast = (means[1, 1] - means[1, 0]) - (means[0, 1] - means[0, 0])
    if not isclose(did, contrast, abs_tol=1e-12):
        raise ValueError("DID 交互项与四组均值复算结果不符")

    result = {"did_cells": cells.reset_index()}
    daily = _daily_groups(rows)
    if daily is not None:
        estimates = estimates.assign(**_diagnostics(daily, did))
        result["did_daily"] = daily.reset_index()
        if "symbol" in rows:
            sizes = rows.groupby("treated")["symbol"].nunique()
            estimates = estimates.assign(n_treated=int(sizes[1]), n_control=int(sizes[0]))
            assignments = _labelings(rows, did)
            if not assignments.empty:
                result["did_permutations"] = assignments
                estimates = estimates.assign(
                    permutation_count=len(assignments),
                    permutation_extreme_count=int(assignments["is_extreme"].sum()),
                    permutation_share=float(assignments["is_extreme"].mean()),
                )
    result["metrics"] = estimates.assign(
        treated_pre=float(means[1, 0]),
        treated_post=float(means[1, 1]),
        control_pre=float(means[0, 0]),
        control_post=float(means[0, 1]),
    )
    return result


def plot_did(daily: pd.DataFrame) -> bytes:
    """Render the daily group gap, period means and pre-period linear fit.

    Args:
        daily: Output of diagnose_did [sessions, fields] with a dated index column.

    Returns:
        A PNG with raw observations, fitted trend and intervention cutoffs.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    before = daily.loc[daily["post"].eq(0)]
    after = daily.loc[daily["post"].eq(1)]
    cutoff = after["date"].iloc[0]
    placebo = before.loc[before["placebo_post"].eq(1), "date"].iloc[0]
    with _DRAW_LOCK:
        figure = Figure(figsize=(10, 5.6), dpi=140, layout="constrained")
        canvas = FigureCanvasAgg(figure)
        detail, summary = figure.subplots(2, sharex=True)
        detail.plot(
            daily["date"],
            daily["gap"],
            color="#4c7d9d",
            linewidth=0.85,
            label="Daily gap",
        )
        detail.set_title("Treated minus control", loc="left", fontweight="bold")
        summary.set_title("Period means and pre-intervention fit", loc="left", fontweight="bold")
        for group, label, color in (
            (before, "Pre mean", "#1857a1"),
            (after, "Post mean", "#087f77"),
        ):
            summary.plot(
                group["date"],
                [group["gap"].mean()] * len(group),
                label=label,
                color=color,
                linewidth=2,
            )
        summary.plot(
            before["date"],
            before["pretrend_fit"],
            label="Pre trend",
            color="#9040a1",
            linewidth=1.8,
        )

        for axis in (detail, summary):
            axis.axhline(0, color="#98a7b4", linewidth=0.7)
            axis.axvline(
                placebo,
                color="#617687",
                linestyle=":",
                label=f"Placebo {placebo:%Y-%m-%d}" if axis is detail else None,
            )
            axis.axvline(
                cutoff,
                color="#cd632a",
                linestyle="--",
                label=f"Intervention {cutoff:%Y-%m-%d}" if axis is detail else None,
            )
            axis.yaxis.set_major_formatter(PercentFormatter(1.0))
            axis.spines[:].set_visible(False)
            axis.tick_params(colors="#52647a", length=0, pad=7)
            axis.grid(axis="y", color="#e4ebf1")
            axis.margins(x=0.01, y=0.15)
            axis.legend(
                frameon=False,
                ncol=3,
                fontsize=8,
                loc="upper right",
            )
        locator = AutoDateLocator(minticks=3, maxticks=8)
        summary.xaxis.set_major_locator(locator)
        summary.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        with BytesIO() as image:
            canvas.print_png(image)
            return image.getvalue()
