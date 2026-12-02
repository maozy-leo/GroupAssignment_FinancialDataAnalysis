"""Historical left-tail losses and time-series diagnostics on dated equity observations."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss


def _worst_mean(returns: np.ndarray, probability: float) -> float:
    """Average the worst probability mass, fractionally weighting the boundary return."""
    count = len(returns) * probability
    boundary = math.ceil(count) - 1
    ordered = np.partition(returns, boundary)
    return -float((ordered[:boundary].sum() + (count - boundary) * ordered[boundary]) / count)


def historical_tail(
    prices: pd.DataFrame,
    window: int,
    probability: float,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Estimate one-session expected shortfall from overlapping historical windows.

    Args:
        prices: Ordered adjusted closing prices, float panel [sessions, stocks].
        window: Number of consecutive, observed daily simple returns per estimate.
        probability: Fraction of worst returns included in the empirical tail.

    Returns:
        Expected shortfall panel [sessions, stocks] in simple loss units and a
        final-date distribution audit. A gain throughout the tail gives a negative loss.
    """
    if window < 20 or not 0 < probability <= 0.25:
        raise ValueError("尾部估计要求 window 至少 20，且 probability 在 (0, 0.25]。")
    daily = prices.pct_change(fill_method=None)
    estimates = daily.rolling(window).apply(_worst_mean, raw=True, args=(probability,))
    last = daily.tail(window).dropna(axis="columns")
    rows = []
    if len(last) == window:
        boundary = math.ceil(window * probability) - 1
        for symbol, sample in last.items():
            values = sample.to_numpy()
            distinct = values.min() < values.max()
            rows.append(
                {
                    "date": last.index[-1],
                    "symbol": symbol,
                    "observations": window,
                    "tail_probability": probability,
                    "sample_from": last.index[0],
                    "var_loss": -np.partition(values, boundary)[boundary],
                    "expected_shortfall": estimates[symbol].iloc[-1],
                    "skewness": stats.skew(values, bias=False) if distinct else None,
                    "excess_kurtosis": stats.kurtosis(values, bias=False) if distinct else None,
                    "jarque_bera_p": stats.jarque_bera(values).pvalue if distinct else None,
                }
            )
    columns = [
        "date",
        "symbol",
        "observations",
        "tail_probability",
        "sample_from",
        "var_loss",
        "expected_shortfall",
        "skewness",
        "excess_kurtosis",
        "jarque_bera_p",
    ]
    return estimates, {"tail_distribution": pd.DataFrame(rows, columns=columns)}


def stationarity_diagnostics(
    prices: pd.DataFrame,
    window: int,
    series: str,
) -> dict[str, pd.DataFrame]:
    """Test the trailing contiguous series for each stock at the snapshot's final close.

    Args:
        prices: Float panel of adjusted closes [sessions, stocks] in date order.
        window: Maximum number of observations in each regression, at least 30.
        series: Either log prices or one-session log returns.

    Returns:
        One diagnostics row per stock with both null hypotheses' p-values, the
        KPSS table bound, dates, observation counts and any reason for skipping.
    """
    if window < 30 or series not in {"log_price", "log_return"}:
        raise ValueError("window 须至少 30，series 须为 log_price 或 log_return。")
    values = np.log(prices)
    if series == "log_return":
        values = values.diff()
    rows = []
    for symbol, sample in values.tail(window).items():
        missing = np.flatnonzero(sample.isna())
        contiguous = sample.iloc[missing[-1] + 1 :] if len(missing) else sample
        row = {
            "symbol": symbol,
            "date": prices.index[-1],
            "series": series,
            "sample_from": contiguous.index[0] if len(contiguous) else pd.NaT,
            "observations": len(contiguous),
            "status": "ok",
            "adf_p": None,
            "adf_lags": None,
            "kpss_p": None,
            "kpss_lags": None,
            "kpss_p_bound": None,
            "lag1_correlation": None,
        }
        if len(contiguous) < 30:
            row["status"] = "insufficient_history"
        elif np.ptp(contiguous) <= 1e-12:
            row["status"] = "constant_series"
        else:
            try:
                adf = adfuller(
                    contiguous,
                    regression="c",
                    autolag="AIC",
                    result_object=False,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", InterpolationWarning)
                    _, p_value, lags, _ = kpss(
                        contiguous,
                        regression="c",
                        nlags="auto",
                        result_object=False,
                    )
                bound = (
                    "at_most" if p_value == 0.01 else "at_least" if p_value == 0.1 else "estimate"
                )
                row.update(
                    adf_p=adf[1],
                    adf_lags=adf[2],
                    kpss_p=p_value,
                    kpss_lags=lags,
                    kpss_p_bound=bound,
                    lag1_correlation=contiguous.autocorr(),
                )
            except (ValueError, OverflowError, FloatingPointError, np.linalg.LinAlgError):
                row["status"] = "unestimable"
        rows.append(row)
    return {"stationarity": pd.DataFrame(rows)}
