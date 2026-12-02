"""Causal rolling AR(p) forecasts of stock log returns."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_autoregression(
    returns: pd.DataFrame, params: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate AR(p) on trailing returns and recursively forecast each decision horizon.

    Args:
        returns: Daily log returns [trading sessions, stocks] in chronological order.
        params: Lag order, training window, forecast horizon and refit spacing.

    Returns:
        Annualized mean predicted log-return panel [sessions, stocks] and a fit table
        containing dates, intercepts, lag coefficients, residual RMS and stability.
        Singular, non-stationary fits and missing price histories yield missing forecasts.
    """
    order, window = params["ar_order"], params["window"]
    horizon, spacing = params["horizon"], params["refit_every"]
    if window <= 2 * order + 1:
        raise ValueError("AR 模型训练窗口须大于两倍滞后阶数加一。")
    predictions = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    fits = []
    for col, symbol in enumerate(returns.columns):
        series = returns[symbol].to_numpy(dtype=float)
        for origin in range(window, len(series), spacing):
            history = series[origin - window + 1 : origin + 1]
            if not np.isfinite(history).all():
                continue
            lags = np.lib.stride_tricks.sliding_window_view(history, order + 1)
            design = np.column_stack((np.ones(len(lags)), lags[:, :-1][:, ::-1]))
            coeffs, _, rank, _ = np.linalg.lstsq(design, lags[:, -1], rcond=None)
            roots = np.roots(np.r_[1.0, -coeffs[1:]])
            stable = bool(rank == order + 1 and np.max(np.abs(roots)) < 1)
            residuals = lags[:, -1] - design @ coeffs
            fits.append(
                {
                    "date": returns.index[origin],
                    "symbol": symbol,
                    "order": order,
                    "train_start": returns.index[origin - window + 1],
                    "train_end": returns.index[origin],
                    "observations": len(lags),
                    "stable": stable,
                    "residual_rms": np.sqrt(np.mean(residuals**2)),
                    "intercept": coeffs[0],
                    **{f"lag_{i}": c for i, c in enumerate(coeffs[1:], 1)},
                }
            )
            if not stable:
                continue
            for pos in range(origin, min(origin + spacing, len(series))):
                state = series[pos - order + 1 : pos + 1][::-1].copy()
                if not np.isfinite(state).all():
                    continue
                total = 0.0
                for _ in range(horizon):
                    step = float(coeffs[0] + coeffs[1:] @ state)
                    total += step
                    state[1:] = state[:-1]
                    state[0] = step
                predictions.iat[pos, col] = total * 252 / horizon
    return predictions, pd.DataFrame(fits)
