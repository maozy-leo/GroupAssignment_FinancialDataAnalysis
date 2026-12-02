"""Combine direction-aligned factors using trailing, matured cross-sectional ICs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .signals import forward_returns


def _ic_weights(history: pd.DataFrame, params: dict) -> np.ndarray:
    """Estimate a capped factor portfolio from the historical mean and covariance of IC.

    Args:
        history: Complete daily, matured rank ICs [observations, factors].
        params: Risk penalty, covariance shrinkage intensity, and single-factor cap.

    Returns:
        Nonnegative weights [factors] summing to one.
    """
    mean = history.mean().to_numpy()
    covariance = history.cov().to_numpy()
    shrink = params["shrinkage"]
    covariance = (1 - shrink) * covariance + shrink * np.diag(np.diag(covariance))
    penalty = params["risk_aversion"]
    initial = np.full(len(mean), 1 / len(mean))
    if np.isclose(
        params["max_weight"],
        initial[0],
        rtol=0,
        atol=1e-12,
    ):
        return initial

    result = minimize(
        lambda w: float(penalty / 2 * w @ covariance @ w - w @ mean),
        initial,
        jac=lambda w: penalty * covariance @ w - mean,
        bounds=[(0, params["max_weight"])] * len(mean),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 200},
    )
    if not result.success:
        raise ValueError(f"因子组合优化失败：{result.message}")
    return result.x


def fit_factor_blend(
    prices: pd.DataFrame,
    opening: pd.DataFrame | None,
    features: dict[str, pd.DataFrame],
    params: dict,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Optimize a causal rolling blend of direction-aligned factors for stock selection.

    Args:
        prices: Chronological adjusted closing prices [sessions, stocks].
        opening: Adjusted tradable opening quotes aligned to prices, or None.
        features: Two to four named, direction-aligned score panels on the price grid.
        params: IC fitting window, label horizon, refit frequency, minimum dated IC
            observations, risk_aversion, covariance shrinkage and max_weight.

    Returns:
        Composite rank scores [sessions, stocks] with missing warmup rows, plus
        dated weights, fit_audit and realized ic_history for independent inspection.
        Each fit uses only labels whose realization date is on or before that close.
    """
    window = params["window"]
    min_observations = params["min_observations"]
    if not 2 <= len(features) <= 4 or prices.shape[1] < 3:
        raise ValueError("因子权重优化需要 2 至 4 个不同因子和至少 3 只股票。")
    if min_observations > window or params["max_weight"] * len(features) < 1 - 1e-10:
        raise ValueError("min_observations 超过估计窗口，或各因子的上限之和不足 100%。")
    labels, maturity = forward_returns(prices, opening, params["horizon"])
    panels = {
        name: value.reindex_like(prices).replace([np.inf, -np.inf], np.nan)
        for name, value in features.items()
    }
    # Form every daily IC on the identical cross-section of available factor/label pairs.
    common = prices.notna()
    for panel in panels.values():
        common &= panel.notna()
    complete = common & labels.notna()
    target_ranks = labels.where(complete).rank(axis=1)
    eligible_rows = complete.sum(axis=1) >= 3
    ics = pd.DataFrame(
        {
            key: panel.where(complete)
            .rank(axis=1)
            .corrwith(target_ranks, axis=1)
            .where(eligible_rows)
            for key, panel in panels.items()
        }
    )
    # Scale tradable scores using only features at the decision close.
    counts = common.sum(axis=1)
    normalized = [
        panel.where(common)
        .rank(axis=1)
        .sub((counts + 1) / 2, axis=0)
        .div(((counts - 1) / 2).clip(lower=1), axis=0)
        for panel in panels.values()
    ]
    # Numeric cube [sessions, stocks, factors]; NaNs on incomplete stock observations.
    ranked = np.stack([panel.to_numpy(dtype=float) for panel in normalized], axis=-1)
    predicted = np.full(prices.shape, np.nan)
    offset = params["horizon"] + int(opening is None)
    weights_rows: list[dict] = []
    audit_rows: list[dict] = []
    for index in range(min_observations + offset - 1, len(prices), params["refit_every"]):
        day = prices.index[index]
        newest = index - offset
        history = ics.iloc[max(0, newest - window + 1) : newest + 1].dropna()
        if len(history) < min_observations:
            continue
        weights = _ic_weights(history, params)
        stop = min(index + params["refit_every"], len(prices))
        predicted[index:stop] = ranked[index:stop] @ weights
        weights_rows.extend(
            {
                "date": day,
                "factor": factor,
                "weight": float(weight),
                "mean_rank_ic": float(history[factor].mean()),
            }
            for factor, weight in zip(panels, weights, strict=True)
        )
        audit_rows.append(
            {
                "date": day,
                "train_start": history.index[0],
                "train_end": history.index[-1],
                "last_label_date": maturity.loc[history.index[-1]],
                "observations": len(history),
            }
        )
    if not audit_rows:
        raise ValueError("已成熟且具备横截面变化的 IC 样本不足。请增加历史长度或放宽最少估计日数。")
    observed = (
        ics.rename_axis(index="date", columns="factor")
        .stack()
        .dropna()
        .rename("rank_ic")
        .reset_index()
    )
    observed["label_date"] = observed["date"].map(maturity)
    return pd.DataFrame(predicted, index=prices.index, columns=prices.columns), {
        "factor_weights": pd.DataFrame(weights_rows),
        "fit_audit": pd.DataFrame(audit_rows),
        "ic_history": observed,
    }
