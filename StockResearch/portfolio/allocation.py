"""Rolling long-only equity allocation with estimation and risk attribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .views import posterior_returns


def _solve(
    expected: np.ndarray,
    covariance: np.ndarray,
    params: dict,
) -> np.ndarray:
    """Solve bounded long-only allocations in the current eligible universe.

    Args:
        expected: Annual return estimates [stocks].
        covariance: Conditional annual covariance [stocks, stocks].
        params: Validated allocation method, exposure and optimization parameters.

    Returns:
        Risky target weights [stocks]. Residual wealth stays in cash.
    """
    n = len(expected)
    cap = params["max_weight"]
    gross = min(params["gross_exposure"], n * cap)
    equal = np.full(n, gross / n)
    method = params["method"]
    if method == "top_k":
        k = min(n, params["top_k"])
        weights = np.zeros(n)
        weights[np.argsort(-expected, kind="stable")[:k]] = min(cap, gross / k)
        return weights
    if method == "equal" or n == 1 or np.isclose(gross, n * cap):
        return equal

    def objective(weights: np.ndarray) -> float:
        marginal = covariance @ weights
        variance = max(1e-16, weights @ marginal)
        if method == "min_variance":
            return float(variance)
        if method == "risk_parity":
            shares = weights * marginal / variance
            return float(np.square(shares - 1 / n).sum())
        if method == "max_sharpe":
            return float(
                -(weights @ expected - gross * params["risk_free_rate"]) / np.sqrt(variance)
            )
        return float(0.5 * params["risk_aversion"] * variance - weights @ expected)

    starts = [equal]
    if method == "max_sharpe" and (expected <= params["risk_free_rate"]).all():
        # The negative-premium ratio is not globally concave; consider each
        # single-stock preference and disclose the local nature of SLSQP.
        for i in range(n):
            trial = equal.copy()
            trial[i] = min(cap, gross)
            trial[np.arange(n) != i] = (gross - trial[i]) / (n - 1)
            starts.append(trial)
    solutions = []
    for initial in starts:
        solution = minimize(
            objective,
            initial,
            method="SLSQP",
            bounds=[(0, cap)] * n,
            constraints=[{"type": "eq", "fun": lambda w: w.sum() - gross}],
            options={"maxiter": 200, "ftol": 1e-10},
        )
        if solution.success and abs(solution.x.sum() - gross) < 1e-6:
            solutions.append(np.clip(solution.x, 0, cap))
    if not solutions:
        raise ValueError(f"{method} 组合求解失败，检查窗口和权重约束。")
    return min(solutions, key=objective)


def decision_dates(index: pd.DatetimeIndex, start: str, frequency: str) -> pd.DatetimeIndex:
    """Select rebalance closes and the prior close used to seed opening exposure."""
    first = index.searchsorted(pd.Timestamp(start))
    active = index[first:]
    if frequency == "daily":
        scheduled = active
    else:
        period = index.to_period("W-SUN" if frequency == "weekly" else "M")
        scheduled = index[~period.duplicated() & (index >= pd.Timestamp(start))]
    # Seed opening exposure with the last observed close before the study.
    return index[max(0, first - 1) : first].union(scheduled)


def _frontier(
    expected: np.ndarray,
    covariance: np.ndarray,
    params: dict,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """Trace the final conditional, capped, long-only mean–variance frontier.

    Args:
        expected: Annualized expected returns [eligible stocks].
        covariance: Annualized covariance [eligible stocks, eligible stocks].
        params: Per-name cap and gross budget before optional overlays.
        as_of: Date of the fitted estimates.

    Returns:
        Achievable volatility and return pairs from the minimum-risk portfolio
        to the maximum-return endpoint, before turnover or volatility scaling.
    """
    minimum = _solve(expected, covariance, {**params, "method": "min_variance"})
    gross = minimum.sum()
    cap = params["max_weight"]
    maximum = np.zeros_like(minimum)
    remaining = gross
    for j in np.argsort(-expected, kind="stable"):
        maximum[j] = min(cap, remaining)
        remaining -= maximum[j]
    weights = [minimum]
    if (maximum - minimum) @ expected > 1e-8:
        for ratio in np.linspace(0, 1, 19)[1:]:
            feasible = (1 - ratio) * minimum + ratio * maximum
            target = feasible @ expected
            solution = minimize(
                lambda w: float(w @ covariance @ w),
                feasible,
                method="SLSQP",
                bounds=[(0, cap)] * len(minimum),
                constraints=[
                    {"type": "eq", "fun": lambda w: w.sum() - gross},
                    {"type": "ineq", "fun": lambda w: w @ expected - target},
                ],
                options={"maxiter": 200, "ftol": 1e-10},
            )
            if not solution.success:
                raise ValueError(f"有效前沿求解失败：{solution.message}")
            weights.append(solution.x)
    return pd.DataFrame(
        [
            {
                "date": as_of,
                "volatility": np.sqrt(w @ covariance @ w),
                "expected_return": w @ expected,
            }
            for w in weights
        ]
    )


def allocate(
    prices: pd.DataFrame,
    alpha: pd.DataFrame | None,
    risk: pd.DataFrame | None,
    start: str,
    params: dict,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Estimate each rebalance solely from information available at that close.

    Args:
        prices: Adjusted closes [warmup and evaluation dates, stocks].
        alpha: Optional dated forecast/score matrix matching prices.
        risk: Optional matching matrix of positive annual volatility forecasts.
        start: Requested evaluation start.
        params: Weight cap, gross exposure, risk budget, turnover and estimation method.

    Returns:
        Date-indexed risky target weights and long-form weights/diagnostics tables.
        Relative risk contributions sum to one whenever forecast variance is positive.
    """
    returns = prices.pct_change(fill_method=None)
    window = params["lookback"]
    previous = pd.Series(0.0, index=prices.columns)
    records = []
    view_history = []
    estimates = []
    batches = []
    for day in decision_dates(prices.index, start, params["frequency"]):
        sample = returns.loc[:day].tail(window)
        if len(sample) < window:
            continue
        eligible = sample.notna().sum().ge(max(5, int(0.8 * window))) & prices.loc[day].notna()
        if alpha is not None:
            eligible &= alpha.loc[day].notna()
        if risk is not None:
            eligible &= risk.loc[day].gt(0) & risk.loc[day].lt(10)
        columns = eligible[eligible].index
        if not len(columns):
            continue
        # Synchronous observations give a positive-semidefinite covariance estimate.
        train = sample[columns].dropna()
        if len(train) < max(5, int(0.6 * window)):
            continue
        cov = train.cov().to_numpy() * 252
        std = np.sqrt(np.maximum(np.diag(cov), 1e-10))
        corr = cov / np.outer(std, std)
        conditional = risk.loc[day, columns].to_numpy() if risk is not None else std
        cov = corr * np.outer(conditional, conditional)
        shrinkage = params["cov_shrinkage"]
        cov = (
            (1 - shrinkage) * cov
            + shrinkage * np.diag(conditional**2)
            + 1e-10 * np.eye(len(columns))
        )
        expected = train.mean().to_numpy() * 252
        if alpha is not None:
            signal = alpha.loc[day, columns]
            if params["alpha_mode"] == "rank":
                centered = (signal.rank() - (len(columns) + 1) / 2) / max((len(columns) - 1) / 2, 1)
                expected = params["risk_free_rate"] + centered.to_numpy() * params["alpha_strength"]
            else:
                expected = signal.to_numpy()
        if params["method"] == "black_litterman":
            prior, posterior = posterior_returns(
                cov,
                expected,
                params["view_confidence"],
                params["risk_aversion"],
                params["risk_free_rate"],
            )
            view_history.append(
                pd.DataFrame(
                    {
                        "date": day,
                        "symbol": columns,
                        "prior": prior,
                        "view": expected,
                        "posterior": posterior,
                        "confidence": params["view_confidence"],
                    }
                )
            )
            expected = posterior
        allocation = _solve(expected, cov, params)
        planned_vol = float(np.sqrt(allocation @ cov @ allocation))
        target_vol = params["target_volatility"]
        if target_vol > 0 and planned_vol > target_vol:
            allocation *= target_vol / planned_vol
        target = pd.Series(0.0, index=prices.columns)
        target.loc[columns] = allocation
        # Ineligible names get a zero target. Their forced removal takes precedence
        # over the turnover budget and can remain unfilled at the next session.
        retained = previous.where(eligible, 0.0)
        forced_turnover = float((previous - retained).abs().sum())
        distance = float((target - retained).abs().sum())
        budget = max(0, params["max_turnover"] - forced_turnover)
        if distance > budget:
            target = retained + (target - retained) * budget / distance
        w = target.loc[columns].to_numpy()
        variance = float(w @ cov @ w)
        rc = pd.Series(0.0, index=prices.columns)
        if variance > 0:
            rc.loc[columns] = w * (cov @ w) / variance
        planned = float((target - previous).abs().sum())
        records.extend((day, symbol, target[symbol], rc[symbol]) for symbol in prices)
        estimates.append(
            (day, w @ expected, np.sqrt(variance), target.sum(), planned, len(train), len(columns))
        )
        batches.append(target.rename(day))
        last_columns = columns.copy()
        previous = target
    if not records:
        raise ValueError("评估期内无可估计的目标权重。请增加预热历史、放宽窗口或检查风险输入。")
    details = pd.DataFrame(records, columns=["date", "symbol", "weight", "risk_contribution"])
    diag = pd.DataFrame(
        estimates,
        columns=[
            "date",
            "expected_return",
            "expected_volatility",
            "gross_exposure",
            "target_turnover",
            "train_observations",
            "eligible_count",
        ],
    )
    last_estimate = batches[-1].name
    # Retain the moment matrices from the most recent successfully emitted batch.
    forecast_covariance = pd.DataFrame(cov, index=last_columns, columns=last_columns)
    deviation = np.sqrt(np.diag(cov))
    matrix = (
        forecast_covariance.rename_axis(index="symbol", columns="peer")
        .stack()
        .rename("covariance")
        .reset_index()
    )
    matrix["correlation"] = (cov / np.outer(deviation, deviation)).flatten()
    matrix["date"] = last_estimate
    return pd.DataFrame(batches), {
        **({"views": pd.concat(view_history, ignore_index=True)} if view_history else {}),
        "weights": details,
        "diagnostics": diag,
        "covariance": matrix,
        "frontier": _frontier(
            expected,
            cov,
            params,
            last_estimate,
        ),
    }
