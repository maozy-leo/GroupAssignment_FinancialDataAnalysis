"""Causal equity signals and out-of-sample cross-sectional diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def long_panel(panel: pd.DataFrame, value: str) -> pd.DataFrame:
    """Return finite observations from a wide date by stock input."""
    finite = panel.where(np.isfinite(panel))
    return (
        finite.rename_axis(index="date", columns="symbol")
        .stack()
        .dropna()
        .rename(value)
        .reset_index()
    )


def forward_returns(
    close: pd.DataFrame,
    opening: pd.DataFrame | None,
    horizon: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate labels with explicitly recorded realization dates.

    Args:
        close: Adjusted closing prices [sessions, symbols].
        opening: Adjusted opening prices on the same grid, when available.
        horizon: Positive number of holding sessions.

    Returns:
        Forward simple returns and the date on which each label became knowable.
        With open bars the position opens next session and exits on its final close.
        A close-only input executes at the following close and holds for horizon bars.
    """
    offset = horizon if opening is not None else horizon + 1
    entry = opening if opening is not None else close
    labels = close.shift(-offset).div(entry.shift(-1)).sub(1)
    matured = close.index.to_series().shift(-offset)
    return labels, matured


def ridge_forecast(
    prices: pd.DataFrame,
    opening: pd.DataFrame | None,
    params: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train rolling, standardized per-stock ridge models using matured forward labels.

    Args:
        prices: Adjusted close panel [sessions, symbols].
        opening: Adjusted open panel, or None for a next-close label.
        params: Fit window, refit interval, forecast horizon and ridge penalty.

    Returns:
        Annual arithmetic expected returns [sessions, symbols] and a fit audit
        identifying each training interval, final realized label and sample size.
    """
    horizon = params["horizon"]
    window = params["window"]
    returns = prices.pct_change(fill_method=None)
    labels, maturity = forward_returns(prices, opening, horizon)
    offset = horizon if opening is not None else horizon + 1
    output = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    audit = []
    for symbol in prices:
        features = pd.DataFrame(
            {
                "return_1": returns[symbol],
                "momentum_5": prices[symbol].pct_change(5, fill_method=None),
                "momentum_20": prices[symbol].pct_change(20, fill_method=None),
                "volatility_20": returns[symbol].rolling(20).std(),
                "market_relative": returns[symbol] - returns.mean(axis=1),
            }
        )
        joint = features.assign(label=labels[symbol])
        for index in range(20 + window + offset - 1, len(prices), params["refit_every"]):
            last = index - offset
            history = joint.iloc[last - window + 1 : last + 1].dropna()
            if len(history) < max(5, int(0.8 * window)):
                continue
            scoring = features.iloc[index : index + params["refit_every"]].dropna()
            if scoring.empty:
                continue
            scaler = StandardScaler().fit(history[features.columns])
            model = Ridge(alpha=params["ridge_penalty"]).fit(
                scaler.transform(history[features.columns]),
                history["label"],
            )
            output.loc[scoring.index, symbol] = (
                model.predict(scaler.transform(scoring)) * 252 / horizon
            )
            audit.append(
                (
                    prices.index[index],
                    symbol,
                    history.index[0],
                    history.index[-1],
                    maturity.loc[history.index[-1]],
                    len(history),
                    scoring.index[-1],
                )
            )
    columns = [
        "date",
        "symbol",
        "train_start",
        "train_end",
        "last_label_date",
        "observations",
        "last_prediction_date",
    ]
    return output, pd.DataFrame(audit, columns=columns)


def signal_panel(
    prices: pd.DataFrame,
    opening: pd.DataFrame | None,
    params: dict,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compute predictable annualized return or annualized risk by stock.

    Args:
        prices: Adjusted daily closes [sessions, stocks].
        opening: Matching adjusted open panel for supervised returns.
        params: Signal method and validated parameters.

    Returns:
        Wide predictor and any additional rolling fit audit.
    """
    prices = prices.where(prices > 0)
    logs = np.log(prices)
    returns = logs.diff()
    window = params["window"]
    method = params["method"]
    if method == "autoregression":
        from .autoregression import rolling_autoregression

        predicted, audit = rolling_autoregression(returns, params)
        return predicted, {"fits": audit}
    if method == "ridge":
        predicted, audit = ridge_forecast(prices, opening, params)
        return predicted, {"fits": audit}
    if method == "garch":
        predicted, audit = garch_volatility(returns, params)
        return predicted, {"fits": audit}
    if method == "capm":
        simple = prices.pct_change(fill_method=None)
        # This deliberately uses only stocks from the requested point-in-time
        # sample. Beta measures exposure to this equal-weight research proxy.
        proxy = simple.mean(axis=1)
        betas = (
            simple.rolling(window)
            .cov(proxy)
            .div(proxy.rolling(window).var().clip(lower=1e-12), axis=0)
        )
        forecasts = params["risk_free_rate"] + betas * params["market_premium"]
        return forecasts, {"exposures": long_panel(betas, "beta")}
    if method in {"momentum", "reversal"}:
        sign = 1 if method == "momentum" else -1
        result = sign * logs.diff(window) * 252 / window
    elif method == "trend":
        result = (logs - logs.rolling(window).mean()) * 252 / window
    elif method == "volatility":
        result = returns.rolling(window).std() * np.sqrt(252)
    elif method == "ewma":
        result = returns.ewm(span=window, min_periods=window, adjust=False).std() * np.sqrt(252)
    elif method == "ar1":
        previous = returns.shift(1)
        rolling = previous.rolling(window)
        beta = (
            rolling.cov(returns, pairwise=False)
            .div(rolling.var().clip(lower=1e-12))
            .clip(-0.98, 0.98)
        )
        mean = returns.rolling(window).mean()
        result = (mean + beta * (returns - rolling.mean())) * 252
    else:
        raise ValueError(f"未知信号方法 {method}。")
    return result.replace([np.inf, -np.inf], np.nan), {}


def garch_volatility(returns: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit variance-targeted GARCH(1,1) by rolling Gaussian quasi-likelihood.

    Args:
        returns: Daily log-return matrix [sessions, stocks].
        params: Trailing fit window, refit interval and forward variance horizon.

    Returns:
        Annualized forward RMS volatility and dated parameter/likelihood estimates.
        Every fitted variance is updated using observable squared residuals only.
    """
    window, horizon = params["window"], params["horizon"]
    candidates = np.array(
        [
            (a, b)
            for a in (0.0, 0.025, 0.05, 0.10, 0.15, 0.22)
            for b in (0.0, 0.60, 0.75, 0.85, 0.90, 0.95)
            if a + b < 0.995
        ]
    )
    alphas, betas = candidates.T
    output = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    records = []
    for symbol in returns:
        series = returns[symbol].to_numpy()
        for origin in range(window, len(series), params["refit_every"]):
            history = series[origin - window + 1 : origin + 1]
            if not np.isfinite(history).all():
                continue
            target = max(np.mean(history**2), 1e-12)
            omegas = target * (1 - alphas - betas)
            variances = np.full(len(candidates), target)
            objective = np.zeros(len(candidates))
            for squared in history**2:
                objective += np.log(variances) + squared / variances
                variances = omegas + alphas * squared + betas * variances
            best = int(objective.argmin())
            omega, alpha, beta = omegas[best], alphas[best], betas[best]
            decay = np.mean((alpha + beta) ** np.arange(horizon))
            variance = variances[best]
            stop = min(origin + params["refit_every"], len(returns))
            for pos in range(origin, stop):
                if pos > origin:
                    if not np.isfinite(series[pos]):
                        break
                    variance = omega + alpha * series[pos] ** 2 + beta * variance
                output.at[returns.index[pos], symbol] = np.sqrt(
                    252 * (target + decay * (variance - target))
                )
            records.append(
                (returns.index[origin], symbol, omega, alpha, beta, window, objective[best])
            )
    columns = [
        "date",
        "symbol",
        "omega",
        "alpha",
        "beta",
        "observations",
        "negative_twice_loglik_constant_free",
    ]
    return output, pd.DataFrame(records, columns=columns)


def transform_panel(panel: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Transform each day's observable cross section without time-axis normalization."""
    method = params["method"]
    if method == "rank":
        count = panel.count(axis=1)
        ranks = panel.rank(axis=1)
        scaled = ranks.sub(1).div((count - 1).clip(lower=1), axis=0).sub(0.5).mul(2)
        # A sole observable name occupies the midpoint and missing peers stay missing.
        return scaled.add(count.eq(1).astype(float), axis=0)
    if method == "zscore":
        centered = panel.sub(panel.mean(axis=1), axis=0)
        return centered.div(panel.std(axis=1, ddof=0).clip(lower=1e-12), axis=0)
    if method == "negate":
        return -panel
    return panel.clip(-params["bound"], params["bound"])


def evaluate_signal(
    scores: pd.DataFrame,
    labels: pd.DataFrame,
    target_dates: pd.Series,
    groups: int,
) -> dict[str, pd.DataFrame]:
    """Compute realized cross-sectional rank IC and equal-weight quantile returns.

    Args:
        scores: Signal values [dates, stocks] truncated to the requested period.
        labels: Matched forward returns, NaN for unrealized/excluded observations.
        target_dates: Realization date at each signal origin.
        groups: Requested quantile count.

    Returns:
        Daily IC, quantile observations and aggregate diagnostic metrics.
    """
    # Membership is fixed at signal time, before future prices determine label coverage.
    score_count = scores.count(axis=1)
    ranks_at_close = scores.rank(axis=1)
    bins = (ranks_at_close.sub(1).div(score_count, axis=0) * groups).apply(np.floor).add(1)
    valid_origin = score_count.ge(groups) & scores.nunique(axis=1).gt(1) & target_dates.notna()
    bins = bins.loc[valid_origin]

    complete = scores.notna() & labels.notna()
    scores = scores.where(complete)
    labels = labels.where(complete)
    count = complete.sum(axis=1)
    rank = scores.rank(axis=1)
    ic = rank.corrwith(labels.rank(axis=1), axis=1).where(count >= 2)
    ic_table = (
        pd.DataFrame(
            {
                "target_date": target_dates,
                "rank_ic": ic,
                "observations": count,
            }
        )
        .dropna()
        .rename_axis("date")
        .reset_index()
    )
    ic_table["cumulative_rank_ic"] = ic_table["rank_ic"].cumsum()
    # Tied scores share a quantile; cells with equal scores convey no ordering.
    grouped = long_panel(bins, "group").merge(
        long_panel(labels, "forward_return"), on=["date", "symbol"], how="left"
    )
    quantiles = grouped.groupby(["date", "group"], as_index=False).agg(
        forward_return=("forward_return", "mean"),
        observations=("forward_return", "count"),
        members=("symbol", "size"),
    )
    quantiles["target_date"] = quantiles["date"].map(target_dates)
    quantiles["group"] = quantiles["group"].astype(int)
    if ic_table.empty:
        raise ValueError("因子评估缺少非恒定截面、足够股票或已实现的远期收益。")
    spreads = quantiles.pivot(index="date", columns="group", values="forward_return")
    summary = {
        "mean_rank_ic": ic_table["rank_ic"].mean(),
        "ic_std": ic_table["rank_ic"].std(ddof=0),
        "positive_ic_fraction": (ic_table["rank_ic"] > 0).mean(),
        "observations": len(ic_table),
    }
    if 1 in spreads and groups in spreads:
        spread = (spreads[groups] - spreads[1]).dropna()
        if not spread.empty:
            summary["mean_top_minus_bottom"] = spread.mean()
    coverage = pd.DataFrame({
        "factor_observations": score_count,
        "missing_factor": scores.shape[1] - score_count,
        "matched_returns": count,
        "group_eligible": valid_origin,
    }).rename_axis("date").reset_index()
    return {"ic": ic_table, "quantiles": quantiles, "coverage": coverage, "metrics": pd.DataFrame([summary])}
