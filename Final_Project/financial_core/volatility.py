"""Out-of-sample conditional variance and one-day Gaussian VaR diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .time_series import forecast_boundary


def _fit_garch(history: pd.Series) -> dict[str, float]:
    """Fit a zero-mean Gaussian GARCH(1,1) and convert results to daily decimals.

    Args:
        history: Training log returns [window] in decimals.

    Returns:
        GARCH coefficients and first one-step variance after this refit.
    """
    from arch import arch_model

    if history.nunique() < 2:
        raise ValueError(f"截至 {history.index[-1].date()} 的训练期收益为常数")
    # Percentage points improve conditioning. Both omega and variance scale quadratically.
    model = arch_model(
        history * 100,
        mean="Zero",
        vol="GARCH",
        p=1,
        q=1,
        rescale=False,
    )
    fit = model.fit(disp="off", show_warning=False)
    if fit.convergence_flag:
        raise ValueError(f"截至 {history.index[-1].date()} 的 GARCH 拟合未收敛，请调整窗口")
    forecast = fit.forecast(horizon=1, reindex=False)
    return {
        "omega": float(fit.params["omega"] / 10000),
        "alpha": float(fit.params["alpha[1]"]),
        "beta": float(fit.params["beta[1]"]),
        "first_variance": float(forecast.variance.iat[-1, 0] / 10000),
    }


def _garch_path(
    returns: pd.Series,
    split: int,
    window: int,
    refit_every: int,
) -> tuple[list[float], pd.DataFrame]:
    """Refit in blocks, updating each variance from the last realized innovation.

    Args:
        returns: Daily log returns [sessions], in decimals.
        split: Position of the first test target.
        window: Trailing training dates at each refit.
        refit_every: Number of one-day predictions before a new fit.

    Returns:
        Daily variances [test dates] and refit history [fits, fields].
    """
    forecasts: list[float] = []
    fits: list[dict] = []
    for position in range(split, len(returns), refit_every):
        training = returns.iloc[position - window:position]
        params = _fit_garch(training)
        fits.append({
            "train_start": training.index[0],
            "train_end": training.index[-1],
            "first_forecast": returns.index[position],
            **params,
        })
        variance = params["first_variance"]
        for realized in returns.iloc[position:position + refit_every]:
            forecasts.append(variance)
            variance = params["omega"] + params["alpha"] * realized**2 + params["beta"] * variance
    return forecasts, pd.DataFrame(fits)


def _score_variance(
    returns: pd.Series,
    variance: pd.Series,
    confidence: float,
) -> tuple[pd.Series, dict[str, float | int]]:
    """Score volatility and unconditional VaR coverage on identical test dates.

    Args:
        returns: Realized log returns [test dates] in decimals.
        variance: Positive forecasts [test dates] of daily second moments.
        confidence: Gaussian left-tail loss threshold probability.

    Returns:
        Loss thresholds [test dates], mean quasi-likelihood loss, breach
        count/rate and Kupiec LR test.
        The test does not address serial dependence of exceptions.
    """
    from scipy.special import xlogy
    from scipy.stats import chi2, norm

    if not np.isfinite(variance).all() or variance.le(0).any():
        raise ValueError(f"{variance.name} 预测方差须为有限正值，请检查收益序列")
    threshold = norm.ppf(confidence) * np.sqrt(variance)
    hits = int((-returns > threshold).sum())
    trials = len(returns)
    observed = hits / trials
    expected = 1 - confidence
    # xlogy handles zero or all breaches without taking log(0) directly.
    statistic = 2 * (
        xlogy(hits, observed / expected)
        + xlogy(trials - hits, (1 - observed) / (1 - expected))
    )
    return threshold, {
        "qlike": float((np.log(variance) + returns.pow(2) / variance).mean()),
        "breaches": hits,
        "breach_rate": observed,
        "kupiec_p": float(chi2.sf(max(0, statistic), 1)),
    }


def compare_variances(
    returns: pd.Series,
    oos_start: str,
    window: int = 504,
    refit_every: int = 21,
    decay: float = 0.94,
    confidence: float = 0.95,
) -> dict[str, pd.DataFrame]:
    """Compare GARCH, exponential and equal-weight second-moment forecasts.

    Args:
        returns: Daily log returns [sessions], in decimal units.
        oos_start: Earliest test date, YYYY-MM-DD.
        window: GARCH and historical estimation window, also the EWMA seed length.
        refit_every: Sessions between successive GARCH refits.
        decay: Weight on yesterday's variance in the EWMA recursion.
        confidence: Confidence level of each one-day Gaussian VaR.

    Returns:
        Summary [1, metrics], comparison [3, metrics], variances and loss
        thresholds [test days, fields], and GARCH estimates [fits, fields].
    """
    if type(window) is not int or not 100 <= window <= 2000:
        raise ValueError(f"window 需为 100 至 2000 的整数，实际 {window!r}")
    if type(refit_every) is not int or not 1 <= refit_every <= 252:
        raise ValueError(f"refit_every 需为 1 至 252 的整数，实际 {refit_every!r}")
    if not 0 < decay < 1 or not 0.5 < confidence < 1:
        raise ValueError(f"要求 0 < decay < 1、0.5 < confidence < 1，实际 {decay}、{confidence}")
    split = forecast_boundary(returns, oos_start, window)
    garch, fits = _garch_path(
        returns,
        split,
        window,
        refit_every,
    )
    squared = returns.pow(2)
    historical = squared.rolling(window).mean().shift(1).iloc[split:]
    # Seed with one full training window, then update with each newly observed return.
    ewma = [float(historical.iloc[0])]
    for innovation in squared.iloc[split:-1]:
        ewma.append(decay * ewma[-1] + (1 - decay) * innovation)
    forecasts = pd.DataFrame({
        "date": returns.index[split:],
        "as_of": returns.index[split - 1:-1],
        "actual": returns.iloc[split:].to_numpy(),
        "historical": historical.to_numpy(),
        "ewma": ewma,
        "garch": garch,
    })

    metrics = {
        "oos_days": len(forecasts),
        "window": window,
        "confidence": confidence,
        "refits": len(fits),
    }
    scores: list[dict] = []
    for model in ("historical", "ewma", "garch"):
        variance = forecasts[model]
        threshold, score = _score_variance(forecasts["actual"], variance, confidence)
        scores.append({"model": model, **score})
        metrics.update({f"{model}_{key}": value for key, value in score.items()})
        forecasts[f"{model}_var"] = threshold
    return {
        "metrics": pd.DataFrame([metrics]),
        "volatility_scores": pd.DataFrame(scores),
        "variance_forecasts": forecasts,
        "garch_fits": fits,
    }
