"""D tools for stationarity diagnostics and genuinely out-of-sample volatility forecasts."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import norm
from statsmodels.tsa.stattools import acf, adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

from FinalProject.analytics.backtest import analysis_result, market_summary
from FinalProject.analytics.strategies import REFIT_BARS, validate_close
from FinalProject.contracts import ResearchError


@dataclass(frozen=True)
class GarchFit:
    """Zero-mean Gaussian GARCH parameters in daily log-return variance units."""

    omega: float
    alpha: float
    beta: float
    aic: float


def _conditional_variances(
    squared_returns: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """Reconstruct the GARCH variance at each observation.

    Args:
        squared_returns: float64 squared returns shaped [training bars].
        omega: Positive variance intercept.
        alpha: Innovation coefficient.
        beta: Autoregressive variance coefficient.

    Returns:
        Positive float64 conditional variances shaped [training bars]. The
        initial conditional variance uses the window's second sample moment.
    """
    initial = max(float(squared_returns.mean()), np.finfo(float).tiny)
    subsequent, _ = lfilter(
        [1.0],
        [1.0, -beta],
        omega + alpha * squared_returns[:-1],
        zi=[beta * initial],
    )
    return np.r_[initial, subsequent]


def fit_garch(log_returns: np.ndarray) -> GarchFit:
    """Estimate a stationary GARCH(1,1) using scaled Gaussian likelihood.

    Args:
        log_returns: Daily log returns as float64 fractions, shape [training bars].

    Returns:
        Fitted coefficients and Gaussian AIC in original log-return units.

    Raises:
        ResearchError: The window is too short, degenerate or the fit fails.
    """
    values = np.asarray(log_returns, dtype=float)
    if values.ndim != 1 or len(values) < 20 or not np.isfinite(values).all():
        raise ResearchError("INSUFFICIENT_DATA", "GARCH 需要至少二十个有限日收益率。")
    scale = float(np.sqrt(np.mean(np.square(values))))
    if scale < 1e-10 or np.std(values) < 1e-12:
        raise ResearchError("UNDEFINED_REQUIRED_METRIC", "收益率缺乏变化，无法估计 GARCH。")
    scaled_squares = np.square(values / scale)

    def objective(parameters: np.ndarray) -> float:
        persistence, shock_share, long_run = parameters
        variances = _conditional_variances(
            scaled_squares,
            long_run * (1 - persistence),
            persistence * shock_share,
            persistence * (1 - shock_share),
        )
        return float(0.5 * np.sum(np.log(variances) + scaled_squares / variances))

    # Persistence and shock share guarantee nonnegative coefficients and alpha+beta<1.
    solution = minimize(
        objective,
        [0.92, 0.12, 1.0],
        method="L-BFGS-B",
        bounds=[(0.001, 0.999), (0.0, 1.0), (0.01, 100.0)],
    )
    if not solution.success or not np.isfinite(solution.fun):
        # A derivative-free search handles nearly flat likelihoods at a bound.
        solution = minimize(
            objective,
            [0.9, 0.1, 1.0],
            method="Powell",
            bounds=[(0.001, 0.999), (0.0, 1.0), (0.01, 100.0)],
        )
    if not solution.success or not np.isfinite(solution.fun):
        raise ResearchError("TOOL_FAILED", "GARCH 极大似然拟合未收敛。")
    persistence, shock_share, long_run = solution.x
    nll = solution.fun + len(values) * (np.log(scale) + 0.5 * np.log(2 * np.pi))
    return GarchFit(
        omega=float(scale**2 * long_run * (1 - persistence)),
        alpha=float(persistence * shock_share),
        beta=float(persistence * (1 - shock_share)),
        aic=float(2 * nll + 6),
    )


def _project_variance(
    returns: np.ndarray,
    fit: GarchFit,
    horizon: int,
    skipped_bars: int,
) -> float:
    """Sum forecast innovation variances over a future holding interval.

    Args:
        returns: Historical log returns shaped [lookback bars] through the forecast origin.
        fit: Coefficients estimated no later than the origin.
        horizon: Number of forecast returns to accumulate.
        skipped_bars: Number of future bars prior to entering the position.

    Returns:
        Variance of the horizon log return under the zero-mean GARCH model.
    """
    squares = np.square(returns)
    historical = _conditional_variances(
        squares,
        fit.omega,
        fit.alpha,
        fit.beta,
    )
    next_variance = fit.omega + fit.alpha * squares[-1] + fit.beta * historical[-1]
    persistence = fit.alpha + fit.beta
    long_run = fit.omega / (1.0 - persistence)
    offsets = np.arange(skipped_bars, skipped_bars + horizon)
    projected = long_run + np.power(persistence, offsets) * (next_variance - long_run)
    return float(projected.sum())


def _variance_paths(
    close: pd.Series,
    signal_dates: pd.DatetimeIndex,
    horizon: int,
    lookback: int,
    skipped_bars: int,
) -> pd.DataFrame:
    validate_close(close)
    if lookback < 20 or horizon < 1:
        raise ResearchError("INVALID_REQUEST", "波动率估计需要至少二十根训练行情及正预测期。")
    returns = np.log(close).diff().to_numpy(dtype=float)
    dates = close.index.intersection(signal_dates).sort_values()
    last_fit = -REFIT_BARS
    fit = None
    rows: list[dict] = []
    for date in dates:
        pos = close.index.get_loc(date)
        if pos < lookback:
            continue
        sample = returns[pos - lookback + 1 : pos + 1]
        if fit is None or pos - last_fit >= REFIT_BARS:
            fit = fit_garch(sample)
            last_fit = pos
        garch_variance = _project_variance(
            sample,
            fit,
            horizon,
            skipped_bars,
        )
        rows.append(
            {
                "as_of": date,
                "garch": garch_variance,
                "rolling": float(np.mean(np.square(sample)) * horizon),
                "fit_as_of": close.index[last_fit],
                "aic": fit.aic,
                "omega": fit.omega,
                "alpha": fit.alpha,
                "beta": fit.beta,
            }
        )
    columns = ["as_of", "garch", "rolling", "fit_as_of", "aic", "omega", "alpha", "beta"]
    return pd.DataFrame(rows, columns=columns).set_index("as_of")


def garch_risk_forecasts(
    close: pd.Series,
    signal_dates: pd.DatetimeIndex,
    horizon: int = 5,
    lookback: int = 120,
) -> pd.Series:
    """Predict annualized equity volatility for a holding period after next-close entry.

    Args:
        close: Daily equity closes indexed by trading date.
        signal_dates: Signal dates selected by the allocation strategy.
        horizon: Number of returns held after the next close.
        lookback: Number of historical returns used to estimate variance.

    Returns:
        Annualized conditional volatility indexed by eligible signal date.
    """
    paths = _variance_paths(
        close,
        signal_dates,
        horizon,
        lookback,
        skipped_bars=1,
    )
    return np.sqrt(252 * paths["garch"] / horizon).rename("annualized_volatility")


def diagnose_series(close: pd.Series) -> tuple[dict[str, float], pd.DataFrame]:
    """Test level/return stationarity and measure serial dependence.

    Args:
        close: Positive closing prices indexed by evaluation dates.

    Returns:
        ADF/KPSS p-values and a table of autocorrelations for returns and squares.
    """
    validate_close(close)
    log_prices = np.log(close)
    returns = log_prices.diff().dropna()
    if len(returns) < 24 or returns.std() < 1e-12:
        raise ResearchError("INSUFFICIENT_DATA", "序列诊断需要至少二十四个有波动的日收益。")
    metrics = {}
    with warnings.catch_warnings():
        # KPSS reports tabulated p-value bounds when the statistic is outside its table.
        warnings.simplefilter("ignore", InterpolationWarning)
        for name, series in [("log_price", log_prices), ("return", returns)]:
            metrics[f"{name}_adf_p"] = float(
                adfuller(series, autolag="AIC", result_object=True).pvalue
            )
            metrics[f"{name}_kpss_p"] = float(kpss(series, nlags="auto", result_object=True).pvalue)
    lags = min(20, len(returns) // 3)
    correlations = pd.DataFrame(
        {
            "lag": np.arange(lags + 1),
            "return_acf": acf(returns, nlags=lags),
            "squared_return_acf": acf(returns**2, nlags=lags),
        }
    )
    return metrics, correlations


def evaluate_forecast(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Score each interval model on the same realized target dates.

    Args:
        forecasts: Long table with model, date, lower/upper and observed actual return.

    Returns:
        Coverage, average width, RMSE and number of breaches by model.
    """
    observed = forecasts.dropna(subset=["actual"]).copy()
    if observed.empty:
        raise ResearchError("INSUFFICIENT_DATA", "当前区间没有可评分的已实现预测。")
    observed["inside"] = observed["actual"].between(observed["lower"], observed["upper"])
    observed["width"] = observed["upper"] - observed["lower"]
    observed["squared_error"] = (observed["actual"] - observed["point_forecast"]) ** 2
    grouped = observed.groupby("model")
    scores = grouped.agg(
        coverage=("inside", "mean"),
        mean_width=("width", "mean"),
        observations=("inside", "size"),
        hits=("inside", "sum"),
        mse=("squared_error", "mean"),
    )
    scores["breaches"] = scores["observations"] - scores.pop("hits")
    scores["rmse"] = np.sqrt(scores.pop("mse"))
    return scores.reset_index()


def forecast_series(
    close: pd.Series,
    signal_dates: pd.DatetimeIndex,
    horizon: int,
    lookback: int,
    level: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Issue Gaussian GARCH and rolling forecasts at each supplied close.

    Args:
        close: Positive instrument prices indexed by trading date.
        signal_dates: Historical origins, using observations through the origin.
        horizon: Future holding length in trading bars starting at the origin close.
        lookback: Number of past log returns used to estimate each variance.
        level: Central predictive interval probability, strictly between zero and one.

    Returns:
        Long forecast table with realized outcomes when observable, and GARCH parameters.
    """
    if not 0 < level < 1:
        raise ResearchError("INVALID_REQUEST", "区间置信水平须在 0 和 1 之间。")
    paths = _variance_paths(
        close,
        signal_dates,
        horizon,
        lookback,
        skipped_bars=0,
    )
    targets = close.index.to_series().shift(-horizon)
    actual = close.shift(-horizon).div(close).sub(1)
    quantile = float(norm.ppf((1 + level) / 2))
    models = []
    for name in ("garch", "rolling"):
        sigma = np.sqrt(paths[name])
        models.append(
            pd.DataFrame(
                {
                    "as_of": paths.index,
                    "date": targets.reindex(paths.index),
                    "model": name,
                    "instrument_id": close.name,
                    "horizon_bars": horizon,
                    "point_forecast": 0.0,
                    "actual": actual.reindex(paths.index),
                    "lower": np.expm1(-quantile * sigma),
                    "upper": np.expm1(quantile * sigma),
                    "level": level,
                    "annualized_volatility": sigma * np.sqrt(252 / horizon),
                }
            ).reset_index(drop=True)
        )
    forecasts = pd.concat(models, ignore_index=True)
    return forecasts, paths


def run_volatility(
    prices: pd.DataFrame,
    benchmark: pd.Series | None,
    request: dict,
) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    """Run historical interval evaluation and issue a forecast at the latest close.

    Args:
        prices: Positive daily close table shaped [bars, instruments] including prehistory.
        benchmark: Optional market series from the shared research interface.
        request: Validated D request, containing interval, horizon and level.

    Returns:
        Course analysis results, diagnostics, historical intervals, forecast and scores.
    """
    symbol = request["instruments"][0]
    close = prices[symbol].loc[: request["end"]]
    validate_close(close)
    request = {**request, "end": close.index[-1].date().isoformat()}
    params = request["parameters"]
    lookback = params["lookback_bars"]
    horizon = params["forecast_horizon"]
    level = params["interval_level"]
    start = close.index.searchsorted(pd.Timestamp(request["start"]))
    if start - horizon < lookback:
        raise ResearchError("INSUFFICIENT_DATA", "样本外预测首日缺少足够的训练行情。")
    diagnostic_metrics, correlations = diagnose_series(close.iloc[start:])
    origins = close.index[start - horizon :]
    forecasts, paths = forecast_series(
        close,
        origins,
        horizon=horizon,
        lookback=lookback,
        level=level,
    )
    scored = forecasts.dropna(subset=["actual"])
    latest = forecasts[forecasts["as_of"] == close.index[-1]].copy()
    scores = evaluate_forecast(scored)
    garch = scores.set_index("model").loc["garch"]
    rolling = scores.set_index("model").loc["rolling"]
    results = [
        market_summary(close, request),
        analysis_result(
            "diagnose_series",
            request,
            diagnostic_metrics,
            "对对数价格与对数收益分别进行 ADF、KPSS 检验，同时检查收益与平方收益的自相关。",
            ["KPSS 的极端 p 值为统计表边界，诊断结果依赖样本区间。"],
        ),
        analysis_result(
            "forecast_series",
            request,
            {
                "garch_aic": float(paths["aic"].iloc[-1]),
                "garch_volatility_annual": float(latest.iloc[0]["annualized_volatility"]),
                "forecast_lower": float(latest.iloc[0]["lower"]),
                "forecast_upper": float(latest.iloc[0]["upper"]),
            },
            "用零均值高斯 GARCH 和滚动二阶矩预测对数收益波动，将区间转换为简单收益率。",
            ["高斯创新假设可能低估极端尾部，预测区间随模型和窗口改变。"],
        ),
        analysis_result(
            "evaluate_forecast",
            request,
            {
                "garch_coverage": float(garch["coverage"]),
                "garch_mean_width": float(garch["mean_width"]),
                "rolling_coverage": float(rolling["coverage"]),
                "rolling_mean_width": float(rolling["mean_width"]),
                "observations": int(garch["observations"]),
            },
            "按相同目标日期同时比较覆盖率和平均宽度，越界日期可由预测明细复算。",
            ["多日预测目标可能重叠，覆盖率观测之间可能相关。"],
        ),
    ]
    return results, {
        "forecasts": scored.reset_index(drop=True),
        "latest_forecast": latest.reset_index(drop=True),
        "acf": correlations,
        "coverage": scores,
        "garch_parameters": paths.reset_index(),
    }


def forecast_rate_levels(
    yields: pd.Series,
    signal_dates: pd.DatetimeIndex,
    horizon: int,
    lookback: int,
    level: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast yield levels using conditional ARIMA(1,1,0) and a driftless random walk.

    Args:
        yields: Decimal yields indexed by strictly increasing observation dates.
        signal_dates: Dates after whose observations the forecasts are issued.
        horizon: Number of future yield observations (1 to 20).
        lookback: Training window in yield changes (20 to 1000).
        level: Central Gaussian interval probability, strictly between zero and one.

    Returns:
        A long table of yield-level forecasts, and per-origin fitted AR parameters
        and conditional AICs from the same training observations for both models.
        Unobserved future yields have missing realized values and target dates.
    """
    if not isinstance(yields.index, pd.DatetimeIndex) or not yields.index.is_monotonic_increasing:
        raise ResearchError("INVALID_REQUEST", "收益率序列须按观察日期升序。")
    if not yields.index.is_unique or not np.isfinite(yields).all():
        raise ResearchError("INVALID_REQUEST", "收益率需要唯一日期和有限的小数观测。")
    if not 20 <= lookback <= 1000 or not 1 <= horizon <= 20 or not 0 < level < 1:
        raise ResearchError(
            "INVALID_REQUEST", "利率预测需 20–1000 期训练、1–20 期预测和有效区间水平。"
        )
    origins = yields.index.intersection(signal_dates).sort_values()
    if len(origins) > 5000:
        raise ResearchError("INVALID_REQUEST", "单次利率预测最多支持五千个历史预测起点。")

    values = yields.to_numpy(dtype=float)
    changes = np.diff(values)
    quantile = float(norm.ppf((1 + level) / 2))
    rows: list[dict] = []
    parameters: list[dict] = []
    for origin in origins:
        pos = yields.index.get_loc(origin)
        if pos < lookback:
            continue
        sample = changes[pos - lookback : pos]
        lagged, current = sample[:-1], sample[1:]
        centered = lagged - lagged.mean()
        denominator = float(centered @ centered)
        phi = float(centered @ (current - current.mean()) / denominator) if denominator > 0 else 0.0
        # Constrained conditional least squares keeps the differenced process stationary.
        phi = float(np.clip(phi, -0.999, 0.999))
        intercept = float(current.mean() - phi * lagged.mean())
        innovation_variance = float(np.mean((current - intercept - phi * lagged) ** 2))
        rw_variance = float(np.mean(current**2))
        increments = []
        last_change = float(sample[-1])
        for _ in range(horizon):
            last_change = intercept + phi * last_change
            increments.append(last_change)
        # Each future innovation enters the level through cumulative AR impulse responses.
        responses = np.cumsum(np.power(phi, np.arange(horizon)))
        ar_variance = innovation_variance * float(responses @ responses)
        forecasts = [
            ("arima_1_1_0", float(values[pos] + sum(increments)), ar_variance),
            ("random_walk", float(values[pos]), horizon * rw_variance),
        ]
        target_pos = pos + horizon
        for name, point, variance in forecasts:
            half_width = quantile * np.sqrt(variance)
            rows.append(
                {
                    "model": name,
                    "instrument_id": yields.name,
                    "as_of": origin,
                    "date": yields.index[target_pos] if target_pos < len(values) else pd.NaT,
                    "horizon_bars": horizon,
                    "point_forecast": point,
                    "lower": point - half_width,
                    "upper": point + half_width,
                    "level": level,
                    "actual": values[target_pos] if target_pos < len(values) else np.nan,
                    "unit": "decimal_yield",
                }
            )
        fitted = {
            "as_of": origin,
            "training_start": yields.index[pos - lookback],
            "intercept": intercept,
            "ar_coefficient": phi,
            "innovation_variance": innovation_variance,
            "random_walk_variance": rw_variance,
        }
        for name, variance, count in [
            ("arima_aic", innovation_variance, 3),
            ("random_walk_aic", rw_variance, 1),
        ]:
            if variance > 0:
                fitted[name] = len(current) * (np.log(2 * np.pi * variance) + 1) + 2 * count
        parameters.append(fitted)
    if not rows:
        raise ResearchError("INSUFFICIENT_DATA", "历史利率未覆盖预热与预测区间。")
    return pd.DataFrame(rows), pd.DataFrame(parameters)
