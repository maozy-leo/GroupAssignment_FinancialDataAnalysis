"""Diagnostics and one-session forecasts for dated log prices and log returns."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# Initialize statsmodels' optional dataframe adapters before the scheduler
# starts concurrent sklearn fits, which inspect partially loaded modules.
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, coint, kpss

from .features import trading_date


def _validate_series(values: pd.Series, minimum: int) -> None:
    """Reject unordered, degenerate or incomplete daily observations."""
    if not isinstance(values, pd.Series) or not isinstance(values.index, pd.DatetimeIndex):
        raise ValueError("序列必须是具有 DatetimeIndex 的 pandas.Series")
    dates = values.index
    if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("序列日期应非空且严格递增")
    if len(values) < minimum:
        raise ValueError(f"序列至少需要 {minimum} 条记录，实际 {len(values)} 条")
    if not np.isfinite(values.to_numpy(dtype=float)).all() or values.nunique() < 2:
        raise ValueError(f"{values.name} 序列须为有限、非常数的数值")


def forecast_boundary(
    values: pd.Series,
    oos_start: str,
    min_train: int,
) -> int:
    """Locate a chronological holdout without moving a requested split forward.

    Args:
        values: Finite observations [sessions] indexed by trading date.
        oos_start: Earliest testing date in YYYY-MM-DD format.
        min_train: Required count of observations before this date.

    Returns:
        Zero-based position of the first holdout observation.
    """
    _validate_series(values, min_train + 1)
    split = int(values.index.searchsorted(trading_date(oos_start, "oos_start")))
    if split < min_train or split == len(values):
        raise ValueError(
            f"oos_start={oos_start} 需要至少 {min_train} 个训练日和 1 个样本外日，"
            f"实际分别有 {split} 和 {len(values) - split} 个"
        )
    return split


def _stationarity(values: pd.Series) -> dict[str, float | int]:
    """Compare unit-root and level-stationarity tests with an intercept.

    Args:
        values: Ordered, nonconstant finite observations [sessions].

    Returns:
        ADF and KPSS statistics, p-values, and selected lags. At table
        boundaries KPSS reports only the limiting p-value.
    """
    unit_root = adfuller(values, result_object=True)
    with warnings.catch_warnings():
        # KPSS tabulates only [0.01, 0.10]. The adapter discloses this limit.
        warnings.simplefilter("ignore", InterpolationWarning)
        level = kpss(values, result_object=True)

    return {
        "adf_stat": unit_root.statistic,
        "adf_p": unit_root.pvalue,
        "adf_lags": unit_root.lags,
        "kpss_stat": level.statistic,
        "kpss_p": level.pvalue,
        "kpss_lags": level.lags,
    }


def diagnostics(
    log_prices: pd.Series,
    returns: pd.Series,
    lags: int,
) -> dict[str, float | int]:
    """Check stationarity, serial dependence and conditional heteroskedasticity.

    Args:
        log_prices: Log adjusted closes [sessions] with a date index.
        returns: Daily log returns [sessions], in decimals. The first return
            may be absent when the price snapshot contains no warmup mark.
        lags: Maximum lag for the Ljung-Box and ARCH LM tests, 1 to 60.

    Returns:
        Stationarity, autocorrelation and ARCH statistics and p-values.
    """
    if type(lags) is not int or not 1 <= lags <= 60:
        raise ValueError(f"lags 需为 1 至 60 的整数，实际 {lags!r}")
    minimum = max(60, 5 * lags)
    _validate_series(log_prices, minimum)
    _validate_series(returns, minimum)
    if len(log_prices) - len(returns) not in (0, 1) or not log_prices.index[-len(returns):].equals(
        returns.index
    ):
        raise ValueError("log_prices 和 returns 的交易日不一致")

    series = {"price": log_prices, "return": returns}
    scores = {
        f"{name}_{test}": value
        for name, values in series.items()
        for test, value in _stationarity(values).items()
    }
    centered = returns - returns.mean()
    if centered.pow(2).nunique() < 2:
        raise ValueError("中心化收益平方为常数，无法估计 ARCH 效应")
    ljung_box = acorr_ljungbox(centered, lags=[lags]).iloc[0]
    arch = het_arch(centered, nlags=lags, result_object=True)
    scores.update({
        "return_days": len(returns),
        "lags": lags,
        "ljung_box_stat": ljung_box.lb_stat,
        "ljung_box_p": ljung_box.lb_pvalue,
        "arch_lm_stat": arch.lm,
        "arch_lm_p": arch.lmpval,
    })
    if not all(np.isfinite(value) for value in scores.values()):
        raise ValueError("时序检验结果含非有限值，请检查样本变异或减少滞后阶数")
    return scores


def _forecast_scores(rows: pd.DataFrame, model: str) -> dict[str, float | int | None]:
    """Compare predicted log returns with a zero-change forecast.

    Args:
        rows: Holdout results [test dates, fields] with actual and predicted.
        model: Model label used to distinguish reported metrics.

    Returns:
        Matched-date RMSE, MAE and forecast R-squared. An identically zero
        holdout gives an undefined relative improvement.
    """
    actual = rows["actual"]
    errors = actual - rows["predicted"]
    mse = errors.pow(2).mean()
    zero_mse = actual.pow(2).mean()
    return {
        "oos_days": len(rows),
        "zero_rmse": float(np.sqrt(zero_mse)),
        "zero_mae": float(actual.abs().mean()),
        f"{model}_rmse": float(np.sqrt(mse)),
        f"{model}_mae": float(errors.abs().mean()),
        f"{model}_oos_r2": float(1 - mse / zero_mse) if zero_mse > 0 else None,
    }


def _ols(design: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Fit a full-rank regression on the supplied sample only.

    Args:
        design: Float64 inputs [train dates, terms], including an intercept.
        targets: Float64 observed outcomes [train dates].

    Returns:
        Float64 coefficients [terms] in design column order.
    """
    coefficients, _, rank, _ = np.linalg.lstsq(design, targets, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("回归设计矩阵不满秩，请核对序列或调整训练窗口")
    return coefficients


def rolling_ar(
    returns: pd.Series,
    oos_start: str,
    lags: int = 5,
    window: int = 504,
) -> dict[str, pd.DataFrame]:
    """Refit an intercept and AR coefficients each day on trailing returns.

    Args:
        returns: Daily decimal log returns [sessions] indexed by trading date.
        oos_start: First permitted forecast target in YYYY-MM-DD format.
        lags: Count of autoregressive terms, 1 to 30.
        window: Input returns per refit. The first lags provide context only.

    Returns:
        Summary [1, metrics] and predictions [test dates, fields]. All lagged
        inputs and training targets strictly precede their prediction date.
    """
    if type(lags) is not int or not 1 <= lags <= 30:
        raise ValueError(f"lags 需为 1 至 30 的整数，实际 {lags!r}")
    if type(window) is not int or not max(60, lags * 5) <= window <= 2000:
        raise ValueError(f"window 须在 {max(60, lags * 5)} 与 2000 之间，实际 {window!r}")
    split = forecast_boundary(returns, oos_start, window)
    # Row t contains only returns t-1 through t-p. The first p rows are excluded.
    design = pd.DataFrame({lag: returns.shift(lag) for lag in range(1, lags + 1)})
    design.insert(0, "constant", 1.0)
    inputs = design.to_numpy(dtype=float)  # [sessions, 1 + lags]
    targets = returns.to_numpy(dtype=float)  # [sessions]
    forecasts: list[float] = []
    for position in range(split, len(returns)):
        training = slice(position - window + lags, position)
        coefficients = _ols(inputs[training], targets[training])
        forecasts.append(float(inputs[position] @ coefficients))

    rows = pd.DataFrame({
        "date": returns.index[split:],
        "train_start": returns.index[split - window:-window],
        "train_end": returns.index[split - 1:-1],
        "actual": targets[split:],
        "predicted": forecasts,
    })
    scores = {**_forecast_scores(rows, "ar"), "lags": lags, "window": window}
    return {"metrics": pd.DataFrame([scores]), "ar_forecasts": rows}


def _error_correction(
    prices: pd.DataFrame,
    spread: pd.Series,
    split: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fit a lag-only error-correction regression and freeze it for testing.

    Args:
        prices: Log closes [sessions, 2] ordered as dependent then regressor.
        spread: Residuals [sessions] from the in-sample price regression.
        split: Index of first holdout date.

    Returns:
        Predictions [test dates, fields] and fitted coefficients.
    """
    changes = prices.diff()
    features = pd.DataFrame({
        "ecm_intercept": 1.0,
        "ecm_adjustment": spread.shift(1),
        "ecm_lag_y": changes.iloc[:, 0].shift(1),
        "ecm_lag_x": changes.iloc[:, 1].shift(1),
    })
    design = features.to_numpy(dtype=float)  # [sessions, four lagged ECM terms]
    targets = changes.iloc[:, 0].to_numpy(dtype=float)  # [sessions]
    coefficients = _ols(design[2:split], targets[2:split])
    forecasts = pd.DataFrame({
        "date": prices.index[split:],
        "as_of": prices.index[split - 1:-1],
        "actual": targets[split:],
        "predicted": design[split:] @ coefficients,
    })
    return forecasts, dict(zip(features.columns, coefficients.tolist()))


def cointegration(
    log_prices: pd.DataFrame,
    oos_start: str,
    dependent: str,
) -> dict[str, pd.DataFrame]:
    """Measure in-sample cointegration and audit the frozen relation out of sample.

    Args:
        log_prices: Log adjusted closes [sessions, 2] with named symbols.
        oos_start: First held-out date, YYYY-MM-DD. Fit on at least 100 days.
        dependent: Column to regress on a constant and the other log price.

    Returns:
        Metrics [1, fields], price residuals with training-scale z-scores
        [sessions, fields] and one-day ECM forecasts [test dates, fields].
    """
    if log_prices.shape[1] != 2 or not log_prices.columns.is_unique or dependent not in log_prices:
        raise ValueError("log_prices 应恰有两只股票，且 dependent 须为其中的一只")
    regressor = next(symbol for symbol in log_prices if symbol != dependent)
    y = log_prices[dependent]
    x = log_prices[regressor]
    split = forecast_boundary(y, oos_start, 100)
    _validate_series(x, split + 1)
    training_y, training_x = y.iloc[:split], x.iloc[:split]
    design = np.column_stack([np.ones(split), training_x])  # [train days, intercept and x]
    intercept, slope = _ols(design, training_y.to_numpy(dtype=float))
    spread = y - intercept - slope * x
    scale = spread.iloc[:split].std()
    # The Engle-Granger implementation treats near-collinearity as -infinity.
    tolerance = np.sqrt(100 * np.sqrt(np.finfo(float).eps))
    if scale <= tolerance * training_y.std() or scale < 1e-12:
        raise ValueError("训练期价格近乎完全共线或恒定，协整统计量不可靠")
    test = coint(training_y, training_x, autolag="aic")
    z_score = (spread - spread.iloc[:split].mean()) / scale
    held_out = z_score.iloc[split:]
    rows = pd.DataFrame({
        "date": log_prices.index,
        "spread": spread.to_numpy(),
        "z_score": z_score.to_numpy(),
        "is_oos": log_prices.index >= held_out.index[0],
    })

    forecasts, coefficients = _error_correction(log_prices[[dependent, regressor]], spread, split)
    scores = {
        "dependent": dependent,
        "regressor": regressor,
        "train_days": split,
        "train_correlation": training_y.corr(training_x),
        "eg_stat": test.coint_t,
        "eg_p": test.pvalue,
        "hedge_intercept": intercept,
        "hedge_beta": slope,
        "train_spread_sd": scale,
        "oos_mean_z": held_out.mean(),
        "oos_outside_2sd": held_out.abs().gt(2).mean(),
        **coefficients,
        **_forecast_scores(forecasts, "ecm"),
    }
    return {
        "metrics": pd.DataFrame([scores]),
        "spread": rows,
        "ecm_forecasts": forecasts,
    }
