"""Time-series diagnostics, forecasts and cointegration for frozen quote slices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import Field

from financial_core import data, time_series, volatility
from financial_core.features import trading_date
from financial_core.visualization import plot_series

from .datasets import Day, Selection, Symbol, select
from .registry import Experiment, RESEARCH_REGISTRY, require_samples


class Diagnosis(Selection):
    """Stationarity tests and serial dependence on one or two securities."""

    oos_start: Day | None = Field(default=None, description="可选，指定后仅诊断此前的训练期")
    lags: int = Field(
        default=10,
        ge=1,
        le=60,
        description="Ljung-Box 与 ARCH LM 的滞后阶数",
    )


class Holdout(Selection):
    """Require a chronological train/test split for all prediction tools."""

    oos_start: Day = Field(description="首个允许评分的样本外日期 YYYY-MM-DD")


class Autoregression(Holdout):
    """Refit AR(p) on a fixed number of trailing daily log returns."""

    lags: int = Field(
        default=5,
        ge=1,
        le=30,
        description="自回归阶数",
    )
    window: int = Field(
        default=504,
        ge=60,
        le=2000,
        description="每次拟合用的收益日数，含滞后",
    )


class VarianceComparison(Holdout):
    """Shared history and risk threshold for the three variance models."""

    window: int = Field(
        default=504,
        ge=100,
        le=2000,
        description="滚动估计收益日数",
    )
    refit_every: int = Field(
        default=21,
        ge=1,
        le=252,
        description="GARCH 重估间隔，交易日",
    )
    decay: float = Field(
        default=0.94,
        gt=0,
        lt=1,
        description="EWMA 对前期方差的权重",
    )
    confidence: float = Field(
        default=0.95,
        gt=0.5,
        lt=1,
        description="单日 VaR 置信水平",
    )


class PricePair(Holdout):
    """Select which of the two authorized securities is the dependent variable."""

    dependent: Symbol = Field(description="两只股票中作为协整回归因变量的一只")


@dataclass(frozen=True)
class _History:
    """Log prices and changes [sessions, assets], and the pre-holdout end."""

    log_prices: pd.DataFrame
    returns: pd.DataFrame
    train_end: pd.Timestamp


def _history(params: Diagnosis | Holdout, call: Experiment) -> _History:
    """Use warmup quotes only to establish the first eligible log change.

    Args:
        params: Selection parameters and optional holdout date.
        call: Scoped storage and target for date provenance.

    Returns:
        Log prices and changes [observed sessions, selected symbols] with
        original trading dates and the last session before the holdout.
    """
    sample = select(params, call)
    panel = data.market_panel(sample.prices)
    count = panel.close.shape[1]
    if isinstance(params, PricePair) and count != 2:
        raise ValueError(f"协整检验需要恰好两只股票，实际 {count} 只")
    if isinstance(params, Diagnosis) and count > 2:
        raise ValueError(f"时序诊断每次最多两只股票，实际 {count} 只")
    if isinstance(params, (Autoregression, VarianceComparison)) and count != 1:
        raise ValueError(f"滚动预测每次仅接受一只股票，实际 {count} 只")

    logs = np.log(panel.close)
    prices = logs.loc[sample.start:sample.end]
    returns = logs.diff().loc[sample.start:sample.end]
    if params.oos_start:
        cutoff = trading_date(params.oos_start, "oos_start")
        before = prices.index < cutoff
        require_samples(int(before.sum()), 1, "训练期价格日")
        require_samples(int((~before).sum()), 1, "样本外交易日")
        call.provenance.update({
            "oos_start": prices.index[~before][0].date().isoformat(),
            "oos_end": prices.index[-1].date().isoformat(),
        })
        train_end = prices.index[before][-1]
        if isinstance(params, Diagnosis):
            prices = prices.loc[:train_end]
            returns = returns.loc[:train_end]
    else:
        train_end = prices.index[-1]
    if prices.isna().any().any():
        raise ValueError("研究区间内存在缺失报价，请选择完整的共同交易区间")
    if returns.iloc[0].isna().any():
        returns = returns.iloc[1:]
        if not isinstance(params, PricePair):
            call.warnings.append("缺少完整前收盘价，收益序列从第二个交易日开始。")
    if not panel.tradable.loc[prices.index].all().all():
        call.warnings.append("停牌沿用前收盘价，复牌时确认价格变化，可能影响序列相关性。")
    call.provenance.update({
        "train_start": prices.index[0].date().isoformat(),
        "train_end": train_end.date().isoformat(),
        "symbols": list(prices.columns),
    })
    return _History(prices, returns, train_end)


@RESEARCH_REGISTRY.register(
    "time_series",
    ("metrics", "diagnostics"),
    capabilities=("stationarity", "adf", "kpss", "ljung_box", "arch_lm"),
)
def diagnose_time_series(params: Diagnosis, call: Experiment) -> str:
    """对一或两只股票检验对数价格及收益平稳性、收益自相关和 ARCH 效应。

    Args:
        params: One or two symbols, lag order and optional cutoff.
        call: Destination for per-series diagnostics and aggregate counts.

    Returns:
        Scope and date boundary of the tests.
    """
    history = _history(params, call)
    prices = history.log_prices
    returns = history.returns
    require_samples(len(returns), max(60, 5 * params.lags), "诊断收益日")
    scores = {"n_symbols": len(prices.columns), "train_days": len(prices)}
    rows: list[dict] = []
    for symbol in prices:
        results = time_series.diagnostics(prices[symbol], returns[symbol], params.lags)
        rows.append({"symbol": symbol, **results})
        scores.update({
            f"{symbol}_{key}": value
            for key, value in results.items()
            if key.endswith("_p")
        })
    call.collect({"metrics": pd.DataFrame([scores]), "diagnostics": pd.DataFrame(rows)})
    call.provenance["methodology"] = (
        "ADF 用 AIC 自动选阶，KPSS 自动选带宽。lags 只用于 Ljung–Box 和 ARCH LM。"
        "当 ADF 未拒绝单位根且 KPSS 拒绝水平平稳时，两个检验均与非平稳相容。"
    )
    call.warnings.append(
        "ADF 原假设为单位根，KPSS 原假设为水平平稳。KPSS 的 0.01 和 0.10 分别为"
        "查表下限和上限。多项检验未做多重校正。"
    )
    return f"已诊断 {len(rows)} 只股票截至 {history.train_end.date()} 的时间序列"


@RESEARCH_REGISTRY.register(
    "time_series",
    ("metrics", "ar_forecasts", "ar_plot"),
    capabilities=("autoregression", "walk_forward", "return_prediction"),
)
def forecast_ar(params: Autoregression, call: Experiment) -> str:
    """用单股滚动 AR(p) 预测下一交易日对数收益，对照零收益预测。

    Args:
        params: Forecast boundary, lag order and trailing window.
        call: Destination for dated forecasts, comparison and plot.

    Returns:
        Forecast target, model order and benchmark.
    """
    history = _history(params, call)
    returns = history.returns.iloc[:, 0]
    require_samples(len(returns.loc[:history.train_end]), params.window, "初始训练收益日")
    tables = time_series.rolling_ar(
        returns,
        params.oos_start,
        params.lags,
        params.window,
    )
    call.collect(tables)
    rows = tables["ar_forecasts"]
    error = rows["actual"] - rows["predicted"]
    tracking = pd.DataFrame({
        "date": rows["date"],
        "rolling_ar": np.sqrt(error.pow(2).expanding().mean()),
        "zero": np.sqrt(rows["actual"].pow(2).expanding().mean()),
    })
    call.images["ar_plot"] = plot_series(
        tracking,
        ["rolling_ar", "zero"],
        f"{returns.name}  |  Cumulative one-step RMSE, log returns",
    )
    call.warnings.append("每日仅以此前已知收益重估，样本外 R² 相对零收益预测，可为负。")
    return f"已比较 {returns.name} 滚动 AR({params.lags}) 与零收益预测"


@RESEARCH_REGISTRY.register(
    "time_series",
    ("metrics", "variance_forecasts", "volatility_scores", "garch_fits", "volatility_plot"),
    capabilities=("garch", "ewma", "qlike", "var_backtest"),
)
def forecast_volatility(params: VarianceComparison, call: Experiment) -> str:
    """比较单股波动率预测，用 QLIKE 和单日 VaR 覆盖评价 GARCH(1,1)、EWMA 与滚动历史方差。

    Args:
        params: Estimation window, refit frequency, EWMA decay and VaR confidence.
        call: Destination for fit history, dated forecasts and risk tests.

    Returns:
        Summary of the three variance models and the shared loss threshold.
    """
    history = _history(params, call)
    returns = history.returns.iloc[:, 0]
    require_samples(len(returns.loc[:history.train_end]), params.window, "初始训练收益日")
    tables = volatility.compare_variances(
        returns,
        params.oos_start,
        params.window,
        params.refit_every,
        params.decay,
        params.confidence,
    )
    call.collect(tables)
    models = ["historical", "ewma", "garch"]
    rows = tables["variance_forecasts"]
    tracking = np.sqrt(rows[models]).assign(date=rows["date"])
    call.images["volatility_plot"] = plot_series(
        tracking,
        models,
        f"{returns.name}  |  One-day log-return volatility, decimal units",
    )
    call.warnings.append(
        "假设日对数收益条件均值为零。QLIKE 用日收益平方代理真实方差，越低越好。"
        "VaR 以正数表示高斯损失阈值，Kupiec 仅检验无条件覆盖，未检验超损独立性。"
    )
    if len(rows) * (1 - params.confidence) < 5:
        call.warnings.append("预期超损次数不足 5，Kupiec 渐近检验可能失真。")
    return f"已比较 {returns.name} 三种波动率预测及 {params.confidence:.1%} VaR 覆盖"


@RESEARCH_REGISTRY.register(
    "time_series",
    ("metrics", "spread", "ecm_forecasts", "spread_plot"),
    capabilities=("cointegration", "engle_granger", "error_correction"),
)
def test_cointegration(params: PricePair, call: Experiment) -> str:
    """用两只股票的对数价格做 Engle-Granger 协整检验及样本外价差和误差修正检验。

    Args:
        params: Two securities, one dependent symbol and chronological holdout.
        call: Destination for frozen-regression diagnostics and residuals.

    Returns:
        Regression direction and held-out evidence.
    """
    history = _history(params, call)
    require_samples(len(history.log_prices.loc[:history.train_end]), 100, "协整训练日")
    tables = time_series.cointegration(history.log_prices, params.oos_start, params.dependent)
    call.collect(tables)
    spread = tables["spread"]
    chart = spread.loc[spread["is_oos"]].assign(upper=2.0, lower=-2.0)
    pair = f"{params.dependent} ~ {call.metrics['regressor']}"
    call.images["spread_plot"] = plot_series(
        chart,
        ["z_score", "upper", "lower"],
        f"{pair}  |  Held-out spread in training standard deviations",
    )
    call.warnings.append(
        "EG 原假设为无协整，要求两条价格序列均为一阶单整。方向和样本期影响检验，"
        "价差用训练期均值和标准差固定标定。误差修正模型未使用当日解释变量。"
    )
    if call.metrics["eg_p"] >= 0.05:
        call.warnings.append("在 5% 水平不能拒绝无协整，误差修正与价差结果仅作探索性诊断。")
    return f"已检验 {pair} 的训练期协整关系并核对样本外价差及预测误差"
