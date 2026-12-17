"""Local review of model predictions, decision dates and allocation constraints."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from financial_core.data import market_panel
from financial_core.performance import TRADING_DAYS
from research_tools.contracts import Tables
from workspace.artifacts import ArtifactContext

from .design import Scope
from .market_plans import TIME_SERIES, TREE_MODELS
from .validation import _match, _quote_sample, _require, check_prediction, prediction_boundaries


def _check_classifiers(result: dict, prices: pd.DataFrame, tables: Tables) -> str:
    """Reconstruct forward labels, training cutoffs, paired scores and calibration gaps.

    Args:
        result: Published direction-study measurements and inputs.
        prices: Single-stock frozen quotes [sessions, fields].
        tables: Prediction rows [models × signals, fields] and fold summaries.

    Returns:
        Verification note for the independent reviewer.
    """
    source, metrics = result["provenance"], result["metrics"]
    scope = Scope(
        start=source["evaluation_start"],
        end=source["evaluation_end"],
        horizon=source["parameters"]["horizon"],
    )
    rows = tables["tree_predictions"]
    scores = tables["tree_scores"].set_index("model")
    folds = tables["tree_folds"]
    keys = ["fold", "date", "label_date", "y_true", "baseline_proba"]
    common = rows[keys].drop_duplicates()
    _require(common.date.is_unique and len(common) == metrics["n_samples"], "模型测试日不一致")
    _require(set(scores.index) == set(rows.model), "模型评分缺失")
    if "calibration_bins" in tables:
        _require(
            (folds.fit_label_end < folds.calibration_start).all()
            and (folds.calibration_label_end < folds.test_start_date).all(),
            "拟合、校准与测试标签未隔离",
        )
    for name, block in rows.groupby("model"):
        selected = folds.loc[folds.model.eq(name)]
        inputs = {
            "metrics": scores.loc[[name]].assign(n_samples=metrics["n_samples"]),
            "folds": selected,
            "predictions": block,
        }
        check_prediction(scope, prices, inputs)
        source["fold_boundaries"] = prediction_boundaries(scope, prices, selected)
        _match(metrics["n_folds"], len(selected), "测试折数")
        for key, field in ((name, "proba_up"), ("baseline", "baseline_proba")):
            residuals = block[field] - block.y_true
            _match(metrics[f"{key}_brier"], residuals.pow(2).mean(), "概率均方误差")
        if "calibration_bins" in tables:
            bins = (block.proba_up * 10).astype(int).clip(upper=9)
            deviations = (block.proba_up - block.y_true).groupby(bins).sum().abs()
            _match(metrics[f"{name}_ece"], deviations.sum() / len(block), "分箱校准误差")
        if result["tool"] == "tree_feature_ablation":
            errors = (rows.proba_up - rows.y_true).pow(2)
            losses = errors.groupby([rows.fold, rows.model]).mean().unstack()
            gap = metrics[f"{name}_brier"] - metrics["full_brier"]
            _match(metrics[f"{name}_delta_brier"], gap, "消融 Brier 差")
            _match(metrics[f"{name}_worse_folds"], losses[name].gt(losses.full).sum(), "变差折数")
        for key in ("accuracy", "auc", "fold_mean_auc"):
            score = scores.at[name, key]
            published = metrics[f"{name}_{key}"]
            if pd.isna(score):
                _require(published is None, f"{name} 的 {key} 应未定义")
            else:
                _match(published, score, f"{name} 的 {key}")
    return f"核验 {len(scores)} 组分类器的逐折标签边界及同一批 {len(common)} 条预测的分类与概率误差"


def _check_variance(rows: pd.DataFrame, fits: pd.DataFrame, result: dict) -> str:
    """Independently score one-day variance and Gaussian loss thresholds.

    Args:
        rows: Dated variances and realized log changes [test days, fields].
        fits: GARCH refit boundaries [refits, fields].
        result: Parameters and published coverage and loss measures.

    Returns:
        Note describing the checks completed.
    """
    metrics = result["metrics"]
    params = result["provenance"]["parameters"]
    expected = rows.date.iloc[::params["refit_every"]]
    _require(fits.first_forecast.tolist() == expected.tolist(), "GARCH 重估日期有误")
    _require((fits.train_end < fits.first_forecast).all(), "GARCH 训练越过预测日")
    quantile = NormalDist().inv_cdf(params["confidence"])
    for name in ("garch", "ewma", "historical"):
        estimates = rows[name]
        _require(estimates.gt(0).all(), f"{name} 方差非正")
        thresholds = quantile * np.sqrt(estimates)
        _match(rows[f"{name}_var"], thresholds, "VaR 阈值")
        _match(metrics[f"{name}_breach_rate"], (-rows.actual > thresholds).mean(), "超损率")
        loss = rows.actual.pow(2) / estimates + np.log(estimates)
        _match(metrics[f"{name}_qlike"], loss.mean(), "QLIKE")
    return f"核验 {len(fits)} 次 GARCH 估计边界，复算 {len(rows)} 日三组 QLIKE、VaR 和超损率"


def _check_series(result: dict, close: pd.DataFrame, tables: Tables) -> str:
    """Verify training-only diagnostics and one-session outcomes against the calendar.

    Args:
        result: Completed registered time-series experiment.
        close: Adjusted close marks [evaluation days, assets].
        tables: Dated diagnostics or forecasts [sessions, fields].

    Returns:
        Summary of holdout timing and loss checks.
    """
    tool, metrics = result["tool"], result["metrics"]
    source = result["provenance"]
    params = source["parameters"]
    cutoff = params.get("oos_start")
    dates = close.index
    split = dates.searchsorted(pd.Timestamp(cutoff)) if cutoff else len(dates)
    _require(dates[split - 1] == pd.Timestamp(source["train_end"]), "估计期截止日不符")
    if tool == "diagnose_time_series":
        tests = tables["diagnostics"].set_index("symbol")
        _match(metrics["train_days"], split, "诊断天数")
        _require(set(tests.index) == set(close), "时序诊断标的不符")
        for name in tests.filter(regex="_p$"):
            _require(tests[name].between(0, 1).all(), "诊断 p 值越界")
            for symbol, value in tests[name].items():
                _match(metrics[f"{symbol}_{name}"], value, "诊断 p 值")
        return f"核验 {len(tests)} 只证券的诊断样本边界和检验概率"

    key = {
        "forecast_ar": "ar_forecasts",
        "forecast_volatility": "variance_forecasts",
        "test_cointegration": "ecm_forecasts",
    }[tool]
    rows = tables[key]
    symbol = params.get("dependent", close.columns[0])
    previous = "train_end" if tool == "forecast_ar" else "as_of"
    _require(rows.date.tolist() == dates[split:].tolist(), "样本外预测日不完整")
    _require(rows[previous].tolist() == dates[split - 1:-1].tolist(), "预测信息并非截至前一日")
    _match(metrics["oos_days"], len(rows), "样本外天数")
    _match(rows.actual, np.log(close[symbol]).diff().iloc[split:], "样本外对数收益")
    if tool == "forecast_volatility":
        return _check_variance(rows, tables["garch_fits"], result)

    model = "ar" if tool == "forecast_ar" else "ecm"
    if model == "ecm":
        spread = tables["spread"]
        x = np.log(close[metrics["regressor"]])
        residual = np.log(close[symbol]) - metrics["hedge_intercept"] - metrics["hedge_beta"] * x
        train = residual.iloc[:split]
        standardized = (residual - train.mean()) / train.std()
        _match(spread.z_score, standardized, "以训练期标定的价差")
        _match(metrics["oos_outside_2sd"], standardized.iloc[split:].abs().gt(2).mean(), "越界率")
    error = rows.actual - rows.predicted
    _match(metrics[f"{model}_rmse"], np.sqrt(error.pow(2).mean()), "模型 RMSE")
    _match(metrics["zero_rmse"], np.sqrt(rows.actual.pow(2).mean()), "零收益 RMSE")
    return f"核验 {len(rows)} 条逐日预测的可用信息日期、对数收益及两组 RMSE"


def _check_bounds(weights: pd.DataFrame, params: dict) -> None:
    """Check every optimized weight vector independently of the optimizer.

    Args:
        weights: Pivoted allocations [points or trades, assets].
        params: User-specified individual and overlapping basket caps.

    Returns:
        None. Any uncovered or infeasible position blocks the report.
    """
    tolerance = 1e-8
    lower, upper = params["min_weight"], params["max_weight"]
    _require(
        weights.ge(lower - tolerance).all().all() and weights.le(upper + tolerance).all().all(),
        "单股权重越界或缺失",
    )
    _require(weights.sum(axis=1).sub(1).abs().le(tolerance).all(), "未满仓")
    for basket in params["group_caps"]:
        total = weights[basket["symbols"]].sum(axis=1)
        _require(total.le(basket["cap"] + tolerance).all(), "超出股票组权重上限")


def _check_rolling(result: dict, returns: pd.DataFrame, tables: Tables) -> str:
    """Reconcile rolling trade dates, bounds, proportional charges and net wealth.

    Args:
        result: Published policy and comparison metrics.
        returns: Daily simple returns [sessions, assets], including training.
        tables: Holdings [trades × assets, fields] and daily accounts.

    Returns:
        Verification note including the actual number of rebalances.
    """
    params = result["provenance"]["parameters"]
    history = tables["weights"]
    calendar = returns.index
    start = calendar.searchsorted(pd.Timestamp(params["oos_start"]))
    index = np.arange(start, len(calendar), params["rebalance_days"])
    _match(result["metrics"]["n_rebalances"], len(index), "调仓次数")
    equity = tables["comparison_equity"].set_index("date")
    _require(equity.index.equals(calendar[start:]), "净值日期与样本外交易日不符")
    rate = params["cost_bps"] / 10000
    for variant in ("equal_weight", "mean_variance", "min_variance"):
        path = history.loc[history.variant.eq(variant)]
        weights = path.pivot(index="first_return", columns="symbol", values="weight")
        _require(weights.index.equals(calendar[index]), "调仓间隔有误")
        _require(set(weights) == set(returns), "调仓标的缺失")
        if variant == "equal_weight":
            _match(weights, np.full(weights.shape, 1 / len(weights.columns)), "等权对照")
        else:
            _check_bounds(weights, params)
        for field, lag in (("train_start", params["lookback"] + 1), ("train_end", 2), ("trade_date", 1)):
            mapped = path.first_return.map(dict(zip(calendar[index], calendar[index - lag])))
            _require(path[field].eq(mapped).all(), f"滚动配置的 {field} 不符")
        ledger = tables["daily_returns"]
        daily = ledger.loc[ledger.variant.eq(variant)].set_index("date")
        _require(daily.index.equals(equity.index), "净收益与净值日期不符")
        _match(daily.cost, daily.turnover * rate, "交易费用")
        _match(daily.net_return, (1 - daily.cost) * (1 + daily.gross_return) - 1, "费后收益")
        _match(equity[variant], (1 + daily.net_return).cumprod(), "累计费后净值")
        volatility = daily.net_return.std() * np.sqrt(TRADING_DAYS)
        _match(result["metrics"][f"{variant}_ann_vol"], volatility, "样本外年化波动率")
        _match(result["metrics"][f"{variant}_cost_total"], daily.cost.sum(), "累计费用")
    return f"核验三种组合各 {len(index)} 次估计和成交时点、目标配置、逐日费用与净值"


def _check_allocation(result: dict, returns: pd.DataFrame, tables: Tables) -> str:
    """Rebuild static moments from the frozen sample or verify a dynamic policy.

    Args:
        result: Published portfolio study.
        returns: Daily simple returns [sessions, assets].
        tables: Target weights and per-scenario statistics.

    Returns:
        Checks performed on accepted weights and return estimates.
    """
    if result["tool"] == "rolling_allocation":
        return _check_rolling(result, returns, tables)
    params = result["provenance"]["parameters"]
    sample = returns.dropna()
    targets = tables["weights"]
    if "frontier" in tables:
        weights = targets.pivot(index="point", columns="symbol", values="weight")
        scores = tables["frontier"].set_index("point")
        _match(result["metrics"]["n_points"], len(weights), "前沿点数")
    else:
        weights = targets.set_index("symbol")[["weight"]].T
        scores = pd.DataFrame([result["metrics"]], index=weights.index)
        _match(targets.risk_share.sum(), 1.0, "组合风险份额")

    _check_bounds(weights, params)
    daily = sample.dot(weights.T)
    expected = daily.mean() * TRADING_DAYS
    _match(scores.expected_return, expected, "年化算术均值")
    _match(scores.ann_vol, daily.std() * np.sqrt(TRADING_DAYS), "年化波动率")
    floor = scores["target_return"] if "frontier" in tables else params.get("target_return")
    if floor is not None:
        _require(expected.ge(floor - 1e-8).all(), "未达到收益约束")
    return f"核验 {len(weights)} 组权重的满仓、单股和分组约束，并按日收益复算年化均值和波动率"


def check_market_study(result: dict, refs: dict, context: ArtifactContext) -> str:
    """Verify a registered modeling study using only the authorized price slice.

    Args:
        result: Successful serializable tool result.
        refs: Named output table IDs from the same call.
        context: Artifact grants for this exchange.

    Returns:
        A check description for the Reviewer and archived record.
    """
    prices, dates = _quote_sample(result["provenance"], context)
    tables = {
        ref["type"]: context.read_table(refs[ref["type"]])
        for ref in result["artifacts"] if ref["format"] == "parquet"
    }
    if result["tool"] in TREE_MODELS:
        return _check_classifiers(result, prices, tables)

    panel = market_panel(prices)
    scoring = slice(dates.min(), dates.max())
    if result["tool"] in TIME_SERIES:
        return _check_series(result, panel.close.loc[scoring], tables)
    return _check_allocation(result, panel.returns.loc[scoring], tables)
