"""Independently verify numerical evidence for the Reviewer Agent."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd

from financial_core.data import validate_data
from financial_core.features import price_history, price_volume_features
from financial_core.performance import TRADING_DAYS
from research_tools.contracts import Tables
from workspace.artifacts import ArtifactContext

from .design import Scope


def check_allocation(result: dict, refs: dict, context: ArtifactContext) -> str:
    """Check the fitted constraints and held-out return ledger independently.

    Args:
        result: Successful allocation study with chronological split metadata.
        refs: Granted table identifiers indexed by artifact type.
        context: Read access to the current research evidence.

    Returns:
        Summary of verified fitting and evaluation dates.
    """
    source = result["provenance"]
    split = source["parameters"]["oos_start"]
    weights = context.read_table(refs["weights"]).set_index("symbol")
    targets = weights["min_variance"]
    if not np.isclose(targets.sum(), 1.0) or targets.min() < -1e-9:
        raise ValueError("最小方差配置必须非负且满仓")
    if targets.max() > source["parameters"]["max_weight"] + 1e-9:
        raise ValueError("最小方差配置超出单股限额")
    if not np.allclose(weights["equal_weight"], 1 / len(weights)):
        raise ValueError("对照组并非等权配置")

    daily = context.read_table(refs["daily_returns"]).set_index("date")
    if not source["train_end"] < split <= source["oos_start"] or daily.index.min() < pd.Timestamp(split):
        raise ValueError("组合估计期和样本外评估期重叠")
    if len(daily) != result["metrics"]["oos_days"] or daily.index.has_duplicates:
        raise ValueError("样本外收益日期重复或计数不符")
    curves = context.read_table(refs["comparison_equity"]).set_index("date")
    if not daily.index.equals(curves.index) or not np.allclose((1 + daily).cumprod(), curves):
        raise ValueError("样本外组合日收益与净值不符")
    contributions = context.read_table(refs["attribution"])
    for variant in weights:
        parts = contributions.loc[contributions["variant"] == variant]
        if not np.isclose(parts["risk_share"].sum(), 1.0):
            raise ValueError("分股风险贡献占比之和必须为一")
        if not np.isclose(parts["risk_contribution"].sum(), result["metrics"][f"{variant}_ann_vol"]):
            raise ValueError("单股风险贡献未能还原组合波动")
    return (
        f"权重仅估计一次，训练截止 {source['train_end']}；"
        f"绩效和风险贡献仅使用 {source['oos_start']} 至 {source['oos_end']} 的 {len(daily)} 个交易日"
    )


def check_did(result: dict, refs: dict, context: ArtifactContext) -> str:
    """Verify DID and its pre-period placebo against the stock-day panel.

    Args:
        result: DID estimates from a frozen panel.
        refs: Authorized result-table references.
        context: Read access to verified tables.

    Returns:
        Scope and direction of the verified contrast.
    """
    panel = context.read_table(refs["did_panel"])
    means = panel.groupby(["post", "treated"])["outcome"].mean().unstack()
    difference = means[1] - means[0]
    metrics = result["metrics"]
    if not np.isclose(difference[1] - difference[0], metrics["did"]):
        raise ValueError("双重差分与处理组、对照组的四格均值不一致")
    if "placebo_did" in metrics:
        before = panel.loc[panel["post"] == 0]
        gaps = before.groupby(["date", "treated"])["outcome"].mean().unstack()
        series = gaps[1] - gaps[0]
        midpoint = len(series) // 2
        effect = series.iloc[midpoint:].mean() - series.iloc[:midpoint].mean()
        if not np.isclose(effect, metrics["placebo_did"]):
            raise ValueError("安慰剂结果与干预前收益差不一致")
    return "已按四格日均收益复算 DID，并核对可用的干预前安慰剂诊断"


def check_factors(result: dict, refs: dict, context: ArtifactContext) -> str:
    """Reconcile the requested horizons, label dates and daily IC observations.

    Args:
        result: Cross-sectional comparison with multiple horizons.
        refs: Authorized result-table references.
        context: Read access to the same price calendar and daily evidence.

    Returns:
        Number of verified factor and horizon pairs.
    """
    source = result["provenance"]
    params = source["parameters"]
    prices = context.read_table(source["dataset_id"])
    days = pd.DatetimeIndex(prices["date"].unique()).sort_values().to_series()
    daily = context.read_table(refs["factor_daily"])
    factors = {"momentum", "low_volatility"}
    if params.get("include_composite"):
        factors.add("composite")
    expected = {(name, period) for name in factors for period in params["horizons"]}
    groups = daily.groupby(["factor", "horizon"])
    if set(groups.groups) != expected:
        raise ValueError("实际因子或预测期限未覆盖研究计划")
    for (factor, horizon), rows in groups:
        outcomes = days.shift(-horizon).reindex(rows["date"])
        if not rows["date"].is_unique or outcomes.tolist() != rows["label_date"].tolist():
            raise ValueError("因子信号重复或标签期限与行情日历不一致")
        key = f"{factor}_{horizon}d"
        if result["metrics"][f"{key}_n_days"] != len(rows):
            raise ValueError(f"{key} 的有效截面计数不匹配")
        for metric in ("ic", "rank_ic", "spread"):
            if not np.isclose(rows[metric].mean(), result["metrics"][f"{key}_{metric}"]):
                raise ValueError(f"{key} 的 {metric} 与逐日明细不一致")
    return f"已核验 {len(expected)} 组因子期限的交易日标签、有效天数与逐日统计"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"审查未通过 · {message}")


def _match(actual: object, expected: object, name: str) -> None:
    """Reject incomplete or materially inconsistent numeric evidence."""
    values = np.asarray(actual, dtype=float)
    reference = np.asarray(expected, dtype=float)
    _require(values.shape == reference.shape, f"{name} 维度不一致")
    _require(np.isfinite(values).all(), f"{name} 含非有限值")
    consistent = np.allclose(
        values,
        reference,
        atol=1e-10,
        rtol=1e-9,
    )
    _require(consistent, f"{name} 复算不一致")


def _quote_sample(source: dict, context: ArtifactContext) -> tuple[pd.DataFrame, pd.Series]:
    """Reconstruct eligible quotes and scoring dates from the original selection.

    Args:
        source: Tool provenance including the original selection parameters.
        context: Read authority for the frozen market snapshot.

    Returns:
        Quotes [stock days, fields] and scoring dates [eligible stock days].
    """
    params = source["parameters"]
    dataset = source["dataset_id"]
    _require(params.get("dataset_id") in (None, dataset), "行情快照不符")
    prices = context.read_table(dataset)
    if params.get("universe"):
        prices = prices.loc[prices["symbol"].isin(params["universe"])]
    validate_data(prices)
    prices = prices.sort_values("date")
    mask = prices["is_evaluation"]
    _require(pd.api.types.is_bool_dtype(mask) and not mask.isna().any(), "评分标记无效")
    _require(
        mask.any() and mask.eq(prices["date"].ge(prices.loc[mask, "date"].min())).all(),
        "评分期混入预热日",
    )
    if params.get("start"):
        mask = mask & prices["date"].between(params["start"], params["end"])
    dates = prices.loc[mask, "date"]
    _require(not dates.empty, "评分期无行情")
    _require(
        dates.min().date().isoformat() == source["evaluation_start"]
        and dates.max().date().isoformat() == source["evaluation_end"],
        "评分起止日不符",
    )

    return prices, dates


def check_stock(result: dict, ledger: pd.DataFrame, context: ArtifactContext) -> str:
    """Recalculate single-stock performance directly from the authorized quotes.

    Args:
        result: Successful stock analysis and its original selection parameters.
        ledger: Published daily returns, prices and wealth [scoring days, fields].
        context: Read authority for the originating snapshot.

    Returns:
        Verification note including session count and annualization convention.
    """
    prices, dates = _quote_sample(result["provenance"], context)
    _require(prices["symbol"].nunique() == 1, "个股计算必须只含一只股票")
    _require(ledger["symbol"].eq(prices["symbol"].iat[0]).all(), "个股账本标的不符")
    _require(pd.Index(ledger["date"]).equals(pd.Index(dates)), "个股评分日期不符")
    close = prices["adj_close"].astype(float)
    marks = close.where(prices["tradable"].astype(bool)).ffill().fillna(close.iat[0])
    daily = marks.div(marks.shift(fill_value=marks.iat[0])).sub(1).loc[dates.index]
    _match(ledger["adj_close"], close.loc[dates.index], "个股复权收盘价")
    _match(ledger["daily_return"], daily, "个股逐日收益")

    count = len(daily)
    wealth = (daily + 1).cumprod()
    cagr = wealth.iat[-1] ** (TRADING_DAYS / count) - 1
    loss = (wealth / wealth.cummax().clip(lower=1) - 1).min()
    volatility = np.std(daily, ddof=1) * np.sqrt(TRADING_DAYS) if count > 1 else None
    excess = daily.mean() * TRADING_DAYS - 0.02
    expected = {
        "n_days": count,
        "ann_vol": volatility,
        "cagr": cagr,
        "sharpe": excess / volatility if volatility and volatility > 1e-10 else None,
        "calmar": cagr / -loss if loss < -1e-15 else None,
    }
    metrics = result["metrics"]
    for name, value in expected.items():
        _require(name in metrics, f"个股计算缺少 {name}")
        if value is None:
            _require(metrics[name] is None, f"{name} 应为未定义")
        else:
            _match(metrics[name], value, name)
    return f"已从行情独立核对 {count} 个评分日的个股收益与绩效指标，按 {TRADING_DAYS} 日年化"


def _risk_sample(source: dict, context: ArtifactContext) -> tuple[pd.DataFrame, pd.Series]:
    """Reconstruct common scoring returns and authorized weights from raw quotes.

    Args:
        source: Risk calculation provenance and selection criteria.
        context: Read authority for the frozen market snapshot.

    Returns:
        Decimal returns [complete scoring days, symbols] and weights [symbols].
    """
    prices, dates = _quote_sample(source, context)
    params = source["parameters"]
    # Fill only explicit halt records. A missing stock-day must invalidate both
    # that day's return and the next day's, even when other symbols were quoted.
    observed = prices["adj_close"].astype(float).where(prices["tradable"].astype(bool))
    marks = observed.groupby(prices["symbol"]).ffill()
    levels = prices.assign(mark=marks).pivot(index="date", columns="symbol", values="mark")
    daily = (levels / levels.shift() - 1).loc[dates.min():dates.max()].dropna()
    _require(
        len(daily) >= 2 and len(daily) == source["common_days"]
        and daily.index[0].date().isoformat() == source["common_start"]
        and daily.index[-1].date().isoformat() == source["common_end"],
        "风险共同收益期不符",
    )
    symbols = daily.columns
    if params.get("universe"):
        _require(set(symbols) == set(params["universe"]), "指定股票池与风险行情标的不一致")
    requested = params.get("weights")
    if requested is None:
        weights = pd.Series(1 / len(symbols), index=symbols)
    else:
        _require(set(requested) == set(symbols), "指定风险权重与标的不一致")
        weights = pd.Series(requested, dtype=float).reindex(symbols)
    _require(weights.ge(0).all() and abs(weights.sum() - 1) <= 1e-9, "风险权重必须非负且满仓")
    if requested is not None:
        weights = weights / sum(requested.values())
    actual = pd.Series(source["portfolio_weights"])
    _require(set(actual.index) == set(symbols), "风险权重遗漏或增加标的")
    _match(actual.reindex(symbols), weights, "风险组合权重")
    return daily, weights


def _risk_measures(daily: pd.DataFrame, portfolio: pd.Series, weights: pd.Series) -> dict:
    """Recalculate peak losses and the exact worst five percent of the sample.

    Args:
        daily: Constituent returns [days, symbols].
        portfolio: Fixed-weight returns [days].
        weights: Frozen target exposures [symbols].

    Returns:
        Downside risk, concentration and mean correlation where defined.
    """
    values = portfolio.to_numpy()
    capital = np.cumprod(np.r_[1.0, 1 + values])
    tail = np.clip(len(values) * 0.05 - np.arange(len(values)), 0, 1)
    metrics = {
        "max_drawdown": (capital / np.maximum.accumulate(capital)).min() - 1,
        "var_95": -np.quantile(values, 0.05),
        "cvar_95": -np.average(np.sort(values), weights=tail),
        "weight_hhi": weights.dot(weights),
    }
    if len(weights) > 1:
        varying = daily.loc[:, daily.nunique() > 1]
        count = len(varying.columns)
        correlation = None
        if count > 1:
            pairs = np.corrcoef(varying.to_numpy(), rowvar=False)
            correlation = pairs[np.triu_indices(count, 1)].mean()
        metrics["mean_pair_correlation"] = correlation
    return metrics


def _risk_parts(
    daily: pd.DataFrame,
    weights: pd.Series,
    portfolio: pd.Series,
    parts: pd.DataFrame,
) -> pd.Series:
    """Audit the decomposition by projecting each stock's returns onto the portfolio.

    Args:
        daily: Independent simple returns [days, symbols].
        weights: Target weights [symbols].
        portfolio: Fixed-weight returns [days].
        parts: Reported attribution evidence [symbols, fields].

    Returns:
        Verified contribution shares [symbols], potentially negative.
    """
    table = parts.set_index("symbol")
    _require(
        table.index.is_unique and set(table.index) == set(weights.index),
        "风险归因表应对每个标的恰有一行",
    )
    table = table.reindex(weights.index)
    centered = portfolio - portfolio.mean()
    exposure = daily.sub(daily.mean()).T.dot(centered) / centered.dot(centered)
    shares = weights * exposure
    _match(table["weight"], weights, "归因权重")
    _match(table["risk_share"], shares, "逐股风险贡献占比")
    contributions = shares * portfolio.std() * np.sqrt(TRADING_DAYS)
    _match(table["risk_contribution"], contributions, "逐股风险贡献")
    return shares


def check_risk(result: dict, refs: dict, context: ArtifactContext) -> str:
    """Validate both L2 risk endpoints independently of their covariance calculation.

    Args:
        result: Serialized analyze_risk or risk_attribution result.
        refs: Authorized evidence identifiers indexed by artifact type.
        context: Read access to the underlying quotes and result tables.

    Returns:
        Description of the verified sample, weights and risk statistics.

    Raises:
        ValueError: If the evidence is absent or inconsistent with raw quotes.
    """
    try:
        _require(result["tool"] in {"analyze_risk", "risk_attribution"}, "风险工具不匹配")
        daily, weights = _risk_sample(result["provenance"], context)
        portfolio = daily.mul(weights).sum(axis=1)
        volatility = portfolio.std() * np.sqrt(TRADING_DAYS)
        expected: dict = {"annual_volatility": volatility}
        is_attribution = result["tool"] == "risk_attribution"
        metrics = result["metrics"]
        if volatility > 0:
            shares = _risk_parts(
                daily,
                weights,
                portfolio,
                context.read_table(refs["attribution"]),
            )
            if len(weights) <= 10:
                for symbol, share in shares.items():
                    expected[f"{symbol}_risk_share"] = share
                    if is_attribution:
                        expected[f"{symbol}_risk_contribution"] = volatility * share
            if is_attribution:
                leader = metrics["largest_contributor"]
                _match(shares.at[leader], shares.max(), "最大风险贡献标的")
                expected.update(n_days=len(daily), largest_risk_share=shares.max())
        else:
            _require(not is_attribution and "attribution" not in refs, "零波动组合不能定义贡献占比")

        if not is_attribution:
            rows = context.read_table(refs["daily_returns"]).set_index("date")
            _require(rows.index.equals(daily.index), "风险逐日收益日期不符")
            _match(rows["daily_return"], portfolio, "组合逐日收益")
            expected.update(_risk_measures(daily, portfolio, weights))
            summary = context.read_table(refs["risk"])
            _require(len(summary) == 1 and set(summary) == set(expected), "风险统计表字段不符")
        keys = set(expected) | ({"largest_contributor"} if is_attribution else set())
        _require(set(metrics) == keys, "风险指标缺失或多余")
        for key, value in expected.items():
            if value is None:
                _require(not is_attribution and metrics[key] is None, "相关性应为空")
                _require(pd.isna(summary[key].iat[0]), "风险统计表的相关性应为空")
                continue
            _match(metrics[key], value, key)
            if not is_attribution:
                _match(summary[key].iat[0], value, f"风险表 {key}")
    except KeyError as error:
        raise ValueError(f"风险复核缺少必要证据或标的 {error}") from error
    method = "逐股风险贡献" if is_attribution else "逐日收益、波动、回撤与尾部风险"
    return f"已从原始行情复核 {len(weights)} 只证券、{len(daily)} 个共同收益日的{method}"


def check_prediction_splits(scope: Scope, prices: pd.DataFrame, evidence: bytes) -> None:
    """Verify the maturity of training labels after replacing the built-in classifier.

    Args:
        scope: Inherited trading horizons and evaluation bounds.
        prices: Frozen single-symbol history [sessions, fields], including warmup.
        evidence: UTF-8 CSV with the last training signal and first test date per fold.

    Returns:
        None. Missing evidence or a training label reaching the test window raises ValueError.
    """
    folds = pd.read_csv(BytesIO(evidence), dtype=str)
    columns = {"horizon", "train_end_date", "test_start_date"}
    _require(columns.issubset(folds), "缺少预测折的训练或测试边界")
    horizons = scope.horizons or [scope.horizon]
    _require(set(folds["horizon"]) == set(map(str, horizons)), "预测期限与研究设定不一致")
    dates = pd.DatetimeIndex(prices["date"]).sort_values()
    _require(dates.is_unique, "单股预测需要唯一交易日")
    training = dates.get_indexer(pd.to_datetime(folds["train_end_date"], format="%Y-%m-%d"))
    testing = dates.get_indexer(pd.to_datetime(folds["test_start_date"], format="%Y-%m-%d"))
    _require((training >= 0).all() and (testing >= 0).all(), "预测折日期不属于行情快照")
    _require(
        (training + folds["horizon"].astype(int).to_numpy() < testing).all(),
        "训练标签兑现日必须严格早于测试折首日",
    )
    _require(
        dates[testing].min() >= pd.Timestamp(scope.start)
        and dates[testing].max() <= pd.Timestamp(scope.end),
        "测试折首日超出样本区间",
    )


def check_forecast_labels(scope: Scope, prices: pd.DataFrame, evidence: bytes) -> str:
    """Rebuild out-of-sample labels independently of the generated classifier.

    Args:
        scope: Permitted scoring period and requested horizons.
        prices: Frozen single-symbol history [sessions, fields] with adjusted closes.
        evidence: Prediction CSV with signal dates and binary realized labels.

    Returns:
        Verified sample sizes and latest signal and realization dates for the reviewer.
    """
    rows = pd.read_csv(BytesIO(evidence))
    _require({"date", "y_true"}.issubset(rows), "缺少预测日期或实际涨跌标签")
    horizons = scope.horizons or [scope.horizon]
    if len(horizons) == 1 and "horizon" not in rows:
        rows["horizon"] = horizons[0]
    _require(
        "horizon" in rows and set(rows["horizon"]) == set(horizons),
        "预测明细未覆盖指定期限",
    )
    quotes = prices.set_index("date")["adj_close"].sort_index()
    quotes.index = pd.DatetimeIndex(quotes.index)
    notes = []
    for horizon, group in rows.groupby("horizon"):
        dates = pd.DatetimeIndex(pd.to_datetime(group["date"], format="%Y-%m-%d"))
        positions = quotes.index.get_indexer(dates)
        _require(
            dates.is_unique and (positions >= 0).all() and dates.min() >= pd.Timestamp(scope.start),
            "预测信号日重复或超出评分期",
        )
        maturity = positions + int(horizon)
        _require(maturity.max() < len(quotes), "预测标签尚未兑现")
        last = quotes.index[maturity.max()]
        _require(last <= pd.Timestamp(scope.end), "预测标签超出截止日")
        actual = quotes.iloc[maturity].to_numpy() > quotes.iloc[positions].to_numpy()
        _match(pd.to_numeric(group["y_true"]), actual, "样本外涨跌标签")
        notes.append(
            f"{horizon} 日预测共 {len(group)} 条，逐条核对涨跌标签一致，"
            f"最后信号日 {dates.max().date()}，最晚兑现日 {last.date()}，样本截至 {scope.end}"
        )
    return "。".join(notes)


def prediction_boundaries(scope: Scope, prices: pd.DataFrame, folds: pd.DataFrame) -> list[dict]:
    """Check expanding windows and produce a compact timeline for each fold.

    Args:
        scope: Single-stock evaluation period and trading-day horizon.
        prices: Frozen quote history [sessions, fields], including warmup.
        folds: Recorded split metadata [folds, fields].

    Returns:
        Verified ISO dates and counts, without individual observations.
    """
    history = price_history(prices, scope.start, scope.end)
    eligible = price_volume_features(history).loc[history["tradable"]].dropna().index
    # Label maturity follows the full exchange calendar, even across gaps in features.
    maturity = history.index.to_series().shift(-scope.horizon).loc[eligible].dropna()
    boundaries: list[dict] = []
    for fold in folds.itertuples():
        candidates = maturity.loc[maturity.index < fold.test_start_date]
        training = candidates.loc[candidates < fold.test_start_date]
        _require(
            len(training) == fold.n_train
            and not training.empty
            and training.index[-1] == fold.train_end_date
            and training.max() == fold.train_label_end,
            "训练样本量或标签截止日与可用历史不一致",
        )
        boundaries.append({
            "fold": fold.fold,
            "train_start": training.index[0].date().isoformat(),
            "train_end": fold.train_end_date.date().isoformat(),
            "label_end": fold.train_label_end.date().isoformat(),
            "test_start": fold.test_start_date.date().isoformat(),
            "test_end": fold.test_end_date.date().isoformat(),
            "purged": len(candidates) - len(training),
        })
    return boundaries


def check_prediction(scope: Scope, prices: pd.DataFrame, tables: Tables) -> str:
    """Reconstruct label horizons and the out-of-sample classification scores.

    Args:
        scope: Forecast horizon and permitted date range.
        prices: Full snapshot [sessions, fields] including training observations.
        tables: Fold metadata, test predictions and one-row summary.

    Returns:
        A description of the verified test sample.
    """
    folds = tables["folds"]
    rows = tables["predictions"]
    metrics = tables["metrics"].iloc[0]
    _require(folds["train_label_end"].lt(folds["test_start_date"]).all(), "训练标签越过测试边界")
    _require(rows["date"].is_unique and rows["date"].ge(scope.start).all(), "预测日期错误")
    _require(rows["proba_up"].between(0, 1).all(), "预测概率越界")
    _require(rows["label_date"].le(scope.end).all(), "标签超出截止日")
    quotes = prices.set_index("date")["adj_close"]
    maturity = quotes.index.to_series().shift(-scope.horizon)
    _require(
        maturity.loc[rows["date"]].tolist() == rows["label_date"].tolist(),
        "预测期与标签实现日不一致",
    )
    target = quotes.loc[rows["label_date"]].to_numpy() > quotes.loc[rows["date"]].to_numpy()
    _match(rows["y_true"], target, "预测标签")
    _match(metrics["n_samples"], len(rows), "测试样本数")
    _match(metrics["n_folds"], len(folds), "验证折数")
    for fold in folds.itertuples():
        dates = rows.loc[rows["fold"].eq(fold.fold), "date"]
        _require(
            len(dates) == fold.n_test
            and dates.min() == fold.test_start_date
            and dates.max() == fold.test_end_date
            and maturity.at[fold.train_end_date] == fold.train_label_end,
            "训练和测试折明细不一致",
        )
    pred = rows["proba_up"].ge(0.5).to_numpy()
    _match(metrics["accuracy"], (pred == target).mean(), "准确率")
    _match(metrics["baseline_accuracy"], rows["baseline_pred"].eq(target).mean(), "基准准确率")
    denominator = pred.sum() + target.sum()
    _match(metrics["f1"], 2 * (pred & target).sum() / denominator if denominator else 0, "F1")
    if target.all() or not target.any():
        _require(pd.isna(metrics["auc"]), "单类样本 AUC 应为空")
    else:
        ranks = rows["proba_up"].rank()
        auc = 0.5 + (ranks[target].mean() - ranks[~target].mean()) / len(rows)
        _match(metrics["auc"], auc, "AUC")
    return f"核对 {len(folds)} 折的训练标签截止日和 {len(rows)} 条测试预测。"


def check_event(scope: Scope, tables: Tables) -> str:
    """Check peer evidence and rebuild event-level and average abnormal returns.

    Args:
        scope: ST direction, allowed dates and event window.
        tables: Candidate, observation, event, curve and metric tables.

    Returns:
        A summary of the verified complete windows.
    """
    rows = tables["observations"]
    events = tables["events"]
    candidates = tables["candidates"]
    metrics = tables["metrics"].iloc[0]
    keys = ["event_date", "symbol"]
    accepted = candidates.loc[candidates["included"]].set_index(keys).index
    index = events.set_index(keys).index
    _require(index.is_unique and index.equals(accepted), "纳入的事件与候选样本不一致")
    _require(rows["peer_count"].gt(0).all(), "缺少非 ST 对照")
    _require(
        rows["event_date"].ge(scope.start).all() and rows["date"].le(scope.end).all(),
        "事件越界",
    )
    _require(rows["date"].ge(rows["event_date"]).all(), "事件日期逆序")
    grouped = rows.groupby(keys)
    _match(grouped.cumcount(), rows["relative_day"], "事件相对日")
    _require(grouped.size().eq(scope.window + 1).all(), "事件观察窗不完整")
    _match(rows["ar"], rows["stock_return"] - rows["peer_return"], "异常收益")
    _match(rows["car"], grouped["ar"].cumsum(), "累计异常收益")
    _match(events["car"], grouped["ar"].sum().reindex(index), "事件收益")
    _match(tables["curve"]["mean_car"], rows.groupby("relative_day")["car"].mean(), "事件路径")
    _match(metrics["n_events"], len(events), "事件数")
    _match(metrics["n_candidates"], len(candidates), "候选事件数")
    _match(metrics["mean_car"], events["car"].mean(), "平均累计异常收益")
    return f"核对 {len(events)} 个完整事件及 {len(rows)} 条同业对照记录。"


def check_event_evidence(result: dict, refs: dict, context: ArtifactContext) -> str:
    """Verify pair membership, panel weights or daily arithmetic from stored evidence.

    Args:
        result: Successful registered matching, window or panel result.
        refs: References by evidence type for this result.
        context: Current task and transitive input permissions.

    Returns:
        Short description of the actual checks, separately for each operation.
    """
    metrics = result["metrics"]
    if result["tool"] == "match_controls":
        members = context.read_table(refs["matches"])
        groups = members.groupby("event_id")
        _require(not members.duplicated(["event_id", "symbol"]).any(), "匹配成员重复")
        _require(groups.is_treated.sum().eq(1).all(), "事件需有唯一处理股")
        _require(groups.industry.nunique().eq(1).all(), "对照行业与事件股不一致")
        _require(groups.event_date.nunique().eq(1).all(), "匹配日期不一致")
        _match(groups.symbol.transform("size") - 1, members.n_controls_in_set, "对照数")
        _match(metrics["n_matched"], groups.ngroups, "匹配事件数")
        _match(metrics["n_controls"], len(members) - groups.ngroups, "匹配对照总数")
        return "已检查同日同行业、唯一处理股和匹配数量"

    if result["tool"] == "estimate_matched_did":
        panel = context.read_table(refs["matched_panel"])
        _match(panel.treated, panel.symbol.eq(panel.member), "处理组")
        _match(panel.post, panel.date.ge(panel.event_date), "事件后标志")
        _match(len(panel), metrics["n_obs"], "面板记录数")
        _match(panel.symbol.nunique(), metrics["n_symbols"], "处理股聚类数")
        weights = panel.groupby(["event_date", "symbol", "relative_day", "treated"]).weight.sum()
        _require(weights.le(1 + 1e-10).all() and weights.gt(0).all(), "组内权重越界")
        return "已核对双向固定效应面板的分组、日历、权重上界和聚类数"

    parameters = result["provenance"]["parameters"]
    rows = context.read_table(parameters["artifact_id"])
    valid = rows.dropna(subset=["ar"])
    _match(valid.ar, valid.stock_return - valid.peer_return, "逐日异常收益")
    keys = ["event_date", "symbol"]
    cars = context.read_table(refs["event_cars"]).set_index(keys)
    _require(cars.index.is_unique, "事件窗口存在重复事件")
    _match(metrics["n_events"], len(cars), "共同事件数")
    required = {day for lo, hi in parameters["windows"] for day in range(lo, hi + 1)}
    size = valid.loc[valid.relative_day.isin(required)].groupby(keys).relative_day.nunique()
    _require(set(size[size.eq(len(required))].index) == set(cars.index), "共同样本错误")
    for lo, hi in parameters["windows"]:
        label = f"[{lo},{hi}]"
        subset = valid.loc[valid.relative_day.between(lo, hi)]
        rebuilt = subset.groupby(keys).ar.sum().reindex(cars.index)
        _match(cars[label], rebuilt, f"{label} 分事件累计收益")
        _match(metrics[f"{label}_mean_car"], rebuilt.mean(), f"{label} 平均累计收益")
    return f"已用个股和对照收益复算 {len(cars)} 个共同事件的各窗口 CAR"
