"""Independently verify numerical evidence for the Reviewer Agent."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd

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
