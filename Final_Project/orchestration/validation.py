"""Review evidence tables for multi-period studies before a report is released."""

from __future__ import annotations

import numpy as np
import pandas as pd

from workspace.artifacts import ArtifactContext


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
