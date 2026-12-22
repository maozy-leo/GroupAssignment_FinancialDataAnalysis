"""L2 matching of controls within the precomputed event candidate set."""

import pandas as pd
from pydantic import Field

from financial_core import matching

from .datasets import Reference
from .registry import Experiment, RESEARCH_REGISTRY


class MatchingRequest(Reference):
    """Match controls in the referenced event_features table."""

    method: matching.MatchingMethod = "propensity"
    k: int = Field(default=3, ge=1, le=10)
    caliper: float | None = Field(
        default=0.2,
        ge=0,
        description="仅 propensity 使用，单位为条件 Logit 指数的样本标准差。null 表示无卡尺。",
    )


@RESEARCH_REGISTRY.register(
    "event",
    ("metrics", "matches", "balance", "unmatched"),
    requires=("event_features",),
    capabilities=("propensity_matching", "nearest_neighbors", "covariate_balance"),
)
def match_controls(params: MatchingRequest, call: Experiment) -> str:
    """按事件日和行业做条件 Logit 或标准化最近邻匹配，报告覆盖率和匹配前后 SMD。

    Args:
        params: Event feature reference, method, neighbor count and caliper.
        call: Authorized experiment for matching and balance evidence.

    Returns:
        A summary of matched events and controls.
    """
    candidates = call.read(params.artifact_id, set(matching.EVENT_COLUMNS))
    tables = matching.match_controls(
        candidates,
        method=params.method,
        k=params.k,
        caliper=params.caliper,
    )
    call.collect(tables)
    is_ps = params.method == "propensity"
    call.provenance.update({
        "artifact_id": params.artifact_id,
        "features": matching.PS_FEATURES if is_ps else matching.MARKET_FEATURES,
        "distance": "absolute_logit_gap" if is_ps else "standardized_manhattan",
        "caliper_sd": params.caliper if is_ps else None,
    })
    call.warnings.append(
        "允许不足 k 个对照及跨事件复用。SMD 对成员行等权，匹配率分母为输入事件数。"
        "匹配无法排除未观测混杂。"
    )
    missing_cap = tables["unmatched"]["reason"].eq("missing_event_market_cap").sum()
    if missing_cap:
        call.warnings.append(
            f"因事件日市值缺失剔除 {missing_cap} 个 ST 事件，评分仅使用事件前特征。"
        )
    if not call.metrics["n_matched"]:
        call.warnings.append("没有事件匹配成功，请查看 unmatched 表。")
    max_smd = call.metrics["max_abs_smd_after"]
    if pd.isna(max_smd):
        call.warnings.append("部分协变量的样本量或方差不足，无法完整评估平衡性。")
    elif max_smd >= 0.1:
        call.warnings.append(f"匹配后最大绝对 SMD 为 {max_smd:.3f}，仍有协变量差异。")
    return (
        f"匹配成功 {call.metrics['n_matched']}/{call.metrics['n_events']} 个事件，"
        f"共 {call.metrics['n_controls']} 条对照。"
    )
