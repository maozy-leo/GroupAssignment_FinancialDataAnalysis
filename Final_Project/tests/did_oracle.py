"""Independent audit for the six-stock mock intervention integration case."""

from itertools import combinations
from math import isclose
from statistics import linear_regression

import pandas as pd

from workspace.artifacts import ArtifactContext


TREATED = ("600519.SH", "000858.SZ")
CONTROL = ("600036.SH", "601318.SH", "000333.SZ", "600276.SH")
START = "2023-01-03"
END = "2025-12-31"
INTERVENTION = "2024-07-01"


def _returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct the audited sample directly from adjusted closes.

    Args:
        prices: Frozen quote snapshot [stock days, fields] with prehistory.

    Returns:
        Daily simple returns [evaluation days, six stocks].
    """
    if set(prices["symbol"]) != set(TREATED + CONTROL):
        raise AssertionError("DID 股票池与指定六只证券不一致")
    if not prices["is_evaluation"].eq(prices["date"].between(START, END)).all():
        raise AssertionError("DID 样本标记不符合指定评分期")
    close = prices.pivot(index="date", columns="symbol", values="adj_close")
    active = prices.pivot(index="date", columns="symbol", values="tradable")
    marks = close.where(active).ffill().where(close.notna())
    returns = (marks / marks.shift() - 1).loc[START:END]
    bounds = (returns.index.min().date().isoformat(), returns.index.max().date().isoformat())
    if bounds != (START, END) or returns.isna().any().any():
        raise AssertionError("DID 评分期或股票收益不完整")
    return returns


def _check_assignments(
    returns: pd.DataFrame,
    assignments: pd.DataFrame,
    effect: float,
    intervention: str,
) -> dict[str, int | float]:
    """Verify every reassignment by regrouping daily stock returns.

    Args:
        returns: Daily simple returns [evaluation days, six stocks].
        assignments: Stored label table [assignments, fields].
        effect: Observed daily group contrast.
        intervention: Assumed intervention date in YYYY-MM-DD format.

    Returns:
        Expected assignment count, two-sided tail count and share.
    """
    labels = list(combinations(sorted(TREATED + CONTROL), len(TREATED)))
    table = assignments.set_index("treated_symbols")
    if sorted(table.index) != [",".join(pair) for pair in labels]:
        raise AssertionError("标签置换未覆盖全部不同的处理组")
    post = returns.index >= intervention
    extreme = 0
    for pair in labels:
        group = returns[list(pair)].mean(axis=1)
        alternative = group - returns.drop(columns=list(pair)).mean(axis=1)
        estimate = alternative[post].mean() - alternative[~post].mean()
        is_extreme = abs(estimate) >= abs(effect) - 1e-14
        extreme += int(is_extreme)
        row = table.loc[",".join(pair)]
        if not isclose(row.did, estimate, abs_tol=1e-12) or row.is_extreme != is_extreme:
            raise AssertionError(f"置换处理组 {pair} 的估计结果不符")
        if row.is_observed != (set(pair) == set(TREATED)):
            raise AssertionError("置换表中的实际处理组标记错误")
    return {
        "permutation_count": len(labels),
        "permutation_extreme_count": extreme,
        "permutation_share": extreme / len(labels),
    }


def verify_did(reply: dict, context: ArtifactContext, intervention: str = INTERVENTION) -> dict:
    """Audit group assignments, treatment timing, DID and pre-period checks.

    Args:
        reply: Successful ChatService reply containing a unique estimate_did call.
        context: Artifact permissions scoped to this run.
        intervention: User-selected intervention date in YYYY-MM-DD format.

    Returns:
        Verified tool metrics. Any disagreement raises AssertionError.
    """
    studies = [
        result for task in reply["tasks"] for result in task["results"]
        if result["tool"] == "estimate_did"
    ]
    if len(studies) != 1 or studies[0]["status"] != "success":
        raise AssertionError("预期一次成功的 estimate_did")
    study = studies[0]
    params = study["provenance"]["parameters"]
    assigned = set(params["treated_symbols"])
    if assigned != set(TREATED) or params["intervention_date"] != intervention:
        raise AssertionError("处理组或干预日期不符")

    refs = {ref["type"]: ref["id"] for ref in study["artifacts"]}
    returns = _returns(context.read_table(params["dataset_id"]))
    panel = context.read_table(refs["did_panel"])
    if not panel["treated"].eq(panel["symbol"].isin(TREATED)).all():
        raise AssertionError("DID 处理组和对照组标签不符")
    if not panel["post"].eq(panel["date"] >= intervention).all():
        raise AssertionError("DID 干预日期标记不符")
    outcomes = panel.pivot(index="date", columns="symbol", values="outcome")
    pd.testing.assert_frame_equal(returns, outcomes, check_dtype=False)

    treated = returns[list(TREATED)].mean(axis=1)
    control = returns[list(CONTROL)].mean(axis=1)
    post = returns.index >= intervention
    gap = treated - control
    pre = gap[~post]
    split = len(pre) // 2
    daily = context.read_table(refs["did_daily"]).set_index("date")
    pd.testing.assert_series_equal(daily["gap"], gap.rename("gap"), check_dtype=False)
    cells = panel.groupby(["treated", "post"])["outcome"].agg(["mean", "size"])
    stored = context.read_table(refs["did_cells"]).set_index(["treated", "post"])
    stored = stored.rename(columns={"mean_return": "mean", "n_obs": "size"})
    pd.testing.assert_frame_equal(cells, stored, check_dtype=False)

    effect = gap[post].mean() - pre.mean()
    permutations = context.read_table(refs["did_permutations"])
    expected = {
        "n_obs": returns.size,
        "n_treated": len(TREATED),
        "n_control": len(CONTROL),
        "pre_days": len(pre),
        "post_days": int(post.sum()),
        "treated_pre": treated[~post].mean(),
        "treated_post": treated[post].mean(),
        "control_pre": control[~post].mean(),
        "control_post": control[post].mean(),
        "did": effect,
        "pretrend_slope": linear_regression(range(len(pre)), pre.to_list()).slope,
        "placebo_did": pre.iloc[split:].mean() - pre.iloc[:split].mean(),
        **_check_assignments(
            returns,
            permutations,
            effect,
            intervention,
        ),
    }
    metrics = study["metrics"]
    for name, value in expected.items():
        if not isclose(metrics[name], value, abs_tol=1e-12):
            raise AssertionError(f"独立复算 {name} 不符")
    if metrics["placebo_date"] != pre.index[split].date().isoformat():
        raise AssertionError("时间安慰剂并未使用干预前样本中点")
    for field in ("p_value", "did_hac_p_value", "pretrend_p_value", "placebo_p_value"):
        if metrics[field] is None or not 0 <= metrics[field] <= 1:
            raise AssertionError(f"{field} 应为 [0, 1] 上的概率")
    content, extension = context.read_file(refs["did_plot"])
    if extension != "png" or not content.startswith(b"\x89PNG\r\n\x1a\n"):
        raise AssertionError("缺少 DID 研究图")
    return metrics
