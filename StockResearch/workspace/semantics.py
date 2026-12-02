"""Cross-check declared factor preferences against the actual graph used to select stocks."""

from __future__ import annotations

from collections import defaultdict
import re

from ..research_schema import ordered_nodes


def rebalance_rules(plan: dict) -> list[str]:
    """Describe the executable calendar for the user's confirmation card."""
    schedules = {"daily": "每个交易日", "weekly": "每周首个交易日", "monthly": "每月首个交易日"}
    rules = []
    for node in ordered_nodes(plan):
        if node["tool"] in {"strategy", "allocate"}:
            freq = schedules[node["params"]["frequency"]]
            rules.append(f"{node['id']} 在{freq}收盘形成目标权重。")
    if any(n["tool"] == "backtest" for n in plan["nodes"]):
        rules.append(
            "回测在下一交易日按未复权开盘价模拟成交。存在预热数据时，期初可以采用评估首日前一个收盘信号。"
        )
    return rules


def check_timing(plan: dict, brief: dict) -> None:
    """Return a corrective tool error when a proposal claims a conflicting rebalance rule."""
    methods = {
        node["params"]["frequency"]
        for node in ordered_nodes(plan)
        if node["tool"] in {"strategy", "allocate"}
    }
    explanation = " ".join(brief.get("steps", []) + brief.get("assumptions", []))
    for freq, period in (("monthly", "月"), ("weekly", "周")):
        pattern = rf"{period}末(?:收盘后?|开盘后?)?(?:执行|选股|调仓|生成目标)|(?:选股|调仓)在{period}末执行"
        claims = re.finditer(pattern, explanation)
        if freq in methods and any(
            not re.search(
                r"(?:非|不在|避免|不采用|不用|取消|而非|不是|不同于)$", explanation[: claim.start()]
            )
            for claim in claims
        ):
            raise ValueError(
                f"此研究图使用 {freq}，执行器在每{period}首个交易日收盘形成目标，随后开盘撮合；请按真实规则修订方案说明。"
            )


def _monotone_inputs(nodes: list[dict]) -> dict[str, dict[str, set[int]]]:
    """Track unambiguous monotone dependencies; nonlinear learned scores have unknown direction.

    Args:
        nodes: Topologically sorted financial nodes with explicit parameter defaults.

    Returns:
        Mapping from node ID to source factor and observed contribution signs (+1 or -1).
    """
    lineage: dict[str, dict[str, set[int]]] = {}
    for node in nodes:
        tool, params, inputs = node["tool"], node["params"], node["inputs"]
        directions: dict[str, set[int]] = defaultdict(set)
        if tool == "factor":
            directions[f"{params['provider']}.{params['name']}"].add(1)
        dependencies: list[tuple[str, float]] = []
        if tool == "transform":
            dependencies = [(inputs["signal"], -1 if params["method"] == "negate" else 1)]
        elif tool == "combine":
            dependencies = [(inputs[side], params[f"{side}_weight"]) for side in ("left", "right")]
        elif tool == "optimize_factors":
            dependencies = [
                (parent, 1) for port, parent in inputs.items() if port.startswith("factor_")
            ]
        for parent, coefficient in dependencies:
            if not coefficient:
                continue
            for key, signs in lineage.get(parent, {}).items():
                directions[key].update(sign if coefficient > 0 else -sign for sign in signs)
        lineage[node["id"]] = dict(directions)
    return lineage


def selection_rules(plan: dict) -> list[dict]:
    """Derive selection direction from executable nodes for display and validation.

    Args:
        plan: Valid research graph.

    Returns:
        Rules containing the allocation node, factor key, native direction and display text.
    """
    nodes = ordered_nodes(plan)
    lineage = _monotone_inputs(nodes)
    rules: list[dict] = []
    for node in nodes:
        params, tool, ports = node["params"], node["tool"], node["inputs"]
        if tool == "strategy":
            score = ports["score"]
            multiplier = -1 if params.get("direction") == "ascending" else 1
            criterion = f"最多选 {params['top_k']} 只"
        elif (
            tool == "allocate"
            and "alpha" in ports
            and params["method"] in {"top_k", "mean_variance", "max_sharpe", "black_litterman"}
        ):
            score, multiplier = ports["alpha"], 1
            criterion = (
                f"最多选 {params['top_k']} 只"
                if params["method"] == "top_k"
                else "作为收益偏好，最终权重同时取决于风险与约束"
            )
        else:
            continue
        for key, signs in lineage[score].items():
            if len(signs) != 1:
                continue
            sign = next(iter(signs)) * multiplier
            text = f"{node['id']} 使用 {key}，其他输入相同时原始值越{'高' if sign > 0 else '低'}越优先；{criterion}。"
            rules.append(
                {
                    "node": node["id"],
                    "factor_key": key,
                    "direction": "higher" if sign > 0 else "lower",
                    "text": text,
                }
            )
        if not lineage[score] and tool == "strategy":
            direction = "从低到高" if multiplier < 0 else "从高到低"
            rules.append(
                {
                    "node": node["id"],
                    "factor_key": None,
                    "direction": None,
                    "text": f"{node['id']} 将 {score} 的输出按{direction}排序，{criterion}。",
                }
            )
    return rules


def check_preferences(plan: dict, preferences: list[dict]) -> None:
    """Reject a declared native factor direction contradicted by every observable selection path.

    Args:
        plan: Validated financial graph.
        preferences: Declared preferences, each containing a factor_key and lower/higher.
            A graph can intentionally include opposing strategies. Its branch rules are displayed.

    Raises:
        ValueError: A clear factor preference contradicts all corresponding selection paths.
    """
    rules = selection_rules(plan)
    for preference in preferences:
        key = preference["factor_key"]
        direction = preference["direction"]
        relevant = [rule for rule in rules if rule["factor_key"] == key]
        if relevant and all(rule["direction"] != direction for rule in relevant):
            raise ValueError(
                f"方案声明 {key} 原值越{'低' if direction == 'lower' else '高'}越优先，但实际选股方向相反。请修改排序方向、上游取负或合成权重，并保留用户原始要求。"
            )
