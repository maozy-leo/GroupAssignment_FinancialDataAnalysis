"""Offline method selection and shared controls for financial modeling tools."""

from __future__ import annotations

import re

from pydantic import JsonValue


TREE_MODELS = {"compare_tree_models", "tree_feature_ablation", "tree_probability_calibration"}
TIME_SERIES = {"diagnose_time_series", "forecast_ar", "forecast_volatility", "test_cointegration"}
ALLOCATIONS = {"optimize_mean_variance", "efficient_frontier", "rolling_allocation"}
MARKET_METHODS = TREE_MODELS | TIME_SERIES | ALLOCATIONS
SERIES_QUESTION = re.compile(
    r"协整|自回归|GARCH|波动率预测|预测波动率|(?<![A-Za-z])AR(?![A-Za-z])", re.I
)
ROLLING_QUESTION = re.compile(r"滚动(?:资产|组合)?配置|滚动均值|滚动最小方差|rolling_allocation")
Method = tuple[str, dict[str, JsonValue]]
TREE_NAMES = {
    "decision_tree": r"决策树|单树|decision[ _]?tree",
    "random_forest": r"随机森林|random[ _]?forest",
    "gbdt": r"梯度提升树|GBDT|gradient[ _]?boosting",
}


def tree_name(text: str) -> str | None:
    """Resolve one explicitly named tree estimator, excluding unrelated boosters."""
    names = [key for key, pattern in TREE_NAMES.items() if re.search(pattern, text, re.I)]
    return names[0] if len(names) == 1 else None


def _tree_steps(text: str) -> list[Method]:
    """Identify named classifiers and optional paired ablation or calibration tests.

    Args:
        text: Request for an offline direction study.

    Returns:
        Registered calls before expansion across the forecast horizons.
    """
    names = [key for key, pattern in TREE_NAMES.items() if re.search(pattern, text, re.I)]
    if re.search(r"XGBoost|LightGBM|CatBoost", text, re.I):
        raise ValueError("离线树模型支持决策树、随机森林与 GBDT，其他模型请使用在线研究")
    if not names and not re.search(r"树模型|树分类器|tree_", text):
        return []

    methods: list[Method] = []
    options: dict[str, JsonValue] = {}
    if depth := re.search(r"(?:树深|最大深度|深度)\s*(?:为)?\s*(\d+)", text):
        options["max_depth"] = int(depth[1])
    single = re.search(r"仅对([^，。]{1,18})", text)
    focused = tree_name(single[1]) if single else None
    for name in ([focused] if focused else names or ["random_forest"]):
        if "消融" in text or "tree_feature_ablation" in text:
            methods.append(("tree_feature_ablation", {**options, "model": name}))
        if "校准" in text or "tree_probability_calibration" in text:
            methods.append(("tree_probability_calibration", {**options, "model": name}))
    if not methods or re.search("模型比较|比较树模型|逻辑回归|compare_tree_models", text):
        if "逻辑回归" in text:
            names.append("logistic")
        if names:
            options["models"] = names
        methods.insert(0, ("compare_tree_models", options))
    return methods


def _series_steps(text: str, universe: list[str]) -> list[Method]:
    """Select diagnostics, one-day forecasts and ordered two-stock regressions.

    Args:
        text: Request including any lag, window and direction choices.
        universe: Authorized stock symbols in the user's original order.

    Returns:
        Ordered steps with the shared evaluation dates still unbound.
    """
    methods: list[Method] = []
    diagnostic = r"时序诊断|时间序列诊断|平稳性|单位根|自相关|ADF|KPSS|Ljung|diagnose_time_series"
    if re.search(diagnostic, text, re.I):
        lag = re.search(r"滞后\s*(\d+)\s*阶", text)
        methods.append(("diagnose_time_series", {"lags": int(lag[1])} if lag else {}))

    window = re.search(r"(?:窗口|回看)\s*(?:为)?\s*(\d+)", text)
    if not window:
        window = re.search(r"(\d+)\s*个?(?:交易)?日的?(?:滚动)?窗口", text)
    params: dict[str, JsonValue] = {"window": int(window[1])} if window else {}
    if re.search(r"自回归|(?<![A-Za-z])AR(?![A-Za-z])|forecast_ar", text, re.I):
        order = re.search(r"(?:自回归|AR)\s*[(（]?\s*(\d+)", text, re.I)
        lags = {"lags": int(order[1])} if order else {}
        methods.append(("forecast_ar", {**params, **lags}))
    if re.search(r"GARCH|波动率预测|预测波动率|forecast_volatility", text, re.I):
        variance = params.copy()
        if confidence := re.search(r"(\d+(?:\.\d+)?)\s*[%％]\s*(?:高斯)?\s*VaR", text, re.I):
            variance["confidence"] = float(confidence[1]) / 100
        if refit := re.search(r"每\s*(\d+)\s*个?(?:交易)?日重估", text):
            variance["refit_every"] = int(refit[1])
        if decay := re.search(r"衰减(?:系数)?\s*(?:为)?\s*(0\.\d+)", text):
            variance["decay"] = float(decay[1])
        methods.append(("forecast_volatility", variance))
    if re.search(r"协整|误差修正|test_cointegration", text, re.I):
        if len(universe) != 2:
            raise ValueError("协整需明确指定两只股票，第一只为默认被解释变量")
        directions = universe if re.search("双向|两个方向|互换", text) else universe[:1]
        methods.extend(("test_cointegration", {"dependent": key}) for key in directions)
    return methods


def _group_caps(text: str) -> list[dict]:
    """Extract only explicit, exchange-qualified baskets from an offline question.

    Args:
        text: Allocation question containing zero or more joint percentage limits.

    Returns:
        Lists of group members and their limits in decimal units.
    """
    ticker = r"\d{6}\.(?:SH|SZ)"
    basket = rf"({ticker}(?:\s*(?:、|和|与|及)\s*{ticker})+)"
    bound = r"\s*(?:两只|这组)?合计(?:权重)?(?:上限|不超过|不得超过)?\s*(\d+(?:\.\d+)?)\s*[%％]"
    groups = [
        {"symbols": re.findall(ticker, names), "cap": float(cap) / 100}
        for names, cap in re.findall(basket + bound, text.upper())
    ]
    if len(groups) != len(re.findall("合计|合并上限|分组上限|行业上限", text)):
        raise ValueError("分组上限请明确列出代码，例如「600036.SH 与 601318.SH 合计上限25%」")
    return groups


def _allocation_steps(text: str) -> list[Method]:
    """Parse simple decimal bounds, a return floor and rolling portfolio settings.

    Args:
        text: Offline allocation question. Joint basket caps require explicit codes.

    Returns:
        Bounded allocation calls or an empty list for a different objective.
    """
    static = r"均值[－\-—]?(?:方差|风险)|有效前沿|efficient_frontier|optimize_mean_variance"
    if not ROLLING_QUESTION.search(text) and not re.search(static, text):
        return []
    params: dict[str, JsonValue] = {}
    number = r"\s*(?:为|是|=)?\s*(\d+(?:\.\d+)?)"
    if lower := re.search(r"单股(?:权重)?下限" + number + "[%％]", text):
        params["min_weight"] = float(lower[1]) / 100
    if baskets := _group_caps(text):
        params["group_caps"] = baskets
    if risk := re.search(r"风险厌恶(?:系数)?" + number, text):
        params["risk_aversion"] = float(risk[1])
    if re.search(r"滚动|rolling_allocation", text):
        frequency = r"每\s*(\d+)\s*个?(?:交易)?日调仓"
        cost_pattern = r"(?:费用|成本|买卖各)" + number + r"\s*(?:bp|基点)"
        intervals = re.findall(frequency, text)
        if len(intervals) > 1:
            pairs = re.findall(frequency + r"[^，。；]{0,10}?" + cost_pattern, text, re.I)
            if len(pairs) != len(intervals):
                raise ValueError("多个调仓情景请分别给出费用，例如「每21日调仓成本10bp」")
            return [
                (
                    "rolling_allocation",
                    {**params, "rebalance_days": int(days), "cost_bps": float(cost)},
                )
                for days, cost in pairs
            ]
        if intervals:
            params["rebalance_days"] = int(intervals[0])
        if cost := re.search(cost_pattern, text, re.I):
            params["cost_bps"] = float(cost[1])
        return [("rolling_allocation", params)]

    methods: list[Method] = []
    if re.search(r"有效前沿|efficient_frontier", text):
        grid = {key: value for key, value in params.items() if key != "risk_aversion"}
        if points := re.search(r"(\d+)\s*点有效前沿", text):
            grid["points"] = int(points[1])
        methods.append(("efficient_frontier", grid))
    floor = r"(?:目标收益|年化收益|预期收益|年化算术均值)率?(?:下限|至少|不低于)?"
    target = re.search(floor + number + "[%％]", text)
    if target:
        if re.search("无收益门槛|无门槛|无收益下限", text):
            methods.append(("optimize_mean_variance", params.copy()))
        params["target_return"] = float(target[1]) / 100
    if target or not methods or re.search(r"最小方差|优化|optimize_mean_variance", text):
        methods.append(("optimize_mean_variance", params))
    return methods


def market_steps(text: str, universe: list[str]) -> list[Method]:
    """Route recognized offline questions through the same registered Agent surface.

    Args:
        text: Free-text request for a named method.
        universe: Frozen list of exchange-qualified symbols.

    Returns:
        Tool names and non-host inputs. An empty list preserves legacy routing.
    """
    return _tree_steps(text) or _series_steps(text, universe) or _allocation_steps(text)
