"""Format reviewed numerical results as Markdown tables with evidence references."""

from __future__ import annotations

import math
import re


LABELS = {
    "total_return": "累计收益",
    "min_variance": "最小方差",
    "equal_weight": "等权",
    "annual_return": "年化收益",
    "ann_vol": "年化波动率",
    "max_drawdown": "最大回撤",
    "sharpe": "夏普比率",
    "calmar": "卡玛比率",
    "benchmark_return": "基准收益",
    "excess_return": "相对基准收益差",
    "cost_total": "累计费用率",
    "n_days": "评分日数",
    "n_trades": "交易次数",
    "turnover_total": "累计换手",
    "n_symbols": "证券数",
    "n_rows": "观测行数",
    "missing_cells": "缺失单元格数",
    "missing_adj_close": "缺失复权收盘价数",
    "missing_ingestion_timestamps": "缺失入库时间数",
    "weight_hhi": "权重集中度（HHI）",
    "mean_pair_correlation": "平均两两相关系数",
    "start": "起始日",
    "end": "截止日",
    "accuracy": "准确率",
    "ic": "平均 IC",
    "rank_ic": "平均秩 IC",
    "spread": "高低组收益差",
    "did": "双重差分估计值",
    "std_error": "稳健标准误",
    "p_value": "双侧 p 值",
    "n_obs": "观测数",
    "n_events": "纳入事件",
    "n_candidates": "候选事件",
    "mean_car": "平均累计异常收益",
    "median_car": "累计异常收益中位数",
    "positive_folds": "正收益时间段数",
    "worst_20d_return": "最差连续 20 日收益",
    "sensitivity_n": "参数组数",
    "sensitivity_min_return": "参数组最低收益",
    "sensitivity_max_return": "参数组最高收益",
    "cost_scenarios_n": "成本情景数",
    "cost_scenarios_min_return": "成本情景最低收益",
    "cost_scenarios_max_return": "成本情景最高收益",
    "median_return": "个股收益中位数",
    "advancing": "上涨家数",
    "cagr": "年化收益",
    "baseline_accuracy": "基准准确率",
    "baseline_f1": "基准 F1",
    "auc": "AUC",
    "f1": "F1",
    "n_folds": "时间折数",
    "n_samples": "有效样本",
    "latest_proba_up": "最新上涨概率估计",
    "annual_volatility": "年化波动率",
    "var_95": "单日 95% VaR",
    "cvar_95": "单日 95% CVaR",
    "comparison_n": "比较组数",
    "comparison_min_return": "最低累计收益",
    "comparison_max_return": "最高累计收益",
    "train_days": "训练日数",
    "oos_days": "样本外交易日数",
    "max_weight": "最大单股权重",
    "treated_pre": "处理组干预前日均收益",
    "treated_post": "处理组干预后日均收益",
    "control_pre": "对照组干预前日均收益",
    "control_post": "对照组干预后日均收益",
    "n_treated": "处理组证券数",
    "n_control": "对照组证券数",
    "pre_days": "干预前交易日数",
    "post_days": "干预后交易日数",
    "did_hac_std_error": "日收益差 HAC 标准误",
    "did_hac_p_value": "日收益差 HAC 双侧 p 值",
    "hac_lags": "HAC 滞后阶数",
    "pretrend_slope": "干预前收益差趋势斜率（每交易日）",
    "pretrend_std_error": "趋势斜率标准误",
    "pretrend_p_value": "干预前趋势检验 p 值",
    "placebo_date": "时间安慰剂分界日",
    "placebo_did": "干预前安慰剂 DID",
    "placebo_std_error": "安慰剂标准误",
    "placebo_p_value": "安慰剂双侧 p 值",
    "permutation_count": "标签置换总数",
    "permutation_extreme_count": "绝对效应不小于观测值的组数",
    "permutation_share": "双侧置换占比",
    "largest_contributor": "最大风险贡献标的",
    "largest_risk_share": "最大风险贡献占比",
}
RATES = (
    "_return", "_drawdown", "ann_vol", "_volatility", "cost_total", "accuracy",
    "cagr", "latest_proba_up", "var_95", "spread", "_car", "_risk_share",
    "_weight", "_risk_contribution", "permutation_share",
)


def _measure(key: str, value: object) -> str:
    """Format a stored metric without rounding a small nonzero value to zero.

    Args:
        key: Metric name, including any strategy or factor prefix.
        value: Scalar metric in the tool's original units.

    Returns:
        A Markdown cell with decimal or percentage units.
    """
    if value is None:
        return "未定义"
    if isinstance(value, float):
        if key == "spread" or re.search(r"group_\d+$", key):
            return f"{value:.4%}" if not value or abs(value) >= 1e-6 else f"{value * 100:.3g}%"
        if key.endswith(RATES):
            return f"{value:.2%}" if not value or abs(value) >= 0.001 else f"{value * 100:.3g}%"
        return f"{value:.4f}" if not value or abs(value) >= 0.0001 else f"{value:.4g}"
    return str(value).replace("|", "｜").replace("\n", " ")


def _label(key: str) -> str:
    """Localize known metrics and deterministic strategy identifiers.

    Args:
        key: A metric key, signal identifier or scenario name.

    Returns:
        A Chinese label, preserving unknown identifiers verbatim.
    """
    if key in LABELS:
        return LABELS[key]
    if key == "Buy_and_hold":
        return "买入持有"
    if match := re.fullmatch(r"MA_(\d+)_(\d+)", key):
        return f"{match[1]}/{match[2]} 双均线"
    if match := re.fullmatch(r"Momentum_(\d+)", key):
        return f"{match[1]} 日动量"
    if match := re.fullmatch(r"cost_([\d.]+)x", key):
        return f"{float(match[1]):g} 倍成本"
    if match := re.fullmatch(r"group_(\d+)", key):
        return f"第 {match[1]} 组"
    if key.endswith("_risk_share"):
        return f"{key.removesuffix('_risk_share')} · 波动风险贡献占比"
    if key.endswith("_risk_contribution"):
        return f"{key.removesuffix('_risk_contribution')} · 年化波动贡献"
    for suffix in ("total_return", "max_drawdown", "ann_vol", "turnover_total"):
        if key.endswith("_" + suffix):
            return f"{_label(key.removesuffix('_' + suffix))} · {LABELS[suffix]}"
    return key


def metric_text(item: dict, key: str) -> str:
    """Format one observed result for a headline or follow-up citation.

    Args:
        item: Reviewed tool summary with metrics and method details.
        key: Existing non-null metric key.

    Returns:
        A labeled value in the same units as the underlying report.
    """
    value = item["metrics"][key]
    if item["tool"] == "execute_python":
        return f"{key} {value}"

    labels = [item.get("industry")]
    if strategy := item.get("strategy_label"):
        labels.append(_label(strategy))
    if horizon := item.get("parameters", {}).get("horizon"):
        labels.append(f"{horizon} 日")
    labels.append(f"{_label(key)} {_measure(key, value)}")
    return " · ".join(label for label in labels if label)


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """Build a Markdown table with right-aligned numeric columns.

    Args:
        headers: Display labels in column order.
        rows: Formatted cells in the same order, one list per observation.

    Returns:
        Table lines separated from any subsequent paragraph by a blank line.
    """
    alignment = ["---"] + ["---:"] * (len(headers) - 1)
    return ["| " + " | ".join(row) + " |" for row in [headers, alignment, *rows]] + [""]


def _cells(metrics: dict, keys: tuple[str, ...], prefix: str = "") -> list[str]:
    return [_measure(key, metrics.get(prefix + key)) for key in keys]


def _factor_tables(item: dict) -> list[str]:
    """Align correlation tests and gross quantile returns by horizon and factor.

    Args:
        item: Single-factor or aligned comparison result, including legacy scalar horizons.

    Returns:
        Markdown lines preserving each window, group and available test statistic.
    """
    metrics = item["metrics"]
    params = item["provenance"]["parameters"]
    names = {"momentum": "动量", "low_volatility": "低波动", "composite": "等权复合"}
    horizons = params.get("horizons")
    factors = [params["factor"]] if "factor" in params else names
    groups = sorted({int(match[1]) for key in metrics if (match := re.search(r"group_(\d+)$", key))})
    correlations = []
    returns = []
    for horizon in sorted(horizons or [params["horizon"]]):
        for factor in factors:
            prefix = "" if "factor" in params else f"{factor}_"
            if horizons:
                prefix += f"{horizon}d_"
            if prefix + "ic" not in metrics:
                continue
            label = [f"{horizon} 日", names[factor]]
            count = metrics.get(prefix + "n_days", metrics.get("n_days"))
            row = [*label, str(count), *_cells(metrics, ("ic", "rank_ic"), prefix)]
            if horizons:
                row.extend(_cells(metrics, ("nw_lags", "ic_nw_t"), prefix))
            correlations.append(row)
            keys = tuple(f"group_{number}" for number in groups) + ("spread",)
            returns.append(label + _cells(metrics, keys, prefix))

    tests = ["NW 滞后", "IC 均值 t 值"] if horizons else []
    group_labels = [f"第 {number} 组" for number in groups]
    method = "期限指未来交易日数。IC 为因子与后续收益的截面相关系数，Rank IC 使用截面排名。"
    if horizons:
        method = item["summary"].rstrip("。") + "。"
    return [
        f"### 因子检验 · 回看 {params['lookback']} 个交易日",
        "",
        method,
        "",
        *_table(["期限", "因子", "有效日", "平均 IC", "平均 Rank IC", *tests], correlations),
        "**分组毛收益**　按因子值从低到高分组，末列为最高组减最低组，未扣交易费用。",
        "",
        *_table(["期限", "因子", *group_labels, "高减低"], returns),
    ]


def _prediction_table(items: list[dict]) -> list[str]:
    """Combine training and independent scoring only when their evidence matches.

    Args:
        items: Successful training and scoring calls in task order.

    Returns:
        One row per horizon plus any independent or nonmatching re-evaluation.
    """
    trained = {
        ref["id"]: item
        for item in items if item["tool"] == "train_predictor"
        for ref in item["artifacts"] if ref["type"] == "predictions"
    }
    rows = []
    verified = []
    boundaries = []
    comparisons = []
    keys = (
        "n_folds", "n_samples", "auc", "f1", "baseline_f1",
        "accuracy", "baseline_accuracy", "latest_proba_up",
    )
    for item in items:
        source = item["provenance"]
        params = source["parameters"]
        horizon = params.get("horizon", source.get("horizon"))
        label = f"{horizon} 日" if horizon else "未标期限"
        for fold in source.get("fold_boundaries", []):
            boundaries.append([
                label, str(fold["fold"]), fold["train_start"], fold["train_end"],
                fold["label_end"], fold["test_start"], fold["test_end"], str(fold["purged"]),
            ])
        if item["tool"] == "evaluate_predictor":
            original = trained.get(params["artifact_id"])
            if original and item["metrics"].items() <= original["metrics"].items():
                verified.append(label)
                continue
            label += "复核"
        scores = item["metrics"]
        if all(scores.get(key) is not None for key in ("auc", "accuracy", "baseline_accuracy")):
            auc_gap = scores["auc"] - 0.5
            accuracy_gap = scores["accuracy"] - scores["baseline_accuracy"]
            comparisons.append(
                f"- {label}的 AUC 与 0.5 之差为 {auc_gap:+.4f}，"
                f"准确率与训练集多数类基准之差为 {accuracy_gap * 100:+.2f} 个百分点。"
            )
        rows.append([label, *_cells(item["metrics"], keys)])

    headers = ["期限", "折数", "样本数", "AUC", "F1", "基准 F1", "准确率", "基准准确率", "最新上涨概率"]
    lines = [
        "### 量价逻辑回归 · 样本外预测",
        "",
        "采用扩张窗口。未来相应交易日的复权收盘价高于当日记为上涨，预测概率达到 50% 判涨。"
        "基准取各折训练集的多数类别。",
        "",
        *_table(headers, rows),
    ]
    if verified:
        lines.extend([f"{'、'.join(verified)}的样本外指标均已从预测明细复算，结果一致。", ""])
    if comparisons:
        lines.extend([*comparisons, ""])
    if boundaries:
        fields = ["期限", "折", "训练起日", "训练末日", "标签兑现末日", "测试起日", "测试末日", "剔除数"]
        lines.extend([
            "#### 逐折时间边界",
            "",
            "每折只保留标签在测试起日前已兑现的训练样本。剔除数为未满足此条件的候选样本数。",
            "",
            *_table(fields, boundaries),
        ])
    return lines


def _did_tables(item: dict) -> list[str]:
    """Report the balanced stock-panel model and diagnostics in basis points.

    Args:
        item: Daily return DID with specified symbols and an intervention date.

    Returns:
        Group means, uncertainty, trend and placebo tests, and available permutations.
    """
    metrics = item["metrics"]
    params = item["provenance"]["parameters"]

    def basis_points(key: str) -> str:
        value = metrics[key]
        return _measure("bp", value * 10_000 if value is not None else None)

    means = [
        [name, str(metrics[f"n_{group}"]), basis_points(f"{group}_pre"), basis_points(f"{group}_post")]
        for group, name in (("treated", "处理组"), ("control", "对照组"))
    ]
    tests = [
        ("股票日 HC1", "did", "std_error", "p_value"),
        (f"日均组间差 HAC（滞后 {metrics['hac_lags']} 日）", "did", "did_hac_std_error", "did_hac_p_value"),
        ("干预前趋势（基点/交易日）", "pretrend_slope", "pretrend_std_error", "pretrend_p_value"),
        (f"时间安慰剂（{metrics['placebo_date']}）", "placebo_did", "placebo_std_error", "placebo_p_value"),
    ]
    results = [
        [name, basis_points(estimate), basis_points(error), _measure(p, metrics[p])]
        for name, estimate, error, p in tests
    ]
    before = f"干预前日均（{metrics['pre_days']} 日）"
    after = f"干预后日均（{metrics['post_days']} 日）"
    lines = [
        "### 双重差分与安慰剂检验",
        "",
        f"处理组为 {'、'.join(params['treated_symbols'])}，其余为对照组。"
        f"自 {params['intervention_date']} 起计入干预后，共 {metrics['n_obs']} 条股票日观测。",
        "",
        "各组等权。日简单收益与标准误均以基点计（1 基点 = 0.01%），前趋势按每交易日计。",
        "",
        *_table(["分组", "证券数", before, after], means),
        *_table(["检验", "估计值", "标准误", "双侧 p 值"], results),
    ]
    if "permutation_count" in metrics:
        lines.extend([
            f"同规模标签置换中，{metrics['permutation_extreme_count']} / {metrics['permutation_count']} 组"
            f"的绝对效应不小于观测值，占 **{metrics['permutation_share']:.2%}**。",
            "",
        ])
    return lines


def _portfolio_tables(item: dict) -> list[str]:
    """Separate portfolio performance from constituent volatility contributions.

    Args:
        item: Daily risk attribution or one-time minimum-variance allocation.

    Returns:
        Evaluation periods, policy, and all available portfolio and constituent metrics.
    """
    source = item["provenance"]
    metrics = item["metrics"]
    weights = source["portfolio_weights"]
    is_allocation = item["tool"] == "evaluate_allocation"
    if is_allocation:
        variants = (("min_variance_", "最小方差"), ("equal_weight_", "等权"))
        keys = ("total_return", "max_drawdown", "ann_vol")
        rows = [[name, *_cells(metrics, keys, prefix)] for prefix, name in variants]
        lines = [
            "### 组合配置 · 样本外表现",
            "",
            f"训练期 {source['train_start']} 至 {source['train_end']}（{metrics['train_days']} 日）。"
            f"对 {metrics['n_symbols']} 只股票仅估计一次最小方差权重，非负满仓，"
            f"单股上限 {source['parameters']['max_weight']:.2%}，实际最高权重 {metrics['max_weight']:.2%}。",
            "",
            f"样本外 {source['oos_start']} 至 {source['oos_end']}（{metrics['oos_days']} 日）。"
            "两组按日恢复冻结目标权重，以毛收益比较。",
            "",
            *_table(["组合", "累计毛收益", "最大回撤", "年化波动率"], rows),
        ]
        headers = ["证券", "最小方差权重", "风险贡献占比", "等权权重", "等权风险贡献占比"]
    else:
        policy = "固定权重" if source["parameters"].get("weights") else "等权"
        lines = [
            f"### {policy}组合 · 年化波动率归因",
            "",
            f"{source['common_start']} 至 {source['common_end']} 共 {metrics['n_days']} 个共同收益日。"
            f"年化波动率 **{metrics['annual_volatility']:.2%}**，贡献最大的是 "
            f"{metrics['largest_contributor']}（{metrics['largest_risk_share']:.2%}）。",
            "",
        ]
        headers = ["证券", "目标权重", "年化波动贡献", "风险贡献占比"]

    if len(weights) > 10:
        return lines + ["完整分股风险贡献见归因明细附件。", ""]
    constituents = []
    for symbol, weight in weights.items():
        share = metrics[f"{symbol}_risk_share"]
        row = [symbol, f"{weight:.2%}"]
        if is_allocation:
            control = metrics[f"equal_weight_{symbol}_risk_share"]
            row.extend([f"{share:.2%}", f"{1 / len(weights):.2%}", f"{control:.2%}"])
        else:
            contribution = metrics[f"{symbol}_risk_contribution"]
            row.extend([f"{contribution:.2%}", f"{share:.2%}"])
        constituents.append(row)
    return lines + _table(headers, constituents)


def _strategy_tables(items: list[dict]) -> list[str]:
    """Stack comparable industry and strategy rows under shared trading assumptions.

    Args:
        items: Strategy comparisons with per-variant metrics.

    Returns:
        Net performance and within-industry return ranges.
    """
    rows = []
    spreads = []
    keys = ("total_return", "max_drawdown", "ann_vol", "turnover_total")
    for item in items:
        industry = item["industry"] or "本样本"
        metrics = item["metrics"]
        for key in metrics:
            if key.endswith("_total_return"):
                strategy = key.removesuffix("_total_return")
                rows.append([industry, _label(strategy), *_cells(metrics, keys, strategy + "_")])
        spread = metrics["comparison_max_return"] - metrics["comparison_min_return"]
        spreads.append(f"{industry} {spread * 100:.2f} 个百分点")
    return [
        "### 策略费后表现",
        "",
        "各样本内最高与最低累计收益之差为" + "，".join(spreads) + "。",
        "",
        *_table(["样本", "策略", "累计收益", "最大回撤", "年化波动率", "累计换手（倍）"], rows),
    ]


def _cost_table(items: list[dict]) -> list[str]:
    """Compare cost scenarios, retaining both performance and drawdown for every grid point.

    Args:
        items: Cost tests with the same set of multipliers.

    Returns:
        One row per strategy with the highest-minus-lowest cost return difference.
    """
    levels = sorted(items[0]["provenance"]["parameters"]["cost_multipliers"])
    headers = ["样本", "策略", *(f"{level:g} 倍" for level in levels), "收益变化", "回撤变化"]
    rows = []
    changes: dict[str, list[tuple[float, str]]] = {"累计收益": [], "最大回撤": []}
    for item in items:
        metrics = item["metrics"]
        row = [item["industry"] or "本样本", _label(item["provenance"]["strategy_label"])]
        for level in levels:
            values = _cells(metrics, ("total_return", "max_drawdown"), f"cost_{level}x_")
            row.append(" / ".join(values))
        for key, observations in zip(("total_return", "max_drawdown"), changes.values()):
            delta = metrics[f"cost_{levels[-1]}x_{key}"] - metrics[f"cost_{levels[0]}x_{key}"]
            observations.append((delta, f"{row[0]} · {row[1]}"))
            row.append(f"{delta * 100:+.2f}")
        rows.append(row)
    findings = []
    for label, observations in changes.items():
        if len(observations) < 2:
            continue
        largest = max(abs(change) for change, _ in observations)
        leaders = "、".join(name for change, name in observations if abs(change) == largest)
        findings.append(f"{label}变化幅度最大的是 **{leaders}**（{largest * 100:.2f} 个百分点）。")
    return [
        "### 交易成本冲击",
        "",
        f"各档列示 **累计收益 / 最大回撤**。变化按 {levels[-1]:g} 倍减 {levels[0]:g} 倍计算，单位为百分点。",
        "",
        *_table(headers, rows),
        *findings,
        "",
    ]


def _result_lines(item: dict) -> list[str]:
    """Render a single study, preserving full precision for custom analysis.

    Args:
        item: Successful result with optional industry label.

    Returns:
        The method-specific section or a complete generic metric table.
    """
    tool = item["tool"]
    metrics = item["metrics"]
    source = item["provenance"]
    if tool in {"analyze_factor", "compare_factors"}:
        return _factor_tables(item)
    if tool in {"risk_attribution", "evaluate_allocation"}:
        return _portfolio_tables(item)
    if tool == "estimate_did" and "n_treated" in metrics and source["parameters"].get("treated_symbols"):
        return _did_tables(item)

    label = f"{item['industry']} · " if item["industry"] else ""
    title = item["summary"]
    if tool == "execute_python" and source.get("independent_verification", {}).get("status") == "passed":
        title = "自定义研究结果（已通过独立复算）"
    lines = [f"### {label}{title}", ""]
    if "excess_return" in metrics:
        spread = metrics["excess_return"] * 100
        relation = "高于" if spread > 0 else "低于"
        conclusion = f"策略累计收益{relation}费后持有基准 **{abs(spread):.2f} 个百分点**。"
        if abs(spread) < 0.005:
            conclusion = "策略累计收益与费后持有基准相差不到 0.005 个百分点。"
        lines.extend([conclusion, ""])
    if metrics:
        rows = []
        for key, value in metrics.items():
            if tool == "execute_python":
                rows.append([key, str(value)])
            else:
                rows.append([_label(key), _measure(key, value)])
        lines.extend(_table(["指标", "结果"], rows))
    return lines


def render_sections(tasks: list[dict]) -> list[str]:
    """Group repeated calls into comparable tables and retain every source citation.

    Args:
        tasks: The reviewed tasks, in reporting order.

    Returns:
        Markdown sections with each task and contributing tool listed once.
    """
    lines = []
    groups: dict[tuple, list[dict]] = {}
    citations = []
    for task in tasks:
        results = [item for item in task["results"] if item["status"] == "success"]
        for item in results:
            tool = item["tool"]
            source = item["provenance"]
            if task["objective"] == "prepare":
                if tool == "select_industry":
                    codes = "、".join(source["universe"])
                    lines.extend([f"**{task['industry']}样本**　{item['summary']}。{codes}", ""])
                continue
            key = ("single", len(groups))
            if tool in {"train_predictor", "evaluate_predictor"}:
                key = ("prediction", item["task_id"])
            if tool == "compare_strategies" and any(k.endswith("_ann_vol") for k in item["metrics"]):
                key = (tool,)
            if tool == "transaction_cost_test":
                levels = tuple(sorted(source["parameters"]["cost_multipliers"]))
                if all(f"cost_{level}x_total_return" in item["metrics"] for level in levels):
                    key = (tool, levels)
            groups.setdefault(key, []).append({**item, "industry": task.get("industry")})

        if results:
            calls = dict.fromkeys(f"`{item['task_id']}` · `{item['tool']}`" for item in results)
            label = f"{task['industry']}　" if task.get("industry") else ""
            citations.append(f"- {label}" + "，".join(calls))

    renderers = {
        "prediction": _prediction_table,
        "compare_strategies": _strategy_tables,
        "transaction_cost_test": _cost_table,
    }
    for key, items in groups.items():
        renderer = renderers.get(key[0])
        lines.extend(renderer(items) if renderer else _result_lines(items[0]))
    return [*lines, "### 证据引用", "", *citations, ""]


def allocation_comparison(evidence: dict[int | None, list[dict]]) -> list[str]:
    """Compare each frozen allocation only with its own held-out control.

    Args:
        evidence: Reviewed summaries by study number, or None for a single run.

    Returns:
        Volatility directions and differences in percentage points, before tables.
    """
    lines: list[str] = []
    for number, items in evidence.items():
        for item in items:
            if item["tool"] != "evaluate_allocation":
                continue
            metrics = item["metrics"]
            optimized = metrics["min_variance_ann_vol"]
            equal = metrics["equal_weight_ann_vol"]
            cap = item["parameters"]["max_weight"] * 100
            labels = [f"研究 {number}"] if number is not None else []
            if item.get("industry"):
                labels.append(item["industry"])
            labels.append(f"单股上限 {cap:g}%")
            delta = (optimized - equal) * 100
            precision = 2
            if delta == 0:
                comparison = "与等权组合持平，差值为 0 个百分点"
            else:
                direction = "高于" if delta > 0 else "低于"
                # Display enough decimals to reconcile the shown gap with both
                # rounded endpoints, especially when an advantage changes sign.
                precision = max(2, -math.floor(math.log10(abs(delta))))
                for decimals in range(precision, precision + 4):
                    shown = round(optimized * 100, decimals) - round(equal * 100, decimals)
                    if round(shown, decimals) == round(delta, decimals):
                        precision = decimals
                        break
                gap = f"{abs(delta):.{precision}f}".rstrip("0").rstrip(".")
                comparison = f"{direction}等权组合的 {equal:.{precision}%}，相差 **{gap} 个百分点**"
            lines.append(
                f"- **{' · '.join(labels)}**，最小方差组合为 {optimized:.{precision}%}，{comparison}。"
            )
    if not lines:
        return []
    return ["### 样本外年化波动率", "", *lines, ""]


def comparison_overview(evidence: dict[int, list[dict]]) -> list[str]:
    """Compare key results without pooling different studies or task identifiers.

    Args:
        evidence: Successful tool summaries keyed by within-conversation study number.

    Returns:
        Markdown tables grouped by measurement type and labeled by source study.
    """
    allocations = []
    predictions = []
    forecast_runs: dict[tuple, list[dict]] = {}
    differences = []
    strategies = []
    for number, items in evidence.items():
        label = f"研究 {number}"
        for item in items:
            metrics = item["metrics"]
            params = item["parameters"]
            tool = item["tool"]
            if tool == "evaluate_allocation":
                keys = ("total_return", "ann_vol", "max_drawdown")
                for prefix, name in (("min_variance_", "最小方差"), ("equal_weight_", "等权")):
                    cap = f'{params["max_weight"] * 100:g}%' if prefix == "min_variance_" else "—"
                    allocations.append([
                        label, name, cap, item["oos_start"], *_cells(metrics, keys, prefix),
                    ])
            elif tool == "train_predictor":
                delta = metrics["accuracy"] - metrics["baseline_accuracy"]
                sample = (item.get("dataset_id"), params["horizon"])
                forecast_runs.setdefault(sample, []).append(metrics)
                predictions.append([
                    label, f'{params["horizon"]} 日', *_cells(metrics, ("auc", "f1", "accuracy")),
                    _measure("accuracy", metrics["baseline_accuracy"]), f"{delta * 100:+.2f}",
                ])
            elif tool == "estimate_did" and "did_hac_p_value" in metrics:
                keys = ("did_hac_p_value", "pretrend_p_value", "placebo_p_value")
                differences.append([
                    label, params["intervention_date"], f'{metrics["did"] * 10000:+.3f}',
                    *_cells(metrics, keys),
                ])
            elif tool in {"compare_strategies", "backtest_strategy", "evaluate_strategy"}:
                keys = ("total_return", "max_drawdown", "ann_vol")
                for key in metrics:
                    if key != "total_return" and not re.fullmatch(
                        r"(?:MA_\d+_\d+|Momentum_\d+|Buy_and_hold)_total_return", key
                    ):
                        continue
                    prefix = key.removesuffix("total_return")
                    signal = prefix.rstrip("_") or item.get("strategy_label", "策略")
                    strategies.append([
                        label, item["industry"] or "全样本", _label(signal),
                        f'{params["execution"]["slippage"] * 10000:g}',
                        *_cells(metrics, keys, prefix),
                    ])

    tables = [
        ("样本外配置", ["来源", "组合", "上限", "样本外起点", "毛收益", "年化波动", "最大回撤"], allocations),
        ("分类表现", ["来源", "期限", "AUC", "F1", "准确率", "多数类基准", "差值（百分点）"], predictions),
        ("模拟干预", ["来源", "干预日", "DID（基点）", "HAC p 值", "前趋势 p 值", "安慰剂 p 值"], differences),
        ("费后策略", ["来源", "样本", "策略", "滑点（基点）", "累计收益", "最大回撤", "年化波动"], strategies),
    ]
    lines = []
    if predictions:
        wins = sum(
            metrics["accuracy"] > metrics["baseline_accuracy"]
            for group in forecast_runs.values() for metrics in group
        )
        lines.extend([
            f"在 {len(predictions)} 组样本外预测中，{wins} 组的准确率高于训练集多数类基准。"
            "不同期限的标签可能重叠，重复评估同一数据不能当作独立验证。",
            "",
        ])
        for (dataset, horizon), scores in forecast_runs.items():
            if dataset and len(scores) > 1:
                agreement = "一致" if all(row == scores[0] for row in scores) else "存在差异"
                lines.extend([f"同一行情快照下，{horizon} 日预测的各次评分{agreement}。", ""])
    for heading, headers, rows in tables:
        if rows:
            lines.extend([f"### {heading}", "", *_table(headers, rows)])
    return lines
