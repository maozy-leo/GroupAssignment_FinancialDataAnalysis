"""Evidence checks and Markdown reports over bounded research summaries."""

from __future__ import annotations

import math
import re
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field

from research_tools import Plan
from research_tools.contracts import StrictModel
from workspace.artifacts import ArtifactContext

from .design import Scope
from .model import Model
from .review import _review_event, _review_prediction


class ReviewDecision(StrictModel):
    """Extra experiments may only strengthen the original design, never tune it."""

    note: str = Field(min_length=1, max_length=500)
    approved: bool
    supplement: Literal["costs", "sensitivity", "risk"] | None = None


class Commentary(StrictModel):
    """Optional qualitative explanation. All figures come from stored evidence."""

    text: str = Field(min_length=1, max_length=1200)


LABELS = {
    "total_return": "累计收益",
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
}
RATES = (
    "_return", "_drawdown", "ann_vol", "_volatility", "cost_total", "accuracy",
    "cagr", "latest_proba_up", "var_95", "spread", "_car", "_risk_share",
)


def _method_details(result: dict) -> dict:
    """Expose actual signal settings, observation dates and data quality to the reviewer.

    Args:
        result: Serialized successful tool result.

    Returns:
        Bounded provenance without table contents, artifacts or execution logs.
    """
    source = result["provenance"]
    parameters = {
        key: value for key, value in source.get("parameters", {}).items()
        if value is not None and key not in {"dataset_id", "artifact_id"}
    }
    # Shared L2 schemas have defaults for both signals. Keep only active windows.
    if "strategies" in parameters:
        parameters["strategies"] = [dict(spec) for spec in parameters["strategies"]]
    for spec in parameters.get("strategies", [parameters]):
        if "strategy" not in spec:
            continue
        keys = {
            "moving_average_cross": ("fast", "slow"),
            "momentum": ("lookback",),
            "buy_and_hold": (),
        }[spec["strategy"]]
        spec["parameters"] = {key: spec["parameters"][key] for key in keys}
    fields = (
        "dataset_id", "evaluation_start", "evaluation_end", "common_start", "common_end",
        "common_days", "strategy_label", "missing_by_column", "portfolio_weights",
        "tests_passed", "assertions_run", "csv_rows",
    )
    return {"parameters": parameters, **{key: source[key] for key in fields if key in source}}


def summaries(tasks: list[dict]) -> list[dict]:
    """Build model context without materializing any of the underlying tables.

    Args:
        tasks: Recorded DAG nodes for this exchange.

    Returns:
        Goals, method settings, observation scope, summary measurements and warnings.
    """
    return [
        {
            "goal": task["goal"],
            "task_id": item["task_id"],
            "tool": item["tool"],
            "summary": item["summary"],
            **_method_details(item),
            "metrics": item["metrics"],
            "warnings": item["warnings"],
        }
        for task in tasks for item in task["results"] if item["status"] == "success"
    ]


def _check_ledger(frame: pd.DataFrame, metrics: dict) -> None:
    """Recompute daily NAV, drawdown and dates independently of the backtest.

    Args:
        frame: Ordered daily ledger [sessions, fields].
        metrics: Tool's reported scalar measurements.

    Returns:
        None. Any inconsistency blocks publication.
    """
    if frame.empty or not frame["date"].is_monotonic_increasing or frame["date"].duplicated().any():
        raise ValueError("净值日期为空、乱序或重复")
    column = "daily_return"
    if "strategy_return" in frame:
        column = "strategy_return"
        if not (frame["signal_date"] < frame["date"]).all() or (frame["cost"] < 0).any():
            raise ValueError("信号时序或交易成本不合法")
    wealth = np.cumprod(1 + frame[column].to_numpy(dtype=float))
    losses = wealth / np.maximum.accumulate(np.maximum(wealth, 1)) - 1
    if not np.allclose(wealth, frame["equity"]) or not np.allclose(losses, frame["drawdown"]):
        raise ValueError("独立复算的逐日净值或回撤与账本不一致")
    for field, expected in (("total_return", wealth[-1] - 1), ("max_drawdown", losses.min())):
        if not math.isclose(metrics[field], expected, abs_tol=1e-9):
            raise ValueError(f"{field} 与账本复算结果不符")


def _check_trades(trades: pd.DataFrame, result: dict) -> None:
    """Recompute turnover and directional costs from the per-security executions.

    Args:
        trades: Actual orders [nonzero stock-day transactions, fields].
        result: Serialized backtest settings and aggregate metrics.

    Returns:
        None. A discrepancy blocks approval.
    """
    settings = result["provenance"]["parameters"]["execution"]
    changes = trades["delta"]
    turnover = changes.abs().sum()
    costs = changes.abs() * (settings["commission"] + settings["slippage"])
    costs += (-changes).clip(lower=0) * settings["sell_tax"]
    metrics = result["metrics"]
    if len(changes) != metrics["n_trades"] or changes.eq(0).any():
        raise ValueError("成交明细笔数与汇总不符")
    if not math.isclose(turnover, metrics["turnover_total"], abs_tol=1e-10):
        raise ValueError("逐笔权重变化与累计换手不符")
    if not np.allclose(costs, trades["cost"]) or not math.isclose(
        costs.sum(), metrics["cost_total"], abs_tol=1e-10
    ):
        raise ValueError("逐笔费用复算与回测不符")


def _check_baselines(tasks: list[dict]) -> bool:
    """Reconcile strategies across standalone, comparison and unit-cost calls.

    Args:
        tasks: All completed rounds, potentially covering several industries.

    Returns:
        Whether any matching pair of independent summaries was verified.
    """
    baselines: dict[tuple, tuple[float, float]] = {}
    matched = False
    for task in tasks:
        for item in task["results"]:
            source = item["provenance"]
            inputs = source.get("parameters", {})
            if "execution" not in inputs:
                continue
            key = (
                source["dataset_id"],
                source["evaluation_start"],
                source["evaluation_end"],
                tuple(sorted(inputs["execution"].items())),
            )
            metrics = item["metrics"]
            if item["tool"] == "compare_strategies":
                prefixes = {
                    name.removesuffix("_total_return"): name.removesuffix("total_return")
                    for name in metrics if name.endswith("_total_return")
                }
            elif item["tool"] in {"backtest_strategy", "evaluate_strategy"}:
                prefixes = {source["strategy_label"]: ""}
            elif item["tool"] in {"transaction_cost_test", "stress_test"}:
                if "cost_1.0x_total_return" not in metrics:
                    continue
                prefixes = {source["strategy_label"]: "cost_1.0x_"}
            else:
                continue
            for label, prefix in prefixes.items():
                pair = (metrics[f"{prefix}total_return"], metrics[f"{prefix}max_drawdown"])
                identity = (*key, label)
                if identity in baselines:
                    if not np.allclose(
                        baselines[identity],
                        pair,
                        rtol=1e-9,
                        atol=1e-12,
                    ):
                        raise ValueError(f"{label} 同样本、同费用下的收益或回撤跨任务不一致")
                    matched = True
                baselines[identity] = pair
    return matched


class ReviewerAgent:
    """Hard numerical checks precede optional method and source review."""

    def __init__(self, model: Model) -> None:
        self.model = model


    def review(
        self,
        question: str,
        reply: dict,
        context: ArtifactContext,
    ) -> ReviewDecision:
        """Inspect stored evidence and request a bounded, independent supplement.

        Args:
            question: Research question.
            reply: Current exchange with all rounds.
            context: Grant for exactly these published artifacts.

        Returns:
            Approval, rejection or a new methodological objective.
        """
        scripts = {}
        for ref in reply["artifacts"]:
            context.read_file(ref["id"])
        checks = ["已校验全部产物的 SHA-256 摘要"]
        for task in reply["tasks"]:
            for result in task["results"]:
                refs = {ref["type"]: ref["id"] for ref in result["artifacts"]}
                metrics = result["metrics"]
                method = result["tool"]
                if method in {"event_study", "train_predictor"}:
                    spec = result["provenance"]
                    parameters = spec["parameters"]
                    tables = {
                        ref["type"]: context.read_table(ref["id"])
                        for ref in result["artifacts"] if ref["format"] == "parquet"
                    }
                    if method == "train_predictor":
                        prices = context.read_table(spec["dataset_id"])
                        plan = Plan(
                            mode="predict",
                            start=spec["evaluation_start"],
                            end=spec["evaluation_end"],
                            symbol=prices["symbol"].iat[0],
                            horizon=parameters["horizon"],
                        )
                        checks.append(_review_prediction(plan, prices, tables))
                    else:
                        plan = Plan(
                            mode=f"st_{parameters['direction']}",
                            start=parameters["start"],
                            end=parameters["end"],
                            window=parameters["window"],
                        )
                        checks.append(_review_event(plan, tables))
                if "equity_curve" in refs and "total_return" in metrics:
                    ledger = context.read_table(refs["equity_curve"])
                    _check_ledger(ledger, metrics)
                    checks.append("已复算逐日净值与最大回撤")
                    if "strategy_return" in ledger:
                        _check_trades(context.read_table(refs["trades"]), result)
                        checks.append("已核对信号时序并逐笔复算成交数量、换手和费用")
                if "comparison" in refs and "comparison_equity" in refs:
                    table = context.read_table(refs["comparison"])
                    curves = context.read_table(refs["comparison_equity"])
                    for row in table.itertuples():
                        curve = curves[row.variant]
                        drawdown = curve / curve.cummax().clip(lower=1) - 1
                        for field, observed in (
                            ("total_return", curve.iloc[-1] - 1),
                            ("max_drawdown", drawdown.min()),
                        ):
                            key = f"{row.variant}_{field}"
                            if not np.isclose(observed, getattr(row, field)) or (
                                key in metrics and not np.isclose(observed, metrics[key])
                            ):
                                raise ValueError(f"比较组净值与 {key} 不符")
                    checks.append("已逐组核对期末净值、累计收益与最大回撤")
                if method == "execute_python":
                    source = result["provenance"]
                    if not source["tests_passed"]:
                        raise ValueError("自定义算法缺少有效测试")
                    # Failed revisions remain downloadable, but only review the pair executed.
                    program_refs = {
                        ref["type"]: ref["id"] for ref in result["artifacts"]
                        if ref["format"] == "py"
                    }
                    for role in ("study", "checks"):
                        name = f"{role}_{source['attempts']}"
                        raw, _ = context.read_file(program_refs[name])
                        scripts[f"{result['task_id']}/{name}"] = raw.decode()
                    checks.append(f"Docker 隔离测试通过，实际执行 {source['assertions_run']} 条断言")
                    for name, rows in source["csv_rows"].items():
                        checks.append(f"已校验 {name} 的字段数量和格式，共 {rows} 条数据")
        if _check_baselines(reply["tasks"]):
            checks.append("同一行情快照和执行配置下，各策略基准档的收益及最大回撤跨任务一致")
        reply["review"].extend(
            note for note in dict.fromkeys(checks) if note not in reply["review"]
        )
        decision = self.model.decide(
            "Reviewer",
            "审查研究方法、代码时序、测试有效性与证据是否覆盖问题。禁止调整参数追逐收益。"
            "仅在原问题确实需要时要求补充一项检验。给出具体审查意见。",
            {
                "question": question,
                "evidence": summaries(reply["tasks"]),
                "scripts": scripts,
                "prior_reviews": reply["review"],
            },
            ReviewDecision,
        )
        if decision:
            return decision
        if scripts:
            return ReviewDecision(approved=False, note="自定义代码尚未通过独立方法审查，保留实验文件。")
        completed = {node["objective"] for node in reply["tasks"]}
        if "backtest" in completed and "costs" not in completed and re.search("摩擦|成本翻倍", question):
            return ReviewDecision(approved=False, note="需补充交易成本压力检验", supplement="costs")
        return ReviewDecision(approved=True, note="已核对本轮研究任务和结果引用。")


def _measure(key: str, value: object) -> str:
    if value is None:
        return "未定义"
    if isinstance(value, float):
        return f"{value:.2%}" if key.endswith(RATES) else f"{value:.4f}"
    return str(value).replace("|", "｜").replace("\n", " ")


def _label(key: str) -> str:
    if key in LABELS:
        return LABELS[key]
    if key.endswith("_risk_share"):
        return f"{key.removesuffix('_risk_share')} · 波动风险贡献占比"
    for suffix in ("total_return", "max_drawdown", "ann_vol", "turnover_total"):
        if key.endswith("_" + suffix):
            return f"{key.removesuffix('_' + suffix)} · {LABELS[suffix]}"
    return key


class ReportAgent:
    """Write the numerical report locally and keep optional interpretation separate."""

    def __init__(self, model: Model) -> None:
        self.model = model


    def write(self, question: str, scope: Scope, reply: dict) -> str:
        """Render only reviewed evidence from the current study.

        Args:
            question: Current user request.
            scope: Shared assumptions.
            reply: Reviewed exchange.

        Returns:
            Markdown with metrics, methodology, warnings and evidence identifiers.
        """
        evidence = summaries(reply["tasks"])
        commentary = self.model.decide(
            "Report",
            "仅写两句简洁中文，解释定性结论和局限。表格会另列数字，不要复述。"
            "禁止使用任何阿拉伯数字、日期、证券代码、百分号、链接或买卖建议。"
            "示例用词是均线策略、动量策略、样本期、正收益占比。",
            {"question": question, "evidence": evidence, "review": reply["review"]},
            Commentary,
        )
        lines = ["## 研究结果", ""]
        if commentary and not re.search(r"[0-9<>\[\]]", commentary.text):
            lines.extend([commentary.text, ""])
        if any(task["objective"] != "coverage" for task in reply["tasks"]):
            market = "、".join(scope.universe) or "全市场"
            if scope.industries:
                market = f"{'、'.join(scope.industries)}，各取期初前一交易日市值前 {scope.sample_size} 名"
            if all(task["objective"] == "event" for task in reply["tasks"]):
                market = "全市场"
            lines.extend([f"**{market}**　{scope.start} 至 {scope.end}", ""])
        strategies = {
            "backtest_strategy", "compare_strategies", "evaluate_strategy",
            "transaction_cost_test", "stress_test", "parameter_sensitivity",
        }
        if any(item["tool"] in strategies for item in evidence):
            lines.extend([
                f"佣金 {scope.commission:.3%}，滑点 {scope.slippage:.3%}，卖出税费 {scope.sell_tax:.3%}。"
                "前一交易日生成信号，按日收盘收益模拟成交。",
                "",
            ])
        for node in reply["tasks"]:
            if node["objective"] == "prepare":
                for item in node["results"]:
                    if item["tool"] == "select_industry":
                        codes = "、".join(item["provenance"]["universe"])
                        lines.extend([f"**{node['industry']}样本**　{item['summary']}。{codes}", ""])
                continue
            for item in node["results"]:
                label = f"{node['industry']} · " if node.get("industry") else ""
                lines.extend([f"### {label}{item['summary']}", ""])
                metrics = item["metrics"]
                if "excess_return" in metrics:
                    spread = metrics["excess_return"] * 100
                    relation = "高于" if spread > 0 else "低于"
                    conclusion = f"策略累计收益{relation}费后持有基准 **{abs(spread):.2f} 个百分点**。"
                    if abs(spread) < 0.005:
                        conclusion = "策略累计收益与费后持有基准相差不到 0.005 个百分点。"
                    lines.extend([conclusion, ""])
                if item["tool"] == "compare_strategies":
                    spread = metrics["comparison_max_return"] - metrics["comparison_min_return"]
                    lines.extend([f"各组累计收益最高与最低相差 **{spread * 100:.2f} 个百分点**。", ""])
                if item["tool"] == "analyze_factor":
                    lines.extend(["IC 衡量因子值与后续收益的截面相关性。分组收益差未扣交易费用。", ""])
                if metrics:
                    lines.extend(["| 指标 | 结果 |", "| --- | ---: |"])
                    for key, value in metrics.items():
                        if key == "cum_return" and "total_return" in metrics:
                            continue
                        if item["tool"] == "execute_python":
                            lines.append(f"| {key} | {value} |")
                        else:
                            lines.append(f"| {_label(key)} | {_measure(key, value)} |")
                    lines.append("")
                lines.extend([f"证据 `{item['task_id']}` · `{item['tool']}`", ""])
        warnings = dict.fromkeys(note for item in evidence for note in item["warnings"])
        lines.extend(f"- {note}" for note in warnings)
        lines.extend(["", "结论仅适用于本次样本和模型假设。历史结果不能保证未来表现。"])
        return "\n".join(lines)
